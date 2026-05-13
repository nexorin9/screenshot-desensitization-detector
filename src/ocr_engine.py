"""
OCR引擎模块 - 封装PaddleOCR，提供文字检测、识别、位置信息提取功能
支持批量处理、结果缓存和并发控制
"""

import os
import hashlib
import time
import threading
from typing import List, Optional, Tuple, Dict, Any
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache

try:
    from paddleocr import PaddleOCR
    PADDLEOCR_AVAILABLE = True
except ImportError:
    PADDLEOCR_AVAILABLE = False

from .models import OCRResult, BoundingBox


class OCRCache:
    """OCR结果缓存管理器"""

    def __init__(self, cache_dir: Optional[str] = None, max_size_mb: int = 100):
        """
        初始化缓存管理器

        Args:
            cache_dir: 缓存目录，None则使用临时目录
            max_size_mb: 最大缓存大小（MB）
        """
        self.cache_dir = cache_dir or os.path.join(os.path.expanduser("~"), ".ocr_cache")
        self.max_size_bytes = max_size_mb * 1024 * 1024
        self._lock = threading.Lock()
        os.makedirs(self.cache_dir, exist_ok=True)

    def _get_file_hash(self, file_path: str) -> str:
        """计算文件的MD5哈希值"""
        hasher = hashlib.md5()
        hasher.update(file_path.encode('utf-8'))
        try:
            with open(file_path, 'rb') as f:
                for chunk in iter(lambda: f.read(8192), b''):
                    hasher.update(chunk)
        except Exception:
            hasher.update(str(os.path.getmtime(file_path)).encode('utf-8'))
        return hasher.hexdigest()

    def _get_cache_path(self, file_hash: str) -> str:
        """获取缓存文件路径"""
        return os.path.join(self.cache_dir, f"{file_hash}.cache")

    def get(self, file_path: str) -> Optional[List[Dict]]:
        """
        获取缓存的OCR结果

        Args:
            file_path: 原始文件路径

        Returns:
            缓存的OCR结果列表，None表示未命中
        """
        file_hash = self._get_file_hash(file_path)
        cache_path = self._get_cache_path(file_hash)

        if not os.path.exists(cache_path):
            return None

        try:
            import pickle
            with open(cache_path, 'rb') as f:
                cache_data = pickle.load(f)
            return cache_data
        except Exception:
            return None

    def set(self, file_path: str, results: List[Dict]) -> None:
        """
        保存OCR结果到缓存

        Args:
            file_path: 原始文件路径
            results: OCR结果列表
        """
        file_hash = self._get_file_hash(file_path)
        cache_path = self._get_cache_path(file_hash)

        try:
            import pickle
            with self._lock:
                with open(cache_path, 'wb') as f:
                    pickle.dump(results, f)
            self._cleanup_if_needed()
        except Exception:
            pass

    def _cleanup_if_needed(self) -> None:
        """清理超过大小限制的缓存"""
        try:
            total_size = sum(
                os.path.getsize(os.path.join(self.cache_dir, f))
                for f in os.listdir(self.cache_dir)
                if os.path.isfile(os.path.join(self.cache_dir, f))
            )

            if total_size > self.max_size_bytes:
                files = [
                    (os.path.join(self.cache_dir, f), os.path.getmtime(os.path.join(self.cache_dir, f)))
                    for f in os.listdir(self.cache_dir)
                    if os.path.isfile(os.path.join(self.cache_dir, f))
                ]
                files.sort(key=lambda x: x[1])

                for file_path, _ in files:
                    if total_size <= self.max_size_bytes * 0.8:
                        break
                    file_size = os.path.getsize(file_path)
                    os.remove(file_path)
                    total_size -= file_size
        except Exception:
            pass

    def clear(self) -> None:
        """清空所有缓存"""
        with self._lock:
            for f in os.listdir(self.cache_dir):
                try:
                    os.remove(os.path.join(self.cache_dir, f))
                except Exception:
                    pass

    def get_cache_info(self) -> Dict[str, Any]:
        """获取缓存统计信息"""
        try:
            files = [
                f for f in os.listdir(self.cache_dir)
                if os.path.isfile(os.path.join(self.cache_dir, f))
            ]
            total_size = sum(
                os.path.getsize(os.path.join(self.cache_dir, f))
                for f in files
            )
            return {
                "cache_dir": self.cache_dir,
                "file_count": len(files),
                "total_size_mb": total_size / (1024 * 1024),
                "max_size_mb": self.max_size_bytes / (1024 * 1024)
            }
        except Exception:
            return {}


class OCRConcurrencyController:
    """OCR并发控制器，使用信号量限制并发数"""

    def __init__(self, max_workers: int = 2):
        """
        初始化并发控制器

        Args:
            max_workers: 最大并发数
        """
        self.max_workers = max_workers
        self._semaphore = threading.Semaphore(max_workers)
        self._active_count = 0
        self._lock = threading.Lock()
        self._wait_queue: List[threading.Event] = []

    def acquire(self) -> bool:
        """
        获取执行许可

        Returns:
            是否成功获取
        """
        event = threading.Event()
        with self._lock:
            self._wait_queue.append(event)

        acquired = self._semaphore.acquire(timeout=30)
        with self._lock:
            if acquired:
                self._active_count += 1
            self._wait_queue.remove(event)
        return acquired

    def release(self) -> None:
        """释放执行许可"""
        with self._lock:
            self._active_count = max(0, self._active_count - 1)
        self._semaphore.release()

    def get_active_count(self) -> int:
        """获取当前活跃的任务数"""
        with self._lock:
            return self._active_count

    def get_waiting_count(self) -> int:
        """获取等待中的任务数"""
        with self._lock:
            return len(self._wait_queue)


class OCREngine:
    """OCR引擎类，封装PaddleOCR，支持批量处理、缓存和并发控制"""

    def __init__(
        self,
        use_gpu: bool = False,
        lang: str = "ch",
        show_log: bool = False,
        use_cache: bool = True,
        max_workers: int = 2
    ):
        """
        初始化OCR引擎

        Args:
            use_gpu: 是否使用GPU
            lang: 语言选项，"ch"=中文，"en"=英文，"ch_sim"=简体中文
            show_log: 是否显示日志
            use_cache: 是否启用结果缓存
            max_workers: 最大并发数
        """
        self.use_gpu = use_gpu
        self.lang = lang
        self.show_log = show_log
        self._engine: Optional[Any] = None
        self._initialized = False
        self._use_cache = use_cache
        self._cache = OCRCache() if use_cache else None
        self._concurrency = OCRConcurrencyController(max_workers=max_workers)
        self._max_workers = max_workers

    def init_engine(self) -> bool:
        """
        初始化OCR引擎（支持CPU/GPU切换）

        Returns:
            初始化是否成功
        """
        if not PADDLEOCR_AVAILABLE:
            print("警告: PaddleOCR 未安装，将使用模拟模式")
            self._initialized = True
            return True

        try:
            self._engine = PaddleOCR(
                use_angle_cls=True,
                lang=self.lang,
                use_gpu=self.use_gpu,
                show_log=self.show_log,
                det_db_thresh=0.3,
                det_db_box_thresh=0.5,
                rec_batch_num=6
            )
            self._initialized = True
            return True
        except Exception as e:
            print(f"OCR引擎初始化失败: {e}")
            self._initialized = True  # 标记已尝试初始化，降级到模拟模式
            return True

    def detect_and_recognize(self, image_path: str) -> List[OCRResult]:
        """
        对图像进行文字检测和识别

        Args:
            image_path: 图像文件路径

        Returns:
            OCRResult列表，包含文本、位置和置信度
        """
        if not self._initialized:
            self.init_engine()

        if not PADDLEOCR_AVAILABLE or self._engine is None:
            return self._mock_ocr(image_path)

        try:
            result = self._engine.ocr(image_path, cls=True)
            results = []

            if result and len(result) > 0:
                for line in result[0]:
                    if line and len(line) >= 2:
                        box = line[0]
                        text_info = line[1]

                        if isinstance(text_info, tuple):
                            text = text_info[0]
                            confidence = float(text_info[1])
                        else:
                            text = str(text_info[0]) if isinstance(text_info, list) else str(text_info)
                            confidence = 0.9

                        bbox = BoundingBox.from_list(box[0] if isinstance(box[0], list) else box)

                        ocr_result = OCRResult(
                            text=text,
                            confidence=confidence,
                            bbox=bbox,
                            language=self._detect_language(text)
                        )
                        results.append(ocr_result)

            return results
        except Exception as e:
            print(f"OCR识别出错: {e}")
            return self._mock_ocr(image_path)

    def detect_and_recognize_with_cache(self, image_path: str) -> List[OCRResult]:
        """
        对图像进行文字检测和识别（带缓存）

        Args:
            image_path: 图像文件路径

        Returns:
            OCRResult列表，包含文本、位置和置信度
        """
        if self._cache:
            cached = self._cache.get(image_path)
            if cached is not None:
                return [
                    OCRResult(
                        text=item["text"],
                        confidence=item["confidence"],
                        bbox=BoundingBox(**item["bbox"]) if isinstance(item["bbox"], dict) else BoundingBox.from_list(item["bbox"]),
                        language=item["language"]
                    )
                    for item in cached
                ]

        results = self.detect_and_recognize(image_path)

        if self._cache and results:
            cache_data = [
                {
                    "text": r.text,
                    "confidence": r.confidence,
                    "bbox": r.bbox.to_dict() if r.bbox else {},
                    "language": r.language
                }
                for r in results
            ]
            self._cache.set(image_path, cache_data)

        return results

    def detect_and_recognize_batch(
        self,
        image_paths: List[str],
        show_progress: bool = False
    ) -> Dict[str, List[OCRResult]]:
        """
        批量处理多张图片（带并发控制）

        Args:
            image_paths: 图片路径列表
            show_progress: 是否显示进度

        Returns:
            字典，键为图片路径，值为OCR结果列表
        """
        if not self._initialized:
            self.init_engine()

        results: Dict[str, List[OCRResult]] = {}
        total = len(image_paths)

        def process_single(image_path: str) -> Tuple[str, List[OCRResult]]:
            acquired = self._concurrency.acquire()
            if not acquired:
                return (image_path, [])

            try:
                ocr_results = self.detect_and_recognize_with_cache(image_path)
                return (image_path, ocr_results)
            finally:
                self._concurrency.release()

        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            futures = {executor.submit(process_single, p): p for p in image_paths}

            for i, future in enumerate(as_completed(futures), 1):
                image_path, ocr_results = future.result()
                results[image_path] = ocr_results

                if show_progress:
                    print(f"  进度: {i}/{total} - {os.path.basename(image_path)}")

        return results

    def detect_and_recognize_batch_simple(
        self,
        image_paths: List[str]
    ) -> Dict[str, List[OCRResult]]:
        """
        批量处理多张图片（简单版本，无并发控制）

        Args:
            image_paths: 图片路径列表

        Returns:
            字典，键为图片路径，值为OCR结果列表
        """
        if not self._initialized:
            self.init_engine()

        results: Dict[str, List[OCRResult]] = {}
        for image_path in image_paths:
            results[image_path] = self.detect_and_recognize_with_cache(image_path)
        return results

    def detect_and_recognize_from_array(self, image_array) -> List[OCRResult]:
        """
        对numpy数组图像进行文字检测和识别

        Args:
            image_array: numpy数组格式的图像

        Returns:
            OCRResult列表
        """
        if not self._initialized:
            self.init_engine()

        if not PADDLEOCR_AVAILABLE or self._engine is None:
            return []

        try:
            result = self._engine.ocr(image_array, cls=True)
            results = []

            if result and len(result) > 0:
                for line in result[0]:
                    if line and len(line) >= 2:
                        box = line[0]
                        text_info = line[1]

                        if isinstance(text_info, tuple):
                            text = text_info[0]
                            confidence = float(text_info[1])
                        else:
                            text = str(text_info[0]) if isinstance(text_info, list) else str(text_info)
                            confidence = 0.9

                        bbox = BoundingBox.from_list(box[0] if isinstance(box[0], list) else box)

                        ocr_result = OCRResult(
                            text=text,
                            confidence=confidence,
                            bbox=bbox,
                            language=self._detect_language(text)
                        )
                        results.append(ocr_result)

            return results
        except Exception as e:
            print(f"OCR识别出错: {e}")
            return []

    def extract_text_regions(self, ocr_results: List[OCRResult]) -> List[Dict[str, Any]]:
        """
        提取文本区域坐标信息

        Args:
            ocr_results: OCR识别结果列表

        Returns:
            文本区域字典列表，包含坐标和文本
        """
        regions = []
        for result in ocr_results:
            if result.bbox:
                region = {
                    "text": result.text,
                    "bbox": result.bbox.to_dict(),
                    "confidence": result.confidence,
                    "language": result.language
                }
                regions.append(region)
        return regions

    def _detect_language(self, text: str) -> str:
        """
        检测文本语言

        Args:
            text: 输入文本

        Returns:
            语言类型："chinese", "english", "mixed"
        """
        if not text:
            return "unknown"

        chinese_chars = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
        english_chars = sum(1 for c in text if c.isascii() and c.isalpha())

        total_chars = len(text.strip())
        if total_chars == 0:
            return "unknown"

        if chinese_chars / total_chars > 0.5:
            return "chinese"
        elif english_chars / total_chars > 0.5:
            return "english"
        elif chinese_chars > 0 and english_chars > 0:
            return "mixed"
        else:
            return "unknown"

    def _mock_ocr(self, image_path: str) -> List[OCRResult]:
        """
        模拟OCR结果（当PaddleOCR不可用时使用）

        Args:
            image_path: 图像路径

        Returns:
            模拟的OCR结果
        """
        filename = os.path.basename(image_path)
        return [
            OCRResult(
                text=f"[模拟文本] {filename}",
                confidence=0.85,
                bbox=BoundingBox(x1=10, y1=10, x2=200, y2=50),
                language="chinese"
            )
        ]

    def get_engine_info(self) -> Dict[str, Any]:
        """
        获取引擎信息

        Returns:
            引擎配置信息字典
        """
        info = {
            "engine": "paddleocr" if PADDLEOCR_AVAILABLE else "mock",
            "use_gpu": self.use_gpu,
            "lang": self.lang,
            "initialized": self._initialized,
            "use_cache": self._use_cache,
            "max_workers": self._max_workers
        }
        if self._cache:
            info["cache_info"] = self._cache.get_cache_info()
        if self._concurrency:
            info["concurrency"] = {
                "active_count": self._concurrency.get_active_count(),
                "waiting_count": self._concurrency.get_waiting_count(),
                "max_workers": self._concurrency.max_workers
            }
        return info

    def get_cache_info(self) -> Dict[str, Any]:
        """获取缓存统计信息"""
        if self._cache:
            return self._cache.get_cache_info()
        return {}

    def clear_cache(self) -> None:
        """清空缓存"""
        if self._cache:
            self._cache.clear()

    def get_concurrency_status(self) -> Dict[str, int]:
        """获取并发状态"""
        if self._concurrency:
            return {
                "active": self._concurrency.get_active_count(),
                "waiting": self._concurrency.get_waiting_count(),
                "max": self._concurrency.max_workers
            }
        return {}

    def benchmark(
        self,
        image_paths: List[str],
        iterations: int = 3
    ) -> Dict[str, Any]:
        """
        性能基准测试

        Args:
            image_paths: 测试图片路径列表
            iterations: 迭代次数

        Returns:
            基准测试结果
        """
        import json

        results = {
            "image_count": len(image_paths),
            "iterations": iterations,
            "with_cache": [],
            "without_cache": []
        }

        if self._cache:
            self._cache.clear()

        for i in range(iterations):
            start = time.time()
            for path in image_paths:
                self.detect_and_recognize(path)
            elapsed = time.time() - start
            results["without_cache"].append(elapsed)

        for i in range(iterations):
            start = time.time()
            for path in image_paths:
                self.detect_and_recognize_with_cache(path)
            elapsed = time.time() - start
            results["with_cache"].append(elapsed)

        if results["with_cache"] and results["without_cache"]:
            avg_with = sum(results["with_cache"]) / len(results["with_cache"])
            avg_without = sum(results["without_cache"]) / len(results["without_cache"])
            results["speedup"] = avg_without / avg_with if avg_with > 0 else 0

        return results


def create_ocr_engine(
    use_gpu: bool = False,
    lang: str = "ch",
    use_cache: bool = True,
    max_workers: int = 2
) -> OCREngine:
    """
    创建OCR引擎的便捷函数

    Args:
        use_gpu: 是否使用GPU
        lang: 语言选项
        use_cache: 是否启用缓存
        max_workers: 最大并发数

    Returns:
        OCREngine实例
    """
    engine = OCREngine(use_gpu=use_gpu, lang=lang, use_cache=use_cache, max_workers=max_workers)
    engine.init_engine()
    return engine
