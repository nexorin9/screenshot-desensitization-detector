"""
OCR引擎模块单元测试
"""

import pytest
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ocr_engine import OCREngine, create_ocr_engine


class TestOCREngine:
    """OCR引擎测试类"""

    def test_ocr_engine_init(self):
        """测试OCREngine初始化"""
        engine = OCREngine(use_gpu=False, lang="ch")
        assert engine.use_gpu is False
        assert engine.lang == "ch"
        assert engine._initialized is False

    def test_init_engine(self):
        """测试引擎初始化方法"""
        engine = OCREngine(use_gpu=False, lang="ch")
        result = engine.init_engine()
        assert result is True
        assert engine._initialized is True

    def test_init_engine_with_gpu(self):
        """测试GPU模式初始化"""
        engine = OCREngine(use_gpu=True, lang="ch")
        result = engine.init_engine()
        assert result is True

    def test_detect_and_recognize_nonexistent_file(self):
        """测试识别不存在的文件"""
        engine = OCREngine(use_gpu=False, lang="ch")
        engine.init_engine()
        results = engine.detect_and_recognize("nonexistent.jpg")
        assert isinstance(results, list)
        assert len(results) >= 1  # 模拟模式应返回至少一个结果

    def test_extract_text_regions(self):
        """测试文本区域提取"""
        from src.models import OCRResult, BoundingBox

        engine = OCREngine(use_gpu=False, lang="ch")
        engine.init_engine()

        ocr_results = [
            OCRResult(
                text="测试文本",
                confidence=0.95,
                bbox=BoundingBox(x1=10, y1=10, x2=100, y2=50),
                language="chinese"
            ),
            OCRResult(
                text="123456",
                confidence=0.90,
                bbox=BoundingBox(x1=10, y1=60, x2=100, y2=100),
                language="mixed"
            )
        ]

        regions = engine.extract_text_regions(ocr_results)
        assert len(regions) == 2
        assert regions[0]["text"] == "测试文本"
        assert regions[0]["bbox"]["x1"] == 10
        assert regions[1]["text"] == "123456"

    def test_detect_language_chinese(self):
        """测试中文语言检测"""
        engine = OCREngine()
        lang = engine._detect_language("这是一个中文测试")
        assert lang == "chinese"

    def test_detect_language_english(self):
        """测试英文语言检测"""
        engine = OCREngine()
        lang = engine._detect_language("This is an English test")
        assert lang == "english"

    def test_detect_language_mixed(self):
        """测试混合语言检测"""
        engine = OCREngine()
        lang = engine._detect_language("订单号Order123")
        assert lang == "mixed"

    def test_detect_language_empty(self):
        """测试空文本语言检测"""
        engine = OCREngine()
        lang = engine._detect_language("")
        assert lang == "unknown"

    def test_detect_language_numbers(self):
        """测试纯数字语言检测"""
        engine = OCREngine()
        lang = engine._detect_language("1234567890")
        assert lang == "unknown"

    def test_get_engine_info(self):
        """测试获取引擎信息"""
        engine = OCREngine(use_gpu=False, lang="ch")
        engine.init_engine()
        info = engine.get_engine_info()
        assert "engine" in info
        assert "use_gpu" in info
        assert "lang" in info
        assert "initialized" in info
        assert info["lang"] == "ch"

    def test_create_ocr_engine_convenience_function(self):
        """测试便捷创建函数"""
        engine = create_ocr_engine(use_gpu=False, lang="ch")
        assert isinstance(engine, OCREngine)
        assert engine._initialized is True

    def test_ocr_result_model(self):
        """测试OCRResult模型"""
        from src.models import OCRResult, BoundingBox

        bbox = BoundingBox(x1=0, y1=0, x2=100, y2=50)
        result = OCRResult(
            text="测试",
            confidence=0.95,
            bbox=bbox,
            language="chinese"
        )

        assert result.text == "测试"
        assert result.confidence == 0.95
        assert result.language == "chinese"
        assert result.bbox.x2 == 100

    def test_ocr_result_to_dict(self):
        """测试OCRResult序列化"""
        from src.models import OCRResult, BoundingBox

        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=50)
        result = OCRResult(
            text="测试文本",
            confidence=0.9,
            bbox=bbox,
            language="chinese"
        )

        d = result.to_dict()
        assert d["text"] == "测试文本"
        assert d["confidence"] == 0.9
        assert d["bbox"]["x1"] == 10
        assert d["language"] == "chinese"


class TestOCREngineMockMode:
    """模拟模式测试"""

    def test_mock_ocr_result(self):
        """测试模拟OCR结果"""
        engine = OCREngine(use_gpu=False, lang="ch")
        engine.init_engine()

        results = engine.detect_and_recognize("test_screenshot.png")

        assert isinstance(results, list)
        assert len(results) >= 1
        assert results[0].text is not None
        assert "test_screenshot.png" in results[0].text or "[模拟文本]" in results[0].text


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
