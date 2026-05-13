"""
图像预处理模块 - 提供图像预处理功能以提高OCR识别率
支持：灰度化、降噪、对比度增强、边缘检测、二值化等
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Union
from PIL import Image


class ImagePreprocessor:
    """图像预处理类"""

    def __init__(self, max_size: int = 2048):
        """
        初始化图像预处理器

        Args:
            max_size: 图片最大尺寸（宽度或高度），默认2048
        """
        self.max_size = max_size
        self._original_image: Optional[np.ndarray] = None
        self._current_image: Optional[np.ndarray] = None

    def load_image(self, filepath: Union[str, Path]) -> np.ndarray:
        """
        加载图片（支持 PNG/JPG/BMP）

        Args:
            filepath: 图片路径

        Returns:
            numpy.ndarray: 加载的图片数组（BGR格式）

        Raises:
            FileNotFoundError: 文件不存在
            ValueError: 不支持的图片格式
        """
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"图片文件不存在: {filepath}")

        suffix = path.suffix.lower()
        if suffix not in ['.png', '.jpg', '.jpeg', '.bmp']:
            raise ValueError(f"不支持的图片格式: {suffix}，支持的格式：PNG/JPG/BMP")

        # 使用cv2.imread读取图片
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"无法读取图片: {filepath}")

        self._original_image = image.copy()
        self._current_image = image.copy()
        return image

    def resize_image(self, image: Optional[np.ndarray] = None,
                     max_size: Optional[int] = None) -> np.ndarray:
        """
        调整图片尺寸（限制最大尺寸）

        Args:
            image: 输入图片（如果为None，使用当前加载的图片）
            max_size: 最大尺寸（如果为None，使用默认值）

        Returns:
            numpy.ndarray: 调整后的图片
        """
        if image is None:
            if self._current_image is None:
                raise ValueError("没有加载图片，请先调用 load_image()")
            image = self._current_image

        size = max_size if max_size is not None else self.max_size

        h, w = image.shape[:2]
        # 如果图片尺寸在限制范围内，直接返回
        if w <= size and h <= size:
            return image

        # 计算缩放比例
        if w > h:
            new_w = size
            new_h = int(h * (size / w))
        else:
            new_h = size
            new_w = int(w * (size / h))

        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        self._current_image = resized
        return resized

    def grayscale(self, image: Optional[np.ndarray] = None) -> np.ndarray:
        """
        灰度化处理

        Args:
            image: 输入图片（如果为None，使用当前加载的图片）

        Returns:
            numpy.ndarray: 灰度图片
        """
        if image is None:
            if self._current_image is None:
                raise ValueError("没有加载图片，请先调用 load_image()")
            image = self._current_image

        # 如果是彩色图片，转换为灰度
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            self._current_image = gray
            return gray
        else:
            # 已经是灰度图
            return image

    def denoise(self, image: Optional[np.ndarray] = None,
                kernel_size: int = 5) -> np.ndarray:
        """
        降噪处理（中值滤波）

        Args:
            image: 输入图片（如果为None，使用当前图片）
            kernel_size: 滤波器核大小（必须为奇数）

        Returns:
            numpy.ndarray: 降噪后的图片
        """
        if image is None:
            if self._current_image is None:
                raise ValueError("没有加载图片，请先调用 load_image()")
            image = self._current_image

        # 确保kernel_size为奇数
        if kernel_size % 2 == 0:
            kernel_size += 1

        # 确保是灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # 中值滤波
        denoised = cv2.medianBlur(gray, kernel_size)
        self._current_image = denoised
        return denoised

    def enhance_contrast(self, image: Optional[np.ndarray] = None) -> np.ndarray:
        """
        对比度增强（自适应直方图均衡化 CLAHE）

        Args:
            image: 输入图片（如果为None，使用当前图片）

        Returns:
            numpy.ndarray: 对比度增强后的图片
        """
        if image is None:
            if self._current_image is None:
                raise ValueError("没有加载图片，请先调用 load_image()")
            image = self._current_image

        # 确保是灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # 创建CLAHE对象
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        self._current_image = enhanced
        return enhanced

    def binarize(self, image: Optional[np.ndarray] = None,
                 method: str = "otsu") -> np.ndarray:
        """
        二值化处理（Otsu's method 或自适应阈值）

        Args:
            image: 输入图片（如果为None，使用当前图片）
            method: 二值化方法，"otsu" 或 "adaptive"

        Returns:
            numpy.ndarray: 二值化后的图片
        """
        if image is None:
            if self._current_image is None:
                raise ValueError("没有加载图片，请先调用 load_image()")
            image = self._current_image

        # 确保是灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        if method == "otsu":
            # Otsu's 二值化
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        elif method == "adaptive":
            # 自适应阈值二值化
            binary = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 11, 2
            )
        else:
            raise ValueError(f"不支持的二值化方法: {method}，支持的方法：otsu/adaptive")

        self._current_image = binary
        return binary

    def edge_detection(self, image: Optional[np.ndarray] = None,
                      low_threshold: int = 50, high_threshold: int = 150) -> np.ndarray:
        """
        边缘检测（Canny算法）

        Args:
            image: 输入图片（如果为None，使用当前图片）
            low_threshold: 低阈值
            high_threshold: 高阈值

        Returns:
            numpy.ndarray: 边缘检测结果
        """
        if image is None:
            if self._current_image is None:
                raise ValueError("没有加载图片，请先调用 load_image()")
            image = self._current_image

        # 确保是灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Canny边缘检测
        edges = cv2.Canny(gray, low_threshold, high_threshold)
        return edges

    def get_preprocessed_image(self) -> Optional[np.ndarray]:
        """
        获取当前预处理后的图片

        Returns:
            numpy.ndarray: 当前预处理后的图片
        """
        return self._current_image

    def get_original_image(self) -> Optional[np.ndarray]:
        """
        获取原始图片

        Returns:
            numpy.ndarray: 原始图片
        """
        return self._original_image

    def reset(self) -> None:
        """重置为原始图片"""
        if self._original_image is not None:
            self._current_image = self._original_image.copy()


def load_image(filepath: Union[str, Path],
               resize: bool = True,
               max_size: int = 2048) -> Tuple[np.ndarray, np.ndarray]:
    """
    便捷函数：一站式图像预处理（加载 -> 灰度化 -> 降噪 -> 对比度增强）

    Args:
        filepath: 图片路径
        resize: 是否调整尺寸
        max_size: 最大尺寸

    Returns:
        Tuple[np.ndarray, np.ndarray]: (预处理后的图片, 原始图片)
    """
    preprocessor = ImagePreprocessor(max_size=max_size)
    original = preprocessor.load_image(filepath)

    if resize:
        preprocessor.resize_image()

    gray = preprocessor.grayscale()
    denoised = preprocessor.denoise(kernel_size=5)
    enhanced = preprocessor.enhance_contrast()

    return enhanced, original


if __name__ == "__main__":
    # 简单测试
    import sys

    if len(sys.argv) > 1:
        filepath = sys.argv[1]
        print(f"测试加载图片: {filepath}")

        preprocessor = ImagePreprocessor()

        # 加载并预处理
        original = preprocessor.load_image(filepath)
        print(f"原始尺寸: {original.shape}")

        resized = preprocessor.resize_image()
        print(f"调整后尺寸: {resized.shape}")

        gray = preprocessor.grayscale()
        print(f"灰度化完成: {gray.shape}")

        denoised = preprocessor.denoise()
        print(f"降噪完成")

        enhanced = preprocessor.enhance_contrast()
        print(f"对比度增强完成")

        binary = preprocessor.binarize(method="otsu")
        print(f"二值化完成: {binary.shape}")

        print("所有预处理步骤测试通过!")
    else:
        print("用法: python image_preprocessor.py <图片路径>")
