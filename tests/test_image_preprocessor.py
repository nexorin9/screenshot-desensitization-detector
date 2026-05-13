"""
图像预处理模块单元测试
"""

import pytest
import numpy as np
import cv2
from pathlib import Path
import sys
import os

# 添加src目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from image_preprocessor import ImagePreprocessor


class TestImagePreprocessor:
    """图像预处理测试类"""

    @pytest.fixture
    def preprocessor(self):
        """创建预处理器实例"""
        return ImagePreprocessor(max_size=2048)

    @pytest.fixture
    def sample_image_color(self):
        """创建彩色测试图片"""
        # 创建一个 100x100 的彩色图片
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        # 添加一些内容
        image[20:80, 20:80] = [100, 150, 200]  # 蓝色方块
        image[40:60, 40:60] = [50, 100, 150]  # 深蓝色方块
        return image

    @pytest.fixture
    def sample_image_gray(self):
        """创建灰度测试图片"""
        # 创建一个 100x100 的灰度图片
        image = np.zeros((100, 100), dtype=np.uint8)
        image[20:80, 20:80] = 150
        image[40:60, 40:60] = 50
        return image

    @pytest.fixture
    def temp_image_file(self, tmp_path, sample_image_color):
        """创建临时图片文件"""
        image_path = tmp_path / "test_image.png"
        cv2.imwrite(str(image_path), sample_image_color)
        return image_path

    def test_init(self, preprocessor):
        """测试初始化"""
        assert preprocessor.max_size == 2048
        assert preprocessor._original_image is None
        assert preprocessor._current_image is None

    def test_load_image(self, preprocessor, temp_image_file):
        """测试加载图片"""
        image = preprocessor.load_image(temp_image_file)
        assert image is not None
        assert isinstance(image, np.ndarray)
        assert len(image.shape) == 3  # 彩色图片
        assert preprocessor._original_image is not None

    def test_load_image_not_found(self, preprocessor):
        """测试加载不存在的文件"""
        with pytest.raises(FileNotFoundError):
            preprocessor.load_image("nonexistent_image.png")

    def test_load_image_unsupported_format(self, preprocessor, tmp_path):
        """测试加载不支持的格式"""
        # 创建一个.txt文件
        txt_file = tmp_path / "test.txt"
        txt_file.write_text("not an image")
        with pytest.raises(ValueError):
            preprocessor.load_image(txt_file)

    def test_resize_image(self, preprocessor, temp_image_file):
        """测试调整图片尺寸"""
        preprocessor.load_image(temp_image_file)
        original_shape = preprocessor._current_image.shape

        # 测试缩小尺寸
        resized = preprocessor.resize_image(max_size=50)
        assert resized.shape[0] <= 50 or resized.shape[1] <= 50

        # 测试不调整（尺寸在范围内）
        preprocessor.reset()
        preprocessor.load_image(temp_image_file)
        not_resized = preprocessor.resize_image(max_size=200)
        # 图片100x100，max_size=200时不应调整，所以形状应与原始图片相同(含通道数)
        assert not_resized.shape == original_shape

    def test_resize_image_no_image(self, preprocessor):
        """测试无图片时调整尺寸"""
        with pytest.raises(ValueError):
            preprocessor.resize_image()

    def test_grayscale(self, preprocessor, temp_image_file):
        """测试灰度化"""
        preprocessor.load_image(temp_image_file)
        gray = preprocessor.grayscale()
        assert len(gray.shape) == 2  # 灰度图
        assert gray.shape == preprocessor._current_image.shape[:2]

    def test_grayscale_already_gray(self, preprocessor, sample_image_gray):
        """测试已经是灰度图的灰度化"""
        preprocessor._current_image = sample_image_gray
        gray = preprocessor.grayscale()
        assert gray.shape == sample_image_gray.shape

    def test_grayscale_no_image(self, preprocessor):
        """测试无图片时灰度化"""
        with pytest.raises(ValueError):
            preprocessor.grayscale()

    def test_denoise(self, preprocessor, temp_image_file):
        """测试降噪"""
        preprocessor.load_image(temp_image_file)
        gray = preprocessor.grayscale()
        denoised = preprocessor.denoise(kernel_size=5)
        assert denoised.shape == gray.shape

    def test_denoise_even_kernel_size(self, preprocessor, temp_image_file):
        """测试降噪时偶数核大小自动调整为奇数"""
        preprocessor.load_image(temp_image_file)
        gray = preprocessor.grayscale()
        denoised = preprocessor.denoise(kernel_size=4)
        assert denoised.shape == gray.shape

    def test_denoise_no_image(self, preprocessor):
        """测试无图片时降噪"""
        with pytest.raises(ValueError):
            preprocessor.denoise()

    def test_enhance_contrast(self, preprocessor, temp_image_file):
        """测试对比度增强"""
        preprocessor.load_image(temp_image_file)
        gray = preprocessor.grayscale()
        enhanced = preprocessor.enhance_contrast()
        assert enhanced.shape == gray.shape
        assert enhanced.dtype == np.uint8

    def test_enhance_contrast_no_image(self, preprocessor):
        """测试无图片时对比度增强"""
        with pytest.raises(ValueError):
            preprocessor.enhance_contrast()

    def test_binarize_otsu(self, preprocessor, temp_image_file):
        """测试Otsu二值化"""
        preprocessor.load_image(temp_image_file)
        gray = preprocessor.grayscale()
        binary = preprocessor.binarize(method="otsu")
        assert binary.shape == gray.shape
        # 检查是否为二值图（只有0和255）
        unique_values = np.unique(binary)
        assert set(unique_values).issubset({0, 255})

    def test_binarize_adaptive(self, preprocessor, temp_image_file):
        """测试自适应二值化"""
        preprocessor.load_image(temp_image_file)
        gray = preprocessor.grayscale()
        binary = preprocessor.binarize(method="adaptive")
        assert binary.shape == gray.shape
        unique_values = np.unique(binary)
        assert set(unique_values).issubset({0, 255})

    def test_binarize_unsupported_method(self, preprocessor, temp_image_file):
        """测试不支持的二值化方法"""
        preprocessor.load_image(temp_image_file)
        preprocessor.grayscale()
        with pytest.raises(ValueError):
            preprocessor.binarize(method="unsupported")

    def test_binarize_no_image(self, preprocessor):
        """测试无图片时二值化"""
        with pytest.raises(ValueError):
            preprocessor.binarize()

    def test_edge_detection(self, preprocessor, temp_image_file):
        """测试边缘检测"""
        preprocessor.load_image(temp_image_file)
        gray = preprocessor.grayscale()
        edges = preprocessor.edge_detection(low_threshold=50, high_threshold=150)
        assert edges.shape == gray.shape

    def test_edge_detection_no_image(self, preprocessor):
        """测试无图片时边缘检测"""
        with pytest.raises(ValueError):
            preprocessor.edge_detection()

    def test_get_preprocessed_image(self, preprocessor, temp_image_file):
        """测试获取预处理后的图片"""
        assert preprocessor.get_preprocessed_image() is None
        preprocessor.load_image(temp_image_file)
        assert preprocessor.get_preprocessed_image() is not None

    def test_get_original_image(self, preprocessor, temp_image_file):
        """测试获取原始图片"""
        assert preprocessor.get_original_image() is None
        preprocessor.load_image(temp_image_file)
        assert preprocessor.get_original_image() is not None

    def test_reset(self, preprocessor, temp_image_file):
        """测试重置功能"""
        preprocessor.load_image(temp_image_file)
        original = preprocessor.get_original_image().copy()
        preprocessor.grayscale()
        assert preprocessor._current_image.shape != original.shape
        preprocessor.reset()
        assert np.array_equal(preprocessor._current_image, original)


class TestLoadImageConvenienceFunction:
    """便捷函数测试"""

    def test_load_image_function(self, tmp_path):
        """测试一站式预处理函数"""
        from image_preprocessor import load_image

        # 创建测试图片
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        image[20:80, 20:80] = [100, 150, 200]
        image_path = tmp_path / "test.png"
        cv2.imwrite(str(image_path), image)

        # 测试加载
        preprocessed, original = load_image(image_path, resize=True, max_size=50)

        assert preprocessed is not None
        assert original is not None
        # preprocessed是2D（灰度+对比度增强后），original是3D原始图
        assert len(preprocessed.shape) == 2
        assert len(original.shape) == 3
        # 由于max_size=50，preprocessed应该是50x50
        assert preprocessed.shape == (50, 50)
        # original保持原始尺寸
        assert original.shape == (100, 100, 3)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
