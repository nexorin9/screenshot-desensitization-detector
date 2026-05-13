"""
坐标映射模块单元测试
"""

import pytest
import numpy as np

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from coordinate_mapper import CoordinateMapper, create_coordinate_mapper
from models import BoundingBox, OCRResult, SensitiveInfoResult, SensitiveType, SeverityLevel


class TestCoordinateMapper:
    """CoordinateMapper 类测试"""

    def setup_method(self):
        """测试前准备"""
        # 创建一个典型的坐标映射器：原始 1920x1080 -> 预处理 960x540
        self.mapper = CoordinateMapper(
            original_width=1920,
            original_height=1080,
            preprocessed_width=960,
            preprocessed_height=540,
            offset_x=0,
            offset_y=0
        )

    def test_init_default_values(self):
        """测试默认初始化"""
        mapper = CoordinateMapper()
        assert mapper.original_width == 0
        assert mapper.original_height == 0
        assert mapper.preprocessed_width == 0
        assert mapper.preprocessed_height == 0
        assert mapper.offset_x == 0
        assert mapper.offset_y == 0
        assert mapper.scale_x == 1.0
        assert mapper.scale_y == 1.0

    def test_init_with_scale_calculation(self):
        """测试带缩放计算的初始化"""
        mapper = CoordinateMapper(
            original_width=1920,
            original_height=1080,
            preprocessed_width=960,
            preprocessed_height=540
        )
        assert mapper.scale_x == 2.0
        assert mapper.scale_y == 2.0

    def test_init_with_offset(self):
        """测试带偏移量的初始化"""
        mapper = CoordinateMapper(
            original_width=1920,
            original_height=1080,
            preprocessed_width=800,
            preprocessed_height=600,
            offset_x=100,
            offset_y=50
        )
        assert mapper.offset_x == 100
        assert mapper.offset_y == 50

    def test_map_to_original_simple(self):
        """测试简单的坐标映射"""
        # 预处理图像中的 (100, 100) -> 原始图像中的 (200, 200)
        bbox = BoundingBox(x1=100, y1=100, x2=200, y2=200)
        mapped = self.mapper.map_to_original(bbox)

        assert mapped.x1 == 200
        assert mapped.y1 == 200
        assert mapped.x2 == 400
        assert mapped.y2 == 400

    def test_map_to_original_with_offset(self):
        """测试带偏移量的坐标映射"""
        mapper = CoordinateMapper(
            original_width=1920,
            original_height=1080,
            preprocessed_width=800,
            preprocessed_height=600,
            offset_x=100,
            offset_y=50
        )

        bbox = BoundingBox(x1=100, y1=100, x2=200, y2=200)
        mapped = mapper.map_to_original(bbox)

        # scale_x = 1920/800 = 2.4, scale_y = 1080/600 = 1.8
        # x1 = 100 * 2.4 + 100 = 340
        # y1 = 100 * 1.8 + 50 = 230
        # x2 = 200 * 2.4 + 100 = 580
        # y2 = 200 * 1.8 + 50 = 410
        assert mapped.x1 == 340
        assert mapped.y1 == 230
        assert mapped.x2 == 580
        assert mapped.y2 == 410

    def test_map_to_original_clamp_boundary(self):
        """测试边界限制"""
        # 尝试映射超出边界的坐标
        bbox = BoundingBox(x1=1000, y1=500, x2=2000, y2=2000)
        mapped = self.mapper.map_to_original(bbox)

        # x2 和 y2 应该被限制在原始图像边界内
        assert mapped.x2 <= self.mapper.original_width
        assert mapped.y2 <= self.mapper.original_height

    def test_map_to_preprocessed(self):
        """测试反向映射到预处理坐标"""
        bbox = BoundingBox(x1=200, y1=200, x2=400, y2=400)
        mapped = self.mapper.map_to_preprocessed(bbox)

        assert mapped.x1 == 100
        assert mapped.y1 == 100
        assert mapped.x2 == 200
        assert mapped.y2 == 200

    def test_calculate_bounding_box_single(self):
        """测试单个边界框计算"""
        bbox = BoundingBox(x1=100, y1=100, x2=200, y2=200)
        result = self.mapper.calculate_bounding_box([bbox], padding=0)

        assert result.x1 == 100
        assert result.y1 == 100
        assert result.x2 == 200
        assert result.y2 == 200

    def test_calculate_bounding_box_multiple(self):
        """测试多个边界框合并"""
        bboxes = [
            BoundingBox(x1=100, y1=100, x2=150, y2=150),
            BoundingBox(x1=140, y1=140, x2=200, y2=200),
            BoundingBox(x1=50, y1=80, x2=100, y2=120)
        ]
        result = self.mapper.calculate_bounding_box(bboxes, padding=5)

        # 最小x1=50-5=45, 最小y1=80-5=75
        # 最大x2=200+5=205, 最大y2=200+5=205
        assert result.x1 == 45
        assert result.y1 == 75
        assert result.x2 == 205
        assert result.y2 == 205

    def test_calculate_bounding_box_empty(self):
        """测试空列表"""
        result = self.mapper.calculate_bounding_box([])
        assert result is None

    def test_calculate_bounding_box_with_padding(self):
        """测试带内边距的合并"""
        bboxes = [
            BoundingBox(x1=100, y1=100, x2=150, y2=150),
            BoundingBox(x1=200, y1=200, x2=250, y2=250)
        ]
        result = self.mapper.calculate_bounding_box(bboxes, padding=10)

        # 100-10=90, 100-10=90, 250+10=260, 250+10=260
        assert result.x1 == 90
        assert result.y1 == 90
        assert result.x2 == 260
        assert result.y2 == 260

    def test_get_roi_valid(self):
        """测试有效的ROI提取"""
        # 创建一个简单的测试图像
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        image[20:40, 30:60] = 255  # 设置一个白色区域

        bbox = BoundingBox(x1=30, y1=20, x2=60, y2=40)
        roi = self.mapper.get_roi(bbox, image)

        assert roi is not None
        assert roi.shape[0] == 20  # height
        assert roi.shape[1] == 30  # width

    def test_get_roi_invalid_bbox(self):
        """测试无效边界框的ROI提取"""
        image = np.zeros((100, 100, 3), dtype=np.uint8)

        # x1 >= x2 的无效边界框
        bbox = BoundingBox(x1=100, y1=50, x2=50, y2=80)
        roi = self.mapper.get_roi(bbox, image)

        assert roi is None

    def test_get_roi_out_of_bounds(self):
        """测试超出边界的ROI提取"""
        image = np.zeros((100, 100, 3), dtype=np.uint8)

        bbox = BoundingBox(x1=90, y1=90, x2=150, y2=150)
        roi = self.mapper.get_roi(bbox, image)

        assert roi is None

    def test_expand_bbox(self):
        """测试边界框扩展"""
        bbox = BoundingBox(x1=100, y1=100, x2=200, y2=200)
        expanded = self.mapper.expand_bbox(bbox, 10)

        assert expanded.x1 == 90
        assert expanded.y1 == 90
        assert expanded.x2 == 210
        assert expanded.y2 == 210

    def test_expand_bbox_boundary(self):
        """测试边界框扩展到边界限制"""
        bbox = BoundingBox(x1=5, y1=5, x2=15, y2=15)
        expanded = self.mapper.expand_bbox(bbox, 10)

        # 不应小于0
        assert expanded.x1 >= 0
        assert expanded.y1 >= 0
        # 不应大于原始图像尺寸
        assert expanded.x2 <= self.mapper.original_width
        assert expanded.y2 <= self.mapper.original_height

    def test_is_bbox_valid_true(self):
        """测试有效边界框验证"""
        bbox = BoundingBox(x1=100, y1=100, x2=200, y2=200)
        assert self.mapper.is_bbox_valid(bbox) is True

    def test_is_bbox_valid_invalid_dimensions(self):
        """测试无效尺寸边界框验证"""
        bbox = BoundingBox(x1=200, y1=200, x2=100, y2=100)
        assert self.mapper.is_bbox_valid(bbox) is False

    def test_is_bbox_valid_out_of_bounds(self):
        """测试超出边界框验证"""
        bbox = BoundingBox(x1=-10, y1=100, x2=200, y2=200)
        assert self.mapper.is_bbox_valid(bbox) is False

    def test_get_distance(self):
        """测试距离计算"""
        bbox1 = BoundingBox(x1=0, y1=0, x2=100, y2=100)
        bbox2 = BoundingBox(x1=300, y1=0, x2=400, y2=100)

        distance = self.mapper.get_distance(bbox1, bbox2)

        # 中心点距离: (50,50) 和 (350,50) -> 300
        assert distance == 300.0

    def test_get_distance_same_bbox(self):
        """测试相同边界框距离"""
        bbox = BoundingBox(x1=100, y1=100, x2=200, y2=200)
        distance = self.mapper.get_distance(bbox, bbox)
        assert distance == 0.0

    def test_are_bboxes_overlapping_true(self):
        """测试重叠边界框检测"""
        bbox1 = BoundingBox(x1=0, y1=0, x2=100, y2=100)
        bbox2 = BoundingBox(x1=50, y1=50, x2=150, y2=150)
        assert self.mapper.are_bboxes_overlapping(bbox1, bbox2) is True

    def test_are_bboxes_overlapping_false(self):
        """测试非重叠边界框检测"""
        bbox1 = BoundingBox(x1=0, y1=0, x2=100, y2=100)
        bbox2 = BoundingBox(x1=200, y1=200, x2=300, y2=300)
        assert self.mapper.are_bboxes_overlapping(bbox1, bbox2) is False

    def test_are_bboxes_overlapping_adjacent(self):
        """测试相邻边界框检测（不重叠）"""
        bbox1 = BoundingBox(x1=0, y1=0, x2=100, y2=100)
        bbox2 = BoundingBox(x1=100, y1=100, x2=200, y2=200)
        assert self.mapper.are_bboxes_overlapping(bbox1, bbox2) is False

    def test_group_overlapping_bboxes(self):
        """测试边界框分组"""
        bboxes = [
            BoundingBox(x1=0, y1=0, x2=50, y2=50),      # group1
            BoundingBox(x1=10, y1=10, x2=60, y2=60),   # group1 (与上面重叠)
            BoundingBox(x1=200, y1=200, x2=250, y2=250), # group2
            BoundingBox(x1=500, y1=500, x2=550, y2=550)  # group3 (独立)
        ]

        groups = self.mapper.group_overlapping_bboxes(bboxes, distance_threshold=100)

        assert len(groups) == 3
        # 第一组应该有2个边界框
        assert len(groups[0]) == 2
        # 第二和第三组各1个
        assert len(groups[1]) == 1
        assert len(groups[2]) == 1

    def test_group_overlapping_bboxes_none_overlap(self):
        """测试无重叠的边界框分组"""
        bboxes = [
            BoundingBox(x1=0, y1=0, x2=50, y2=50),
            BoundingBox(x1=500, y1=500, x2=550, y2=550),
            BoundingBox(x1=1000, y1=1000, x2=1050, y2=1050)
        ]

        groups = self.mapper.group_overlapping_bboxes(bboxes, distance_threshold=50)

        assert len(groups) == 3

    def test_map_ocr_results_to_original(self):
        """测试OCR结果列表坐标映射"""
        ocr_results = [
            OCRResult(text="测试", confidence=0.9, bbox=BoundingBox(x1=100, y1=100, x2=200, y2=150)),
            OCRResult(text="文本", confidence=0.8, bbox=BoundingBox(x1=250, y1=100, x2=350, y2=150))
        ]

        mapped = self.mapper.map_ocr_results_to_original(ocr_results)

        assert mapped[0].bbox.x1 == 200
        assert mapped[0].bbox.y1 == 200
        assert mapped[1].bbox.x1 == 500
        assert mapped[1].bbox.y1 == 200

    def test_map_ocr_results_to_original_none_bbox(self):
        """测试无边界框的OCR结果"""
        ocr_results = [
            OCRResult(text="测试", confidence=0.9, bbox=None)
        ]

        mapped = self.mapper.map_ocr_results_to_original(ocr_results)
        assert mapped[0].bbox is None

    def test_map_sensitive_results_to_original(self):
        """测试敏感信息结果列表坐标映射"""
        sensitive_results = [
            SensitiveInfoResult(
                sensitive_type=SensitiveType.CHINESE_NAME,
                text="张三",
                bbox=BoundingBox(x1=100, y1=100, x2=200, y2=150),
                confidence=0.9
            ),
            SensitiveInfoResult(
                sensitive_type=SensitiveType.PHONE_NUMBER,
                text="13800138000",
                bbox=BoundingBox(x1=300, y1=100, x2=500, y2=150),
                confidence=0.95
            )
        ]

        mapped = self.mapper.map_sensitive_results_to_original(sensitive_results)

        assert mapped[0].bbox.x1 == 200
        assert mapped[0].bbox.y1 == 200
        assert mapped[1].bbox.x1 == 600
        assert mapped[1].bbox.y1 == 200

    def test_to_dict(self):
        """测试字典转换"""
        mapper = CoordinateMapper(
            original_width=1920,
            original_height=1080,
            preprocessed_width=960,
            preprocessed_height=540,
            offset_x=10,
            offset_y=20
        )

        d = mapper.to_dict()

        assert d["original_width"] == 1920
        assert d["original_height"] == 1080
        assert d["preprocessed_width"] == 960
        assert d["preprocessed_height"] == 540
        assert d["offset_x"] == 10
        assert d["offset_y"] == 20
        assert d["scale_x"] == 2.0
        assert d["scale_y"] == 2.0


class TestCreateCoordinateMapper:
    """create_coordinate_mapper 便捷函数测试"""

    def test_create_coordinate_mapper_basic(self):
        """测试基本创建"""
        mapper = create_coordinate_mapper(
            original_width=1920,
            original_height=1080,
            preprocessed_width=960,
            preprocessed_height=540
        )

        assert mapper.original_width == 1920
        assert mapper.original_height == 1080
        assert mapper.scale_x == 2.0
        assert mapper.scale_y == 2.0

    def test_create_coordinate_mapper_with_offset(self):
        """测试带偏移量创建"""
        mapper = create_coordinate_mapper(
            original_width=1920,
            original_height=1080,
            preprocessed_width=800,
            preprocessed_height=600,
            offset_x=100,
            offset_y=50
        )

        assert mapper.offset_x == 100
        assert mapper.offset_y == 50

    def test_create_coordinate_mapper_no_scale(self):
        """测试无缩放创建"""
        mapper = create_coordinate_mapper(
            original_width=1000,
            original_height=1000,
            preprocessed_width=1000,
            preprocessed_height=1000
        )

        assert mapper.scale_x == 1.0
        assert mapper.scale_y == 1.0


class TestEdgeCases:
    """边界情况测试"""

    def test_zero_dimensions(self):
        """测试零尺寸预处理图像"""
        mapper = CoordinateMapper(
            original_width=1920,
            original_height=1080,
            preprocessed_width=0,
            preprocessed_height=0
        )

        # 缩放比例应该为1.0（避免除零）
        assert mapper.scale_x == 1.0
        assert mapper.scale_y == 1.0

    def test_map_negative_coordinates(self):
        """测试负数坐标映射"""
        mapper = CoordinateMapper(
            original_width=1920,
            original_height=1080,
            preprocessed_width=960,
            preprocessed_height=540
        )

        bbox = BoundingBox(x1=-10, y1=-10, x2=50, y2=50)
        mapped = mapper.map_to_original(bbox)

        # 负数坐标应该被限制为0
        assert mapped.x1 >= 0
        assert mapped.y1 >= 0

    def test_large_expansion(self):
        """测试大范围扩展"""
        mapper = CoordinateMapper(
            original_width=100,
            original_height=100,
            preprocessed_width=50,
            preprocessed_height=50
        )

        bbox = BoundingBox(x1=50, y1=50, x2=60, y2=60)
        expanded = mapper.expand_bbox(bbox, 100)

        # 应该被限制在图像边界内
        assert expanded.x1 >= 0
        assert expanded.y1 >= 0
        assert expanded.x2 <= 100
        assert expanded.y2 <= 100


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
