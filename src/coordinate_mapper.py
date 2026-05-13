"""
坐标映射模块 - 实现OCR识别的文本框坐标与原始图片坐标的映射
支持在原图上标注敏感信息位置
"""

import math
import os
import sys
from typing import List, Optional, Tuple, Dict, Any
from dataclasses import dataclass

# 处理相对导入问题
if __name__ == "coordinate_mapper" or "." not in __name__:
    # 直接运行或包内导入
    from models import BoundingBox, OCRResult, SensitiveInfoResult
else:
    # 作为包导入
    from .models import BoundingBox, OCRResult, SensitiveInfoResult


@dataclass
class CoordinateMapper:
    """坐标映射器 - 将预处理后的图像坐标映射回原始图像坐标"""

    original_width: int = 0       # 原始图像宽度
    original_height: int = 0       # 原始图像高度
    preprocessed_width: int = 0    # 预处理后图像宽度
    preprocessed_height: int = 0   # 预处理后图像高度
    offset_x: int = 0              # X轴偏移量
    offset_y: int = 0              # Y轴偏移量
    scale_x: float = 1.0           # X轴缩放比例
    scale_y: float = 1.0           # Y轴缩放比例

    def __post_init__(self):
        """初始化后处理 - 计算缩放和偏移参数"""
        if self.preprocessed_width > 0 and self.original_width > 0:
            self.scale_x = self.original_width / self.preprocessed_width
        if self.preprocessed_height > 0 and self.original_height > 0:
            self.scale_y = self.original_height / self.preprocessed_height

    def map_to_original(self, bbox: BoundingBox) -> BoundingBox:
        """
        将预处理图像的坐标映射回原始图像坐标

        Args:
            bbox: 预处理图像中的边界框

        Returns:
            原始图像中的边界框
        """
        return BoundingBox(
            x1=self._clamp(int(bbox.x1 * self.scale_x + self.offset_x), 0, self.original_width),
            y1=self._clamp(int(bbox.y1 * self.scale_y + self.offset_y), 0, self.original_height),
            x2=self._clamp(int(bbox.x2 * self.scale_x + self.offset_x), 0, self.original_width),
            y2=self._clamp(int(bbox.y2 * self.scale_y + self.offset_y), 0, self.original_height)
        )

    def map_to_preprocessed(self, bbox: BoundingBox) -> BoundingBox:
        """
        将原始图像的坐标映射到预处理图像坐标

        Args:
            bbox: 原始图像中的边界框

        Returns:
            预处理图像中的边界框
        """
        return BoundingBox(
            x1=max(0, int((bbox.x1 - self.offset_x) / self.scale_x)),
            y1=max(0, int((bbox.y1 - self.offset_y) / self.scale_y)),
            x2=max(0, int((bbox.x2 - self.offset_x) / self.scale_x)),
            y2=max(0, int((bbox.y2 - self.offset_y) / self.scale_y))
        )

    def _clamp(self, value: int, min_val: int, max_val: int) -> int:
        """将值限制在指定范围内"""
        return max(min_val, min(max_val, value))

    def calculate_bounding_box(self, bboxes: List[BoundingBox], padding: int = 5) -> Optional[BoundingBox]:
        """
        合并多个邻近的文本框，计算合并后的边界框

        Args:
            bboxes: 边界框列表
            padding: 内边距（像素）

        Returns:
            合并后的边界框，如果列表为空则返回None
        """
        if not bboxes:
            return None

        min_x1 = min(b.x1 for b in bboxes)
        min_y1 = min(b.y1 for b in bboxes)
        max_x2 = max(b.x2 for b in bboxes)
        max_y2 = max(b.y2 for b in bboxes)

        return BoundingBox(
            x1=max(0, min_x1 - padding),
            y1=max(0, min_y1 - padding),
            x2=min(self.original_width, max_x2 + padding),
            y2=min(self.original_height, max_y2 + padding)
        )

    def get_roi(self, bbox: BoundingBox, image_array) -> Optional:
        """
        从图像中提取感兴趣区域（ROI）

        Args:
            bbox: 边界框
            image_array: 图像numpy数组

        Returns:
            ROI图像数组，如果坐标无效则返回None
        """
        try:
            x1, y1, x2, y2 = bbox.x1, bbox.y1, bbox.x2, bbox.y2

            # 边界检查
            if x1 >= x2 or y1 >= y2:
                return None
            if x1 < 0 or y1 < 0 or x2 > image_array.shape[1] or y2 > image_array.shape[0]:
                return None

            return image_array[y1:y2, x1:x2]
        except Exception:
            return None

    def expand_bbox(self, bbox: BoundingBox, expand_pixels: int) -> BoundingBox:
        """
        扩展边界框区域

        Args:
            bbox: 原始边界框
            expand_pixels: 扩展像素数

        Returns:
            扩展后的边界框
        """
        return BoundingBox(
            x1=max(0, bbox.x1 - expand_pixels),
            y1=max(0, bbox.y1 - expand_pixels),
            x2=min(self.original_width, bbox.x2 + expand_pixels),
            y2=min(self.original_height, bbox.y2 + expand_pixels)
        )

    def is_bbox_valid(self, bbox: BoundingBox) -> bool:
        """
        检查边界框是否有效

        Args:
            bbox: 边界框

        Returns:
            是否有效
        """
        return (
            bbox.x1 < bbox.x2 and
            bbox.y1 < bbox.y2 and
            bbox.x1 >= 0 and
            bbox.y1 >= 0 and
            bbox.x2 <= self.original_width and
            bbox.y2 <= self.original_height
        )

    def get_distance(self, bbox1: BoundingBox, bbox2: BoundingBox) -> float:
        """
        计算两个边界框中心点之间的距离

        Args:
            bbox1: 第一个边界框
            bbox2: 第二个边界框

        Returns:
            中心点距离（欧几里得距离）
        """
        center1_x = (bbox1.x1 + bbox1.x2) / 2
        center1_y = (bbox1.y1 + bbox1.y2) / 2
        center2_x = (bbox2.x1 + bbox2.x2) / 2
        center2_y = (bbox2.y1 + bbox2.y2) / 2

        return math.sqrt((center2_x - center1_x) ** 2 + (center2_y - center1_y) ** 2)

    def are_bboxes_overlapping(self, bbox1: BoundingBox, bbox2: BoundingBox) -> bool:
        """
        检查两个边界框是否重叠（边对边接触不算重叠）

        Args:
            bbox1: 第一个边界框
            bbox2: 第二个边界框

        Returns:
            是否重叠
        """
        return not (
            bbox1.x2 <= bbox2.x1 or
            bbox2.x2 <= bbox1.x1 or
            bbox1.y2 <= bbox2.y1 or
            bbox2.y2 <= bbox1.y1
        )

    def group_overlapping_bboxes(
        self,
        bboxes: List[BoundingBox],
        distance_threshold: float = 50.0
    ) -> List[List[BoundingBox]]:
        """
        将距离较近的边界框分组

        Args:
            bboxes: 边界框列表
            distance_threshold: 距离阈值

        Returns:
            分组后的边界框列表
        """
        if not bboxes:
            return []

        groups = []
        used = set()

        for i, bbox in enumerate(bboxes):
            if i in used:
                continue

            group = [bbox]
            used.add(i)

            for j, other_bbox in enumerate(bboxes):
                if j in used:
                    continue

                if self.get_distance(bbox, other_bbox) <= distance_threshold:
                    group.append(other_bbox)
                    used.add(j)

            groups.append(group)

        return groups

    def map_ocr_results_to_original(self, ocr_results: List[OCRResult]) -> List[OCRResult]:
        """
        将OCR结果列表中的所有坐标映射到原始图像

        Args:
            ocr_results: OCR识别结果列表

        Returns:
            映射后的OCR结果列表
        """
        mapped_results = []
        for result in ocr_results:
            if result.bbox:
                mapped_bbox = self.map_to_original(result.bbox)
                result.bbox = mapped_bbox
            mapped_results.append(result)
        return mapped_results

    def map_sensitive_results_to_original(
        self,
        sensitive_results: List[SensitiveInfoResult]
    ) -> List[SensitiveInfoResult]:
        """
        将敏感信息检测结果列表中的所有坐标映射到原始图像

        Args:
            sensitive_results: 敏感信息检测结果列表

        Returns:
            映射后的敏感信息检测结果列表
        """
        mapped_results = []
        for result in sensitive_results:
            if result.bbox:
                mapped_bbox = self.map_to_original(result.bbox)
                result.bbox = mapped_bbox
            mapped_results.append(result)
        return mapped_results

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "original_width": self.original_width,
            "original_height": self.original_height,
            "preprocessed_width": self.preprocessed_width,
            "preprocessed_height": self.preprocessed_height,
            "offset_x": self.offset_x,
            "offset_y": self.offset_y,
            "scale_x": self.scale_x,
            "scale_y": self.scale_y
        }


def create_coordinate_mapper(
    original_width: int,
    original_height: int,
    preprocessed_width: int,
    preprocessed_height: int,
    offset_x: int = 0,
    offset_y: int = 0
) -> CoordinateMapper:
    """
    创建坐标映射器的便捷函数

    Args:
        original_width: 原始图像宽度
        original_height: 原始图像高度
        preprocessed_width: 预处理后图像宽度
        preprocessed_height: 预处理后图像高度
        offset_x: X轴偏移量
        offset_y: Y轴偏移量

    Returns:
        CoordinateMapper实例
    """
    return CoordinateMapper(
        original_width=original_width,
        original_height=original_height,
        preprocessed_width=preprocessed_width,
        preprocessed_height=preprocessed_height,
        offset_x=offset_x,
        offset_y=offset_y
    )
