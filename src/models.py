"""
数据模型模块 - 存储OCR识别结果、敏感信息检测结果和最终报告数据
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Optional, Any
from datetime import datetime


class SensitiveType(Enum):
    """敏感信息类型枚举"""
    CHINESE_NAME = "chinese_name"           # 中文姓名
    PHONE_NUMBER = "phone_number"           # 手机号
    ID_CARD = "id_card"                     # 身份证号
    ADDRESS = "address"                      # 地址
    DIAGNOSIS = "diagnosis"                 # 诊断信息
    AMOUNT = "amount"                        # 费用金额
    HOSPITAL_NUMBER = "hospital_number"     # 住院号/门诊号
    MEDICAL_INSURANCE = "medical_insurance" # 医保卡号
    BANK_CARD = "bank_card"                  # 银行卡号
    EMAIL = "email"                          # 邮箱
    BIRTHDAY = "birthday"                    # 出生日期
    FAMILY_CONTACT = "family_contact"       # 家属联系信息
    UNKNOWN = "unknown"                      # 未知类型


class SeverityLevel(Enum):
    """严重度级别枚举"""
    CRITICAL = "critical"   # 严重
    WARNING = "warning"     # 警告
    INFO = "info"           # 提示


@dataclass
class BoundingBox:
    """边界框坐标"""
    x1: int = 0          # 左上角 x 坐标
    y1: int = 0          # 左上角 y 坐标
    x2: int = 0          # 右下角 x 坐标
    y2: int = 0          # 右下角 y 坐标

    def to_dict(self) -> Dict[str, int]:
        """转换为字典格式"""
        return {
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2
        }

    @classmethod
    def from_list(cls, coords: List[float]) -> "BoundingBox":
        """从列表创建边界框 [x1, y1, x2, y2]"""
        if len(coords) >= 4:
            return cls(
                x1=int(coords[0]),
                y1=int(coords[1]),
                x2=int(coords[2]),
                y2=int(coords[3])
            )
        return cls()


@dataclass
class OCRResult:
    """OCR识别结果"""
    text: str = ""                    # 识别出的文本
    confidence: float = 0.0           # 置信度 (0.0 - 1.0)
    bbox: Optional[BoundingBox] = None  # 文本框位置
    language: str = "chinese"        # 语言类型

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "text": self.text,
            "confidence": self.confidence,
            "bbox": self.bbox.to_dict() if self.bbox else None,
            "language": self.language
        }


@dataclass
class SensitiveInfoResult:
    """敏感信息检测结果"""
    sensitive_type: SensitiveType      # 敏感信息类型
    text: str = ""                     # 匹配的文本
    bbox: Optional[BoundingBox] = None  # 位置坐标
    confidence: float = 0.0            # 检测置信度
    rule_description: str = ""         # 匹配的规则描述
    severity: SeverityLevel = SeverityLevel.INFO  # 严重度级别
    suggestion: str = ""               # 整改建议

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "sensitive_type": self.sensitive_type.value,
            "text": self.text,
            "bbox": self.bbox.to_dict() if self.bbox else None,
            "confidence": self.confidence,
            "rule_description": self.rule_description,
            "severity": self.severity.value,
            "suggestion": self.suggestion
        }


@dataclass
class ScreenshotAnalysis:
    """单张截图分析结果"""
    filename: str = ""                              # 文件名
    filepath: str = ""                              # 文件路径
    ocr_results: List[OCRResult] = field(default_factory=list)  # OCR识别结果
    sensitive_items: List[SensitiveInfoResult] = field(default_factory=list)  # 检测到的敏感项
    desensitization_score: float = 100.0           # 脱敏评分 (0-100)
    severity_level: SeverityLevel = SeverityLevel.INFO  # 整体严重度
    processing_time: float = 0.0                    # 处理耗时(秒)
    image_width: int = 0                             # 图片宽度
    image_height: int = 0                            # 图片高度
    analyzed_at: Optional[datetime] = None         # 分析时间

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "filename": self.filename,
            "filepath": self.filepath,
            "ocr_results": [r.to_dict() for r in self.ocr_results],
            "sensitive_items": [item.to_dict() for item in self.sensitive_items],
            "desensitization_score": self.desensitization_score,
            "severity_level": self.severity_level.value,
            "processing_time": self.processing_time,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "analyzed_at": self.analyzed_at.isoformat() if self.analyzed_at else None
        }

    def get_sensitive_count(self) -> int:
        """获取敏感信息数量"""
        return len(self.sensitive_items)

    def get_sensitive_count_by_type(self, sensitive_type: SensitiveType) -> int:
        """获取指定类型的敏感信息数量"""
        return sum(1 for item in self.sensitive_items if item.sensitive_type == sensitive_type)

    def has_critical(self) -> bool:
        """是否包含严重级别敏感信息"""
        return any(item.severity == SeverityLevel.CRITICAL for item in self.sensitive_items)


@dataclass
class StatisticsSummary:
    """统计汇总"""
    total_screenshots: int = 0           # 总截图数
    total_sensitive_items: int = 0      # 总敏感项数
    avg_score: float = 100.0            # 平均脱敏评分
    critical_count: int = 0             # 严重项数
    warning_count: int = 0              # 警告项数
    info_count: int = 0                 # 提示项数
    type_distribution: Dict[str, int] = field(default_factory=dict)  # 类型分布

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "total_screenshots": self.total_screenshots,
            "total_sensitive_items": self.total_sensitive_items,
            "avg_score": round(self.avg_score, 2),
            "critical_count": self.critical_count,
            "warning_count": self.warning_count,
            "info_count": self.info_count,
            "type_distribution": self.type_distribution
        }


@dataclass
class ProblemItem:
    """问题清单项"""
    filename: str = ""                  # 文件名
    sensitive_type: str = ""            # 敏感类型
    text_preview: str = ""              # 文本预览(脱敏)
    severity: str = ""                   # 严重度
    location: str = ""                  # 位置描述
    suggestion: str = ""                # 整改建议

    def to_dict(self) -> Dict[str, str]:
        """转换为字典格式"""
        return {
            "filename": self.filename,
            "sensitive_type": self.sensitive_type,
            "text_preview": self.text_preview,
            "severity": self.severity,
            "location": self.location,
            "suggestion": self.suggestion
        }


@dataclass
class ReportData:
    """报告数据"""
    overview: Dict[str, Any] = field(default_factory=dict)      # 总览
    problem_list: List[ProblemItem] = field(default_factory=list)  # 问题清单
    statistics: StatisticsSummary = field(default_factory=StatisticsSummary)  # 统计汇总
    generated_at: Optional[datetime] = None                    # 生成时间
    report_version: str = "1.0"                                # 报告版本

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "overview": self.overview,
            "problem_list": [p.to_dict() for p in self.problem_list],
            "statistics": self.statistics.to_dict(),
            "generated_at": self.generated_at.isoformat() if self.generated_at else None,
            "report_version": self.report_version
        }


@dataclass
class Config:
    """配置数据类"""
    sensitive_type_weights: Dict[str, float] = field(default_factory=dict)  # 敏感类型权重
    detection_rules: Dict[str, bool] = field(default_factory=dict)         # 检测规则开关
    scoring_thresholds: Dict[str, float] = field(default_factory=dict)    # 评分阈值
    image_max_size: int = 2048                                             # 图片最大尺寸
    ocr_lang: str = "ch"                                                    # OCR语言
    output_formats: List[str] = field(default_factory=lambda: ["html"])     # 输出格式

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "sensitive_type_weights": self.sensitive_type_weights,
            "detection_rules": self.detection_rules,
            "scoring_thresholds": self.scoring_thresholds,
            "image_max_size": self.image_max_size,
            "ocr_lang": self.ocr_lang,
            "output_formats": self.output_formats
        }

    @classmethod
    def default_config(cls) -> "Config":
        """创建默认配置"""
        return cls(
            sensitive_type_weights={
                "chinese_name": 8.0,
                "phone_number": 10.0,
                "id_card": 15.0,
                "address": 6.0,
                "diagnosis": 12.0,
                "amount": 7.0,
                "hospital_number": 9.0,
                "medical_insurance": 14.0,
                "bank_card": 13.0,
                "email": 5.0,
                "birthday": 4.0,
                "family_contact": 8.0
            },
            detection_rules={
                "chinese_name": True,
                "phone_number": True,
                "id_card": True,
                "address": True,
                "diagnosis": True,
                "amount": True,
                "hospital_number": True,
                "medical_insurance": True,
                "bank_card": True,
                "email": True,
                "birthday": True,
                "family_contact": True
            },
            scoring_thresholds={
                "critical": 30.0,    # 低于此分数为严重
                "warning": 70.0,     # 低于此分数为警告
                "info": 100.0        # 正常为100分
            },
            image_max_size=2048,
            ocr_lang="ch",
            output_formats=["html"]
        )


@dataclass
class BatchAnalysisResult:
    """批量分析结果"""
    analyses: List[ScreenshotAnalysis] = field(default_factory=list)  # 各截图分析结果
    summary: StatisticsSummary = field(default_factory=StatisticsSummary)  # 汇总统计
    total_processing_time: float = 0.0                               # 总处理耗时
    success_count: int = 0                                            # 成功数
    failure_count: int = 0                                            # 失败数

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "analyses": [a.to_dict() for a in self.analyses],
            "summary": self.summary.to_dict(),
            "total_processing_time": round(self.total_processing_time, 2),
            "success_count": self.success_count,
            "failure_count": self.failure_count
        }
