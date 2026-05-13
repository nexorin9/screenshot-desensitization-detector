"""
脱敏评分引擎 - 基于检测到的敏感信息类型、数量、分布计算脱敏评分
"""

from typing import List, Dict, Optional
from dataclasses import dataclass

from .models import (
    SensitiveInfoResult,
    ScreenshotAnalysis,
    StatisticsSummary,
    SeverityLevel,
    SensitiveType,
    Config
)


@dataclass
class ScoreDetail:
    """评分详情"""
    base_score: float = 100.0        # 基础分
    deduction: float = 0.0           # 扣分
    final_score: float = 100.0       # 最终分
    type_deductions: Dict[str, float] = None  # 各类型扣分

    def __post_init__(self):
        if self.type_deductions is None:
            self.type_deductions = {}


class ScoringEngine:
    """脱敏评分引擎"""

    # 默认权重配置
    DEFAULT_WEIGHTS = {
        SensitiveType.CHINESE_NAME: 8.0,
        SensitiveType.PHONE_NUMBER: 10.0,
        SensitiveType.ID_CARD: 15.0,
        SensitiveType.ADDRESS: 6.0,
        SensitiveType.DIAGNOSIS: 12.0,
        SensitiveType.AMOUNT: 7.0,
        SensitiveType.HOSPITAL_NUMBER: 9.0,
        SensitiveType.MEDICAL_INSURANCE: 14.0,
        SensitiveType.BANK_CARD: 13.0,
        SensitiveType.EMAIL: 5.0,
        SensitiveType.BIRTHDAY: 4.0,
        SensitiveType.FAMILY_CONTACT: 8.0,
        SensitiveType.UNKNOWN: 3.0
    }

    # 严重度级别阈值
    DEFAULT_THRESHOLDS = {
        "critical": 30.0,
        "warning": 70.0
    }

    def __init__(self, config: Optional[Config] = None):
        """
        初始化评分引擎

        Args:
            config: 配置对象，如果为None则使用默认配置
        """
        self.config = config or Config.default_config()
        self.weights = self._load_weights()
        self.thresholds = self._load_thresholds()

    def _load_weights(self) -> Dict[str, float]:
        """加载权重配置"""
        if self.config.sensitive_type_weights:
            return self.config.sensitive_type_weights
        return {k.value: v for k, v in self.DEFAULT_WEIGHTS.items()}

    def _load_thresholds(self) -> Dict[str, float]:
        """加载评分阈值"""
        if self.config.scoring_thresholds:
            return self.config.scoring_thresholds
        return self.DEFAULT_THRESHOLDS.copy()

    def calculate_score(self, analysis: ScreenshotAnalysis) -> ScoreDetail:
        """
        计算单张截图的脱敏评分

        Args:
            analysis: 截图分析结果

        Returns:
            ScoreDetail: 评分详情
        """
        detail = ScoreDetail()
        type_deductions: Dict[str, float] = {}

        if not analysis.sensitive_items:
            detail.final_score = 100.0
            return detail

        # 按类型分组统计
        type_counts: Dict[str, int] = {}
        for item in analysis.sensitive_items:
            type_key = item.sensitive_type.value
            type_counts[type_key] = type_counts.get(type_key, 0) + 1

        # 计算每种类型的扣分
        total_deduction = 0.0
        for type_key, count in type_counts.items():
            weight = self.weights.get(type_key, 5.0)

            # 扣分公式：基础权重 * 数量 * 衰减因子
            # 第一项扣全分，后续递减
            deduction = 0.0
            for i in range(count):
                if i == 0:
                    deduction += weight
                else:
                    # 衰减因子，后续每项减半
                    deduction += weight * (0.5 ** i)

            type_deductions[type_key] = round(deduction, 2)
            total_deduction += deduction

        detail.type_deductions = type_deductions
        detail.deduction = round(total_deduction, 2)
        detail.final_score = max(0.0, round(100.0 - total_deduction, 2))

        return detail

    def get_severity_level(self, score: float) -> SeverityLevel:
        """
        根据评分获取严重度级别

        Args:
            score: 脱敏评分 (0-100)

        Returns:
            SeverityLevel: 严重度级别
        """
        if score < self.thresholds.get("critical", 30.0):
            return SeverityLevel.CRITICAL
        elif score < self.thresholds.get("warning", 70.0):
            return SeverityLevel.WARNING
        else:
            return SeverityLevel.INFO

    def generate_summary(self, analyses: List[ScreenshotAnalysis]) -> StatisticsSummary:
        """
        生成批量分析的统计摘要

        Args:
            analyses: 截图分析结果列表

        Returns:
            StatisticsSummary: 统计摘要
        """
        if not analyses:
            return StatisticsSummary()

        total_sensitive = sum(a.get_sensitive_count() for a in analyses)
        total_score = sum(a.desensitization_score for a in analyses)
        avg_score = total_score / len(analyses) if analyses else 100.0

        critical_count = 0
        warning_count = 0
        info_count = 0
        type_distribution: Dict[str, int] = {}

        for analysis in analyses:
            # 统计严重度
            if analysis.severity_level == SeverityLevel.CRITICAL:
                critical_count += 1
            elif analysis.severity_level == SeverityLevel.WARNING:
                warning_count += 1
            else:
                info_count += 1

            # 统计类型分布
            for item in analysis.sensitive_items:
                type_key = item.sensitive_type.value
                type_distribution[type_key] = type_distribution.get(type_key, 0) + 1

        return StatisticsSummary(
            total_screenshots=len(analyses),
            total_sensitive_items=total_sensitive,
            avg_score=round(avg_score, 2),
            critical_count=critical_count,
            warning_count=warning_count,
            info_count=info_count,
            type_distribution=type_distribution
        )

    def update_analysis_score(self, analysis: ScreenshotAnalysis) -> ScreenshotAnalysis:
        """
        更新分析结果的评分和严重度

        Args:
            analysis: 截图分析结果

        Returns:
            ScreenshotAnalysis: 更新后的分析结果
        """
        score_detail = self.calculate_score(analysis)
        analysis.desensitization_score = score_detail.final_score
        analysis.severity_level = self.get_severity_level(score_detail.final_score)
        return analysis

    def get_score_description(self, score: float) -> str:
        """
        获取评分的文字描述

        Args:
            score: 脱敏评分

        Returns:
            str: 评分描述
        """
        if score >= 90:
            return "优秀"
        elif score >= 70:
            return "良好"
        elif score >= 50:
            return "一般"
        elif score >= 30:
            return "较差"
        else:
            return "危险"

    def get_suggestions(self, analysis: ScreenshotAnalysis) -> List[str]:
        """
        根据分析结果生成整改建议

        Args:
            analysis: 截图分析结果

        Returns:
            List[str]: 整改建议列表
        """
        suggestions = []

        if not analysis.sensitive_items:
            suggestions.append("未检测到敏感信息，脱敏处理良好。")
            return suggestions

        # 按严重度排序
        sorted_items = sorted(
            analysis.sensitive_items,
            key=lambda x: (
                0 if x.severity == SeverityLevel.CRITICAL else
                1 if x.severity == SeverityLevel.WARNING else 2
            )
        )

        # 按类型分组给出建议
        type_suggestions = {
            SensitiveType.CHINESE_NAME: "建议对患者姓名进行脱敏处理（如：张*）",
            SensitiveType.PHONE_NUMBER: "建议对手机号码进行脱敏处理（如：138****5678）",
            SensitiveType.ID_CARD: "建议对身份证号进行脱敏处理（如：110101*******1234）",
            SensitiveType.ADDRESS: "建议对详细地址进行脱敏处理（如：北京市***区）",
            SensitiveType.DIAGNOSIS: "建议对诊断信息进行脱敏处理（如：疾病名称*）",
            SensitiveType.AMOUNT: "如非必要，建议对费用金额进行脱敏处理",
            SensitiveType.HOSPITAL_NUMBER: "建议对住院号/门诊号进行脱敏处理",
            SensitiveType.MEDICAL_INSURANCE: "建议对医保卡号进行脱敏处理",
            SensitiveType.BANK_CARD: "建议对银行卡号进行脱敏处理",
            SensitiveType.EMAIL: "建议对电子邮箱进行脱敏处理",
            SensitiveType.BIRTHDAY: "建议对出生日期进行脱敏处理",
            SensitiveType.FAMILY_CONTACT: "建议对家属联系信息进行脱敏处理",
            SensitiveType.UNKNOWN: "建议人工复核此敏感信息"
        }

        mentioned_types = set()
        for item in sorted_items:
            type_key = item.sensitive_type
            if type_key not in mentioned_types:
                suggestions.append(type_suggestions.get(type_key, f"建议对{type_key.value}进行脱敏处理"))
                mentioned_types.add(type_key)

        return suggestions


def create_scoring_engine(config: Optional[Config] = None) -> ScoringEngine:
    """
    创建评分引擎的便捷函数

    Args:
        config: 配置对象

    Returns:
        ScoringEngine: 评分引擎实例
    """
    return ScoringEngine(config)
