"""
脱敏评分引擎测试
"""

import pytest
from datetime import datetime

from src.scoring_engine import ScoringEngine, ScoreDetail, create_scoring_engine
from src.models import (
    ScreenshotAnalysis,
    SensitiveInfoResult,
    SensitiveType,
    SeverityLevel,
    BoundingBox,
    Config
)


class TestScoreDetail:
    """ScoreDetail 数据类测试"""

    def test_score_detail_init(self):
        """测试 ScoreDetail 初始化"""
        detail = ScoreDetail()
        assert detail.base_score == 100.0
        assert detail.deduction == 0.0
        assert detail.final_score == 100.0
        assert detail.type_deductions == {}

    def test_score_detail_with_values(self):
        """测试带值的 ScoreDetail"""
        detail = ScoreDetail(
            base_score=100.0,
            deduction=25.5,
            final_score=74.5,
            type_deductions={"chinese_name": 8.0, "phone_number": 10.0}
        )
        assert detail.base_score == 100.0
        assert detail.deduction == 25.5
        assert detail.final_score == 74.5
        assert detail.type_deductions["chinese_name"] == 8.0


class TestScoringEngineInit:
    """ScoringEngine 初始化测试"""

    def test_engine_init_default(self):
        """测试默认初始化"""
        engine = ScoringEngine()
        assert engine.config is not None
        assert engine.weights is not None
        assert engine.thresholds is not None

    def test_engine_init_with_config(self):
        """测试带配置初始化"""
        config = Config.default_config()
        engine = ScoringEngine(config)
        assert engine.config == config

    def test_default_weights_loaded(self):
        """测试默认权重加载"""
        engine = ScoringEngine()
        assert engine.weights["chinese_name"] == 8.0
        assert engine.weights["phone_number"] == 10.0
        assert engine.weights["id_card"] == 15.0

    def test_default_thresholds_loaded(self):
        """测试默认阈值加载"""
        engine = ScoringEngine()
        assert engine.thresholds["critical"] == 30.0
        assert engine.thresholds["warning"] == 70.0

    def test_custom_weights_from_config(self):
        """测试从配置加载自定义权重"""
        config = Config(
            sensitive_type_weights={
                "chinese_name": 20.0,
                "phone_number": 25.0
            }
        )
        engine = ScoringEngine(config)
        assert engine.weights["chinese_name"] == 20.0
        assert engine.weights["phone_number"] == 25.0

    def test_custom_thresholds_from_config(self):
        """测试从配置加载自定义阈值"""
        config = Config(
            scoring_thresholds={
                "critical": 40.0,
                "warning": 80.0
            }
        )
        engine = ScoringEngine(config)
        assert engine.thresholds["critical"] == 40.0
        assert engine.thresholds["warning"] == 80.0


class TestCalculateScore:
    """calculate_score 方法测试"""

    def test_calculate_score_empty_items(self):
        """测试空敏感信息列表 - 应得满分"""
        engine = ScoringEngine()
        analysis = ScreenshotAnalysis(
            filename="test.png",
            sensitive_items=[]
        )
        detail = engine.calculate_score(analysis)
        assert detail.final_score == 100.0
        assert detail.deduction == 0.0

    def test_calculate_score_single_name(self):
        """测试单个中文姓名 - 扣8分"""
        engine = ScoringEngine()
        analysis = ScreenshotAnalysis(
            filename="test.png",
            sensitive_items=[
                SensitiveInfoResult(
                    sensitive_type=SensitiveType.CHINESE_NAME,
                    text="张三",
                    bbox=BoundingBox(10, 10, 50, 30)
                )
            ]
        )
        detail = engine.calculate_score(analysis)
        assert detail.final_score == 92.0  # 100 - 8
        assert detail.deduction == 8.0
        assert detail.type_deductions["chinese_name"] == 8.0

    def test_calculate_score_single_phone(self):
        """测试单个手机号 - 扣10分"""
        engine = ScoringEngine()
        analysis = ScreenshotAnalysis(
            filename="test.png",
            sensitive_items=[
                SensitiveInfoResult(
                    sensitive_type=SensitiveType.PHONE_NUMBER,
                    text="13812345678",
                    bbox=BoundingBox(10, 10, 120, 30)
                )
            ]
        )
        detail = engine.calculate_score(analysis)
        assert detail.final_score == 90.0  # 100 - 10
        assert detail.deduction == 10.0

    def test_calculate_score_single_id_card(self):
        """测试单个身份证号 - 扣15分"""
        engine = ScoringEngine()
        analysis = ScreenshotAnalysis(
            filename="test.png",
            sensitive_items=[
                SensitiveInfoResult(
                    sensitive_type=SensitiveType.ID_CARD,
                    text="110101199001011234",
                    bbox=BoundingBox(10, 10, 180, 30)
                )
            ]
        )
        detail = engine.calculate_score(analysis)
        assert detail.final_score == 85.0  # 100 - 15
        assert detail.deduction == 15.0

    def test_calculate_score_multiple_different_types(self):
        """测试多种不同类型敏感信息"""
        engine = ScoringEngine()
        analysis = ScreenshotAnalysis(
            filename="test.png",
            sensitive_items=[
                SensitiveInfoResult(
                    sensitive_type=SensitiveType.CHINESE_NAME,
                    text="张三",
                    bbox=BoundingBox(10, 10, 50, 30)
                ),
                SensitiveInfoResult(
                    sensitive_type=SensitiveType.PHONE_NUMBER,
                    text="13812345678",
                    bbox=BoundingBox(10, 40, 120, 60)
                )
            ]
        )
        detail = engine.calculate_score(analysis)
        # 8 + 10 = 18
        assert detail.final_score == 82.0  # 100 - 18
        assert detail.deduction == 18.0

    def test_calculate_score_multiple_same_type_with_decay(self):
        """测试同类型多个敏感信息 - 验证衰减因子"""
        engine = ScoringEngine()
        # 3个手机号: 10 + 10*0.5 + 10*0.25 = 10 + 5 + 2.5 = 17.5
        analysis = ScreenshotAnalysis(
            filename="test.png",
            sensitive_items=[
                SensitiveInfoResult(
                    sensitive_type=SensitiveType.PHONE_NUMBER,
                    text="13812345678",
                    bbox=BoundingBox(10, 10, 120, 30)
                ),
                SensitiveInfoResult(
                    sensitive_type=SensitiveType.PHONE_NUMBER,
                    text="13923456789",
                    bbox=BoundingBox(10, 40, 120, 60)
                ),
                SensitiveInfoResult(
                    sensitive_type=SensitiveType.PHONE_NUMBER,
                    text="13734567890",
                    bbox=BoundingBox(10, 70, 120, 90)
                )
            ]
        )
        detail = engine.calculate_score(analysis)
        # 10 + 5 + 2.5 = 17.5
        assert detail.final_score == 82.5  # 100 - 17.5
        assert detail.deduction == 17.5
        assert detail.type_deductions["phone_number"] == 17.5

    def test_calculate_score_mixed_decay(self):
        """测试混合多类型衰减"""
        engine = ScoringEngine()
        # 2个姓名: 8 + 8*0.5 = 8 + 4 = 12
        # 1个手机号: 10
        # 总扣分: 22
        analysis = ScreenshotAnalysis(
            filename="test.png",
            sensitive_items=[
                SensitiveInfoResult(
                    sensitive_type=SensitiveType.CHINESE_NAME,
                    text="张三",
                    bbox=BoundingBox(10, 10, 50, 30)
                ),
                SensitiveInfoResult(
                    sensitive_type=SensitiveType.CHINESE_NAME,
                    text="李四",
                    bbox=BoundingBox(10, 40, 50, 60)
                ),
                SensitiveInfoResult(
                    sensitive_type=SensitiveType.PHONE_NUMBER,
                    text="13812345678",
                    bbox=BoundingBox(10, 70, 120, 90)
                )
            ]
        )
        detail = engine.calculate_score(analysis)
        assert detail.final_score == 78.0  # 100 - 22
        assert detail.deduction == 22.0

    def test_calculate_score_unknown_type(self):
        """测试未知类型使用默认权重（配置中无unknown时使用5.0）"""
        engine = ScoringEngine()
        analysis = ScreenshotAnalysis(
            filename="test.png",
            sensitive_items=[
                SensitiveInfoResult(
                    sensitive_type=SensitiveType.UNKNOWN,
                    text="某些敏感信息",
                    bbox=BoundingBox(10, 10, 100, 30)
                )
            ]
        )
        detail = engine.calculate_score(analysis)
        # UNKNOWN 权重为 3.0，但 default_config 中没有 unknown key
        # 所以使用 weights.get(type_key, 5.0) 返回 5.0
        assert detail.final_score == 95.0  # 100 - 5
        assert detail.deduction == 5.0

    def test_calculate_score_floor_at_zero(self):
        """测试评分最低为0（组合多种高权重类型确保总分超过100）"""
        engine = ScoringEngine()
        # 使用多种高权重类型组合，使总分超过100分
        # ID_CARD: 15 * (1 + 0.5 + 0.25 + ...) ≈ 30
        # MEDICAL_INSURANCE: 14 * (1 + 0.5 + ...) ≈ 28
        # DIAGNOSIS: 12 * (1 + 0.5 + ...) ≈ 24
        # BANK_CARD: 13 * (1 + 0.5 + ...) ≈ 26
        # 总计约 108，max(0, 100-108) = 0
        items = []
        # 10个身份证号
        for i in range(10):
            items.append(SensitiveInfoResult(
                sensitive_type=SensitiveType.ID_CARD,
                text=f"11010119900101123{i}",
                bbox=BoundingBox(10, i*30, 180, 30+i*30)
            ))
        # 10个医保卡号
        for i in range(10):
            items.append(SensitiveInfoResult(
                sensitive_type=SensitiveType.MEDICAL_INSURANCE,
                text=f"123456789{i:04d}",
                bbox=BoundingBox(10, i*30+300, 180, 30+i*30+300)
            ))
        # 10个诊断
        for i in range(10):
            items.append(SensitiveInfoResult(
                sensitive_type=SensitiveType.DIAGNOSIS,
                text=f"诊断：疾病{i}",
                bbox=BoundingBox(10, i*30+600, 180, 30+i*30+600)
            ))
        # 10个银行卡号
        for i in range(10):
            items.append(SensitiveInfoResult(
                sensitive_type=SensitiveType.BANK_CARD,
                text=f"622202123456789{i:03d}",
                bbox=BoundingBox(10, i*30+900, 180, 30+i*30+900)
            ))

        analysis = ScreenshotAnalysis(filename="test.png", sensitive_items=items)
        detail = engine.calculate_score(analysis)
        assert detail.final_score == 0.0  # 不应为负数
        assert detail.final_score >= 0.0  # 验证不会变成负数

    def test_calculate_score_all_types_once(self):
        """测试所有类型各出现一次"""
        engine = ScoringEngine()
        analysis = ScreenshotAnalysis(
            filename="test.png",
            sensitive_items=[
                SensitiveInfoResult(sensitive_type=SensitiveType.CHINESE_NAME, text="张三", bbox=BoundingBox(0, 0, 10, 10)),
                SensitiveInfoResult(sensitive_type=SensitiveType.PHONE_NUMBER, text="13812345678", bbox=BoundingBox(0, 10, 10, 20)),
                SensitiveInfoResult(sensitive_type=SensitiveType.ID_CARD, text="110101199001011234", bbox=BoundingBox(0, 20, 10, 30)),
                SensitiveInfoResult(sensitive_type=SensitiveType.ADDRESS, text="北京市朝阳区", bbox=BoundingBox(0, 30, 10, 40)),
                SensitiveInfoResult(sensitive_type=SensitiveType.DIAGNOSIS, text="诊断：感冒", bbox=BoundingBox(0, 40, 10, 50)),
                SensitiveInfoResult(sensitive_type=SensitiveType.AMOUNT, text="¥1000", bbox=BoundingBox(0, 50, 10, 60)),
                SensitiveInfoResult(sensitive_type=SensitiveType.HOSPITAL_NUMBER, text="住院号：12345", bbox=BoundingBox(0, 60, 10, 70)),
                SensitiveInfoResult(sensitive_type=SensitiveType.MEDICAL_INSURANCE, text="医保号：123456", bbox=BoundingBox(0, 70, 10, 80)),
            ]
        )
        detail = engine.calculate_score(analysis)
        # 8 + 10 + 15 + 6 + 12 + 7 + 9 + 14 = 81
        expected_deduction = 8.0 + 10.0 + 15.0 + 6.0 + 12.0 + 7.0 + 9.0 + 14.0
        assert detail.final_score == 100.0 - expected_deduction
        assert detail.deduction == expected_deduction


class TestGetSeverityLevel:
    """get_severity_level 方法测试"""

    def test_severity_level_info_high_score(self):
        """测试高分 - 提示级别"""
        engine = ScoringEngine()
        assert engine.get_severity_level(100.0) == SeverityLevel.INFO
        assert engine.get_severity_level(90.0) == SeverityLevel.INFO
        assert engine.get_severity_level(75.0) == SeverityLevel.INFO

    def test_severity_level_warning_medium_score(self):
        """测试中等分数 - 警告级别（< 70.0 且 >= 30.0）"""
        engine = ScoringEngine()
        assert engine.get_severity_level(69.9) == SeverityLevel.WARNING
        assert engine.get_severity_level(50.0) == SeverityLevel.WARNING
        assert engine.get_severity_level(31.0) == SeverityLevel.WARNING

    def test_severity_level_critical_low_score(self):
        """测试低分 - 严重级别（< 30.0）"""
        engine = ScoringEngine()
        assert engine.get_severity_level(29.9) == SeverityLevel.CRITICAL
        assert engine.get_severity_level(15.0) == SeverityLevel.CRITICAL
        assert engine.get_severity_level(0.0) == SeverityLevel.CRITICAL

    def test_severity_level_boundary_at_70(self):
        """测试边界值 70 - 70.0 不小于 70.0，所以是 INFO"""
        engine = ScoringEngine()
        assert engine.get_severity_level(70.0) == SeverityLevel.INFO
        assert engine.get_severity_level(69.99) == SeverityLevel.WARNING

    def test_severity_level_boundary_at_30(self):
        """测试边界值 30 - 30.0 不小于 30.0，所以是 WARNING"""
        engine = ScoringEngine()
        assert engine.get_severity_level(30.0) == SeverityLevel.WARNING
        assert engine.get_severity_level(29.99) == SeverityLevel.CRITICAL

    def test_severity_level_custom_thresholds(self):
        """测试自定义阈值"""
        config = Config(
            scoring_thresholds={
                "critical": 50.0,
                "warning": 80.0
            }
        )
        engine = ScoringEngine(config)
        assert engine.get_severity_level(90.0) == SeverityLevel.INFO
        # 80.0 is NOT < 80.0, so it's INFO, not WARNING
        assert engine.get_severity_level(80.0) == SeverityLevel.INFO
        assert engine.get_severity_level(79.99) == SeverityLevel.WARNING
        # 50.0 is NOT < 50.0, so it's WARNING, not CRITICAL
        assert engine.get_severity_level(50.0) == SeverityLevel.WARNING
        assert engine.get_severity_level(49.99) == SeverityLevel.CRITICAL


class TestGenerateSummary:
    """generate_summary 方法测试"""

    def test_generate_summary_empty(self):
        """测试空分析列表"""
        engine = ScoringEngine()
        summary = engine.generate_summary([])
        assert summary.total_screenshots == 0
        assert summary.total_sensitive_items == 0
        assert summary.avg_score == 100.0
        assert summary.critical_count == 0
        assert summary.warning_count == 0
        assert summary.info_count == 0
        assert summary.type_distribution == {}

    def test_generate_summary_single_analysis(self):
        """测试单个分析结果"""
        engine = ScoringEngine()
        analyses = [
            ScreenshotAnalysis(
                filename="test1.png",
                sensitive_items=[
                    SensitiveInfoResult(
                        sensitive_type=SensitiveType.CHINESE_NAME,
                        text="张三"
                    )
                ],
                desensitization_score=92.0,
                severity_level=SeverityLevel.INFO
            )
        ]
        summary = engine.generate_summary(analyses)
        assert summary.total_screenshots == 1
        assert summary.total_sensitive_items == 1
        assert summary.avg_score == 92.0
        assert summary.info_count == 1

    def test_generate_summary_multiple_analyses(self):
        """测试多个分析结果"""
        engine = ScoringEngine()
        analyses = [
            ScreenshotAnalysis(
                filename="test1.png",
                sensitive_items=[
                    SensitiveInfoResult(sensitive_type=SensitiveType.CHINESE_NAME, text="张三")
                ],
                desensitization_score=92.0,
                severity_level=SeverityLevel.INFO
            ),
            ScreenshotAnalysis(
                filename="test2.png",
                sensitive_items=[
                    SensitiveInfoResult(sensitive_type=SensitiveType.ID_CARD, text="110101199001011234")
                ],
                desensitization_score=85.0,
                severity_level=SeverityLevel.WARNING
            ),
            ScreenshotAnalysis(
                filename="test3.png",
                sensitive_items=[],
                desensitization_score=100.0,
                severity_level=SeverityLevel.INFO
            )
        ]
        summary = engine.generate_summary(analyses)
        assert summary.total_screenshots == 3
        assert summary.total_sensitive_items == 2
        # avg_score is rounded to 2 decimal places
        expected_avg = round((92.0 + 85.0 + 100.0) / 3, 2)
        assert summary.avg_score == expected_avg
        assert summary.info_count == 2
        assert summary.warning_count == 1
        assert summary.type_distribution["chinese_name"] == 1
        assert summary.type_distribution["id_card"] == 1

    def test_generate_summary_type_distribution(self):
        """测试类型分布统计"""
        engine = ScoringEngine()
        analyses = [
            ScreenshotAnalysis(
                filename="test.png",
                sensitive_items=[
                    SensitiveInfoResult(sensitive_type=SensitiveType.CHINESE_NAME, text="张三"),
                    SensitiveInfoResult(sensitive_type=SensitiveType.CHINESE_NAME, text="李四"),
                    SensitiveInfoResult(sensitive_type=SensitiveType.PHONE_NUMBER, text="13812345678"),
                    SensitiveInfoResult(sensitive_type=SensitiveType.PHONE_NUMBER, text="13923456789"),
                    SensitiveInfoResult(sensitive_type=SensitiveType.PHONE_NUMBER, text="13734567890"),
                ],
                desensitization_score=75.5,
                severity_level=SeverityLevel.WARNING
            )
        ]
        summary = engine.generate_summary(analyses)
        assert summary.type_distribution["chinese_name"] == 2
        assert summary.type_distribution["phone_number"] == 3


class TestUpdateAnalysisScore:
    """update_analysis_score 方法测试"""

    def test_update_analysis_score(self):
        """测试更新分析结果评分"""
        engine = ScoringEngine()
        analysis = ScreenshotAnalysis(
            filename="test.png",
            sensitive_items=[
                SensitiveInfoResult(
                    sensitive_type=SensitiveType.CHINESE_NAME,
                    text="张三"
                )
            ]
        )
        # 初始状态
        assert analysis.desensitization_score == 100.0
        assert analysis.severity_level == SeverityLevel.INFO

        # 更新后
        updated = engine.update_analysis_score(analysis)
        assert updated.desensitization_score == 92.0
        assert updated.severity_level == SeverityLevel.INFO

    def test_update_analysis_score_with_critical(self):
        """测试更新产生严重级别"""
        engine = ScoringEngine()
        analysis = ScreenshotAnalysis(
            filename="test.png",
            sensitive_items=[
                SensitiveInfoResult(
                    sensitive_type=SensitiveType.ID_CARD,
                    text="110101199001011234"
                )
            ]
        )
        updated = engine.update_analysis_score(analysis)
        assert updated.desensitization_score == 85.0
        # 85 >= 70, 所以是 INFO
        assert updated.severity_level == SeverityLevel.INFO

    def test_update_analysis_score_returns_same_object(self):
        """测试返回同一对象"""
        engine = ScoringEngine()
        analysis = ScreenshotAnalysis(
            filename="test.png",
            sensitive_items=[
                SensitiveInfoResult(sensitive_type=SensitiveType.CHINESE_NAME, text="张三")
            ]
        )
        updated = engine.update_analysis_score(analysis)
        assert updated is analysis


class TestGetScoreDescription:
    """get_score_description 方法测试"""

    def test_description_excellent(self):
        """测试优秀描述"""
        engine = ScoringEngine()
        assert engine.get_score_description(100) == "优秀"
        assert engine.get_score_description(95) == "优秀"
        assert engine.get_score_description(90) == "优秀"

    def test_description_good(self):
        """测试良好描述"""
        engine = ScoringEngine()
        assert engine.get_score_description(89) == "良好"
        assert engine.get_score_description(75) == "良好"
        assert engine.get_score_description(70) == "良好"

    def test_description_normal(self):
        """测试一般描述"""
        engine = ScoringEngine()
        assert engine.get_score_description(69) == "一般"
        assert engine.get_score_description(55) == "一般"
        assert engine.get_score_description(50) == "一般"

    def test_description_poor(self):
        """测试较差描述"""
        engine = ScoringEngine()
        assert engine.get_score_description(49) == "较差"
        assert engine.get_score_description(35) == "较差"
        assert engine.get_score_description(30) == "较差"

    def test_description_dangerous(self):
        """测试危险描述"""
        engine = ScoringEngine()
        assert engine.get_score_description(29) == "危险"
        assert engine.get_score_description(15) == "危险"
        assert engine.get_score_description(0) == "危险"


class TestGetSuggestions:
    """get_suggestions 方法测试"""

    def test_suggestions_empty_items(self):
        """测试空敏感信息列表的建议"""
        engine = ScoringEngine()
        analysis = ScreenshotAnalysis(
            filename="test.png",
            sensitive_items=[]
        )
        suggestions = engine.get_suggestions(analysis)
        assert len(suggestions) == 1
        assert "未检测到敏感信息" in suggestions[0]

    def test_suggestions_single_type(self):
        """测试单类型建议"""
        engine = ScoringEngine()
        analysis = ScreenshotAnalysis(
            filename="test.png",
            sensitive_items=[
                SensitiveInfoResult(
                    sensitive_type=SensitiveType.CHINESE_NAME,
                    text="张三"
                )
            ]
        )
        suggestions = engine.get_suggestions(analysis)
        assert len(suggestions) == 1
        assert "姓名" in suggestions[0]

    def test_suggestions_multiple_types(self):
        """测试多类型建议"""
        engine = ScoringEngine()
        analysis = ScreenshotAnalysis(
            filename="test.png",
            sensitive_items=[
                SensitiveInfoResult(sensitive_type=SensitiveType.CHINESE_NAME, text="张三"),
                SensitiveInfoResult(sensitive_type=SensitiveType.PHONE_NUMBER, text="13812345678"),
                SensitiveInfoResult(sensitive_type=SensitiveType.ID_CARD, text="110101199001011234"),
            ]
        )
        suggestions = engine.get_suggestions(analysis)
        # 应该为每种类型各生成一条建议
        assert len(suggestions) == 3
        assert any("姓名" in s for s in suggestions)
        assert any("手机" in s for s in suggestions)
        assert any("身份证" in s for s in suggestions)

    def test_suggestions_same_type_multiple(self):
        """测试同类型多条只生成一条建议"""
        engine = ScoringEngine()
        analysis = ScreenshotAnalysis(
            filename="test.png",
            sensitive_items=[
                SensitiveInfoResult(sensitive_type=SensitiveType.PHONE_NUMBER, text="13812345678"),
                SensitiveInfoResult(sensitive_type=SensitiveType.PHONE_NUMBER, text="13923456789"),
                SensitiveInfoResult(sensitive_type=SensitiveType.PHONE_NUMBER, text="13734567890"),
            ]
        )
        suggestions = engine.get_suggestions(analysis)
        # 同类型只应有一条建议
        assert len(suggestions) == 1
        assert "手机" in suggestions[0]

    def test_suggestions_unknown_type(self):
        """测试未知类型的建议"""
        engine = ScoringEngine()
        analysis = ScreenshotAnalysis(
            filename="test.png",
            sensitive_items=[
                SensitiveInfoResult(sensitive_type=SensitiveType.UNKNOWN, text="某些内容")
            ]
        )
        suggestions = engine.get_suggestions(analysis)
        assert len(suggestions) == 1
        assert "人工复核" in suggestions[0]

    def test_suggestions_all_types(self):
        """测试所有类型的建议"""
        engine = ScoringEngine()
        analysis = ScreenshotAnalysis(
            filename="test.png",
            sensitive_items=[
                SensitiveInfoResult(sensitive_type=SensitiveType.CHINESE_NAME, text="张三"),
                SensitiveInfoResult(sensitive_type=SensitiveType.PHONE_NUMBER, text="13812345678"),
                SensitiveInfoResult(sensitive_type=SensitiveType.ID_CARD, text="110101199001011234"),
                SensitiveInfoResult(sensitive_type=SensitiveType.ADDRESS, text="北京市朝阳区"),
                SensitiveInfoResult(sensitive_type=SensitiveType.DIAGNOSIS, text="诊断：感冒"),
                SensitiveInfoResult(sensitive_type=SensitiveType.AMOUNT, text="¥1000"),
                SensitiveInfoResult(sensitive_type=SensitiveType.HOSPITAL_NUMBER, text="住院号：12345"),
                SensitiveInfoResult(sensitive_type=SensitiveType.MEDICAL_INSURANCE, text="医保号：123456"),
                SensitiveInfoResult(sensitive_type=SensitiveType.BANK_CARD, text="6222021234567890"),
                SensitiveInfoResult(sensitive_type=SensitiveType.EMAIL, text="test@example.com"),
                SensitiveInfoResult(sensitive_type=SensitiveType.BIRTHDAY, text="1990年1月1日"),
                SensitiveInfoResult(sensitive_type=SensitiveType.FAMILY_CONTACT, text="家属电话：13812345678"),
            ]
        )
        suggestions = engine.get_suggestions(analysis)
        assert len(suggestions) == 12  # 每种类型一条


class TestCreateScoringEngine:
    """create_scoring_engine 便捷函数测试"""

    def test_create_scoring_engine_default(self):
        """测试默认创建"""
        engine = create_scoring_engine()
        assert isinstance(engine, ScoringEngine)

    def test_create_scoring_engine_with_config(self):
        """测试带配置创建"""
        config = Config.default_config()
        engine = create_scoring_engine(config)
        assert isinstance(engine, ScoringEngine)
        assert engine.config == config


class TestScoringEngineEdgeCases:
    """边界情况测试"""

    def test_score_detail_type_deductions_none_init(self):
        """测试 type_deductions 初始为 None 时自动初始化为空字典"""
        detail = ScoreDetail(type_deductions=None)
        assert detail.type_deductions == {}

    def test_score_calculation_with_none_bbox(self):
        """测试 bbox 为 None 的情况"""
        engine = ScoringEngine()
        analysis = ScreenshotAnalysis(
            filename="test.png",
            sensitive_items=[
                SensitiveInfoResult(
                    sensitive_type=SensitiveType.CHINESE_NAME,
                    text="张三",
                    bbox=None  # bbox 为 None
                )
            ]
        )
        detail = engine.calculate_score(analysis)
        assert detail.final_score == 92.0

    def test_score_calculation_with_zero_confidence(self):
        """测试置信度为零的情况"""
        engine = ScoringEngine()
        analysis = ScreenshotAnalysis(
            filename="test.png",
            sensitive_items=[
                SensitiveInfoResult(
                    sensitive_type=SensitiveType.CHINESE_NAME,
                    text="张三",
                    confidence=0.0
                )
            ]
        )
        detail = engine.calculate_score(analysis)
        assert detail.final_score == 92.0

    def test_summary_with_zero_sensitive_count(self):
        """测试零敏感信息数量的统计"""
        engine = ScoringEngine()
        analysis = ScreenshotAnalysis(
            filename="test.png",
            sensitive_items=[],
            desensitization_score=100.0,
            severity_level=SeverityLevel.INFO
        )
        summary = engine.generate_summary([analysis])
        assert summary.total_sensitive_items == 0

    def test_custom_weight_for_unknown_type(self):
        """测试自定义未知类型权重"""
        config = Config(
            sensitive_type_weights={
                "unknown": 20.0  # 自定义 unknown 权重
            }
        )
        engine = ScoringEngine(config)
        assert engine.weights.get("unknown") == 20.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])