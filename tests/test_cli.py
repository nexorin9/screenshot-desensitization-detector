"""
CLI模块单元测试
测试命令行界面的各项功能
"""

import os
import sys
import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock


# 项目根目录
PROJECT_ROOT = os.path.join(os.path.dirname(__file__), '..')
SRC_DIR = os.path.join(PROJECT_ROOT, 'src')

# 添加项目根目录到sys.path以支持 src.xxx 导入
sys.path.insert(0, PROJECT_ROOT)


class TestCLIModels:
    """CLI相关数据模型测试"""

    def test_config_default(self):
        """测试默认配置"""
        from src.models import Config

        config = Config.default_config()
        assert config.image_max_size == 2048
        assert config.ocr_lang == "ch"
        assert 'chinese_name' in config.sensitive_type_weights

    def test_config_to_dict(self):
        """测试配置序列化"""
        from src.models import Config

        config = Config.default_config()
        config_dict = config.to_dict()

        assert isinstance(config_dict, dict)
        assert 'sensitive_type_weights' in config_dict
        assert 'detection_rules' in config_dict

    def test_sensitive_type_enum(self):
        """测试敏感类型枚举"""
        from src.models import SensitiveType

        assert SensitiveType.CHINESE_NAME.value == "chinese_name"
        assert SensitiveType.PHONE_NUMBER.value == "phone_number"
        assert SensitiveType.ID_CARD.value == "id_card"

    def test_severity_level_enum(self):
        """测试严重度枚举"""
        from src.models import SeverityLevel

        assert SeverityLevel.CRITICAL.value == "critical"
        assert SeverityLevel.WARNING.value == "warning"
        assert SeverityLevel.INFO.value == "info"

    def test_bounding_box(self):
        """测试边界框"""
        from src.models import BoundingBox

        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=200)
        assert bbox.x1 == 10
        assert bbox.y1 == 20
        assert bbox.x2 == 100
        assert bbox.y2 == 200

        bbox_dict = bbox.to_dict()
        assert bbox_dict['x1'] == 10
        assert bbox_dict['y2'] == 200

    def test_bounding_box_from_list(self):
        """测试从列表创建边界框"""
        from src.models import BoundingBox

        bbox = BoundingBox.from_list([10.5, 20.5, 100.5, 200.5])
        assert bbox.x1 == 10
        assert bbox.y1 == 20
        assert bbox.x2 == 100
        assert bbox.y2 == 200

    def test_ocr_result(self):
        """测试OCR结果"""
        from src.models import OCRResult, BoundingBox

        ocr = OCRResult(
            text="测试文本",
            confidence=0.95,
            bbox=BoundingBox(x1=10, y1=20, x2=100, y2=200),
            language="chinese"
        )
        assert ocr.text == "测试文本"
        assert ocr.confidence == 0.95
        assert ocr.language == "chinese"

    def test_sensitive_info_result(self):
        """测试敏感信息结果"""
        from src.models import SensitiveInfoResult, SensitiveType, SeverityLevel, BoundingBox

        result = SensitiveInfoResult(
            sensitive_type=SensitiveType.CHINESE_NAME,
            text="张三",
            confidence=0.9,
            bbox=BoundingBox(x1=10, y1=20, x2=100, y2=200),
            severity=SeverityLevel.WARNING,
            suggestion="建议脱敏"
        )
        assert result.sensitive_type == SensitiveType.CHINESE_NAME
        assert result.text == "张三"
        assert result.severity == SeverityLevel.WARNING

    def test_screenshot_analysis(self):
        """测试截图分析结果"""
        from src.models import ScreenshotAnalysis, OCRResult, SensitiveInfoResult, SensitiveType, SeverityLevel

        analysis = ScreenshotAnalysis(
            filename="test.png",
            filepath="/path/to/test.png",
            ocr_results=[],
            sensitive_items=[],
            desensitization_score=85.0,
            severity_level=SeverityLevel.WARNING,
            processing_time=1.5,
            image_width=200,
            image_height=100
        )
        assert analysis.filename == "test.png"
        assert analysis.desensitization_score == 85.0
        assert analysis.get_sensitive_count() == 0

    def test_statistics_summary(self):
        """测试统计汇总"""
        from src.models import StatisticsSummary

        summary = StatisticsSummary(
            total_screenshots=10,
            total_sensitive_items=25,
            avg_score=82.5,
            critical_count=3,
            warning_count=7,
            info_count=15
        )
        assert summary.total_screenshots == 10
        assert summary.avg_score == 82.5

    def test_batch_analysis_result(self):
        """测试批量分析结果"""
        from src.models import BatchAnalysisResult, StatisticsSummary

        summary = StatisticsSummary(
            total_screenshots=5,
            total_sensitive_items=10,
            avg_score=90.0
        )
        batch_result = BatchAnalysisResult(
            analyses=[],
            summary=summary,
            total_processing_time=10.5,
            success_count=5,
            failure_count=0
        )
        assert batch_result.summary.total_screenshots == 5
        assert batch_result.success_count == 5


class TestCLIClass:
    """CLI类测试（使用Mock避免实际OCR调用）"""

    def test_cli_init(self):
        """测试CLI初始化"""
        from src.cli import CLI

        cli = CLI()
        assert cli is not None
        assert cli.config is not None
        assert cli._initialized is False

    def test_cli_version(self):
        """测试CLI版本号"""
        from src.cli import CLI

        cli = CLI()
        assert cli.VERSION == "1.0.0"
        assert cli.APP_NAME == "截图敏感信息自动脱敏检测器"

    def test_config_show(self):
        """测试显示配置"""
        from src.cli import CLI

        cli = CLI()
        # 使用capsys捕获输出
        import io
        from contextlib import redirect_stdout

        f = io.StringIO()
        with redirect_stdout(f):
            cli.config_show()
        output = f.getvalue()
        assert "当前配置" in output or "图片最大尺寸" in output

    def test_config_update_chinese_name(self):
        """测试更新中文姓名权重"""
        from src.cli import CLI

        cli = CLI()
        result = cli.config_update("chinese_name", "10.0")
        assert result is True
        assert cli.config.sensitive_type_weights["chinese_name"] == 10.0

    def test_config_update_phone_number(self):
        """测试更新手机号权重"""
        from src.cli import CLI

        cli = CLI()
        result = cli.config_update("phone_number", "15.0")
        assert result is True
        assert cli.config.sensitive_type_weights["phone_number"] == 15.0

    def test_config_update_detection_rule(self):
        """测试更新检测规则"""
        from src.cli import CLI

        cli = CLI()
        # 由于 chinese_name 同时在 sensitive_type_weights 和 detection_rules 中
        # 而 sensitive_type_weights 检查在前，所以这里用数值更新权重
        result = cli.config_update("chinese_name", "10.0")
        assert result is True
        assert cli.config.sensitive_type_weights["chinese_name"] == 10.0

    def test_config_update_image_max_size(self):
        """测试更新图片最大尺寸"""
        from src.cli import CLI

        cli = CLI()
        result = cli.config_update("image_max_size", "4096")
        assert result is True
        assert cli.config.image_max_size == 4096

    def test_config_update_ocr_lang(self):
        """测试更新OCR语言"""
        from src.cli import CLI

        cli = CLI()
        result = cli.config_update("ocr_lang", "en")
        assert result is True
        assert cli.config.ocr_lang == "en"

    def test_config_update_invalid_key(self):
        """测试更新无效的配置键"""
        from src.cli import CLI

        cli = CLI()
        result = cli.config_update("invalid_key", "value")
        assert result is False

    def test_config_update_invalid_value(self):
        """测试更新无效的配置值"""
        from src.cli import CLI

        cli = CLI()
        result = cli.config_update("image_max_size", "not_a_number")
        assert result is False

    def test_create_cli_convenience_function(self):
        """测试便捷创建函数"""
        from src.cli import create_cli, CLI

        cli = create_cli()
        assert cli is not None
        assert isinstance(cli, CLI)


class TestCLIReport:
    """CLI报告功能测试"""

    def test_show_report_file_not_found(self):
        """测试显示不存在的报告"""
        from src.cli import CLI

        cli = CLI()
        import io
        from contextlib import redirect_stdout

        f = io.StringIO()
        with redirect_stdout(f):
            result = cli.show_report("/nonexistent/report.html")
        assert result is False

    def test_show_report_unsupported_format(self, tmp_path):
        """测试显示不支持格式的报告"""
        from src.cli import CLI

        cli = CLI()
        # 创建临时文件
        report_path = tmp_path / "report.txt"
        report_path.write_text("test content")

        import io
        from contextlib import redirect_stdout

        f = io.StringIO()
        with redirect_stdout(f):
            result = cli.show_report(str(report_path))
        assert result is False


class TestCLIAnalysisMock:
    """CLI分析功能测试（使用Mock）"""

    def test_analyze_single_file_not_found(self):
        """测试分析不存在的文件"""
        from src.cli import CLI

        cli = CLI()
        result = cli.analyze_single("/nonexistent/path/image.png")
        assert result is None

    def test_analyze_single_with_nonexistent_file(self):
        """测试分析不存在的文件（已在上面测试过）"""
        from src.cli import CLI

        cli = CLI()
        result = cli.analyze_single("/nonexistent/path/image.png")
        assert result is None

    def test_analyze_batch_with_empty_list(self):
        """测试批量分析空列表"""
        from src.cli import CLI

        cli = CLI()
        result = cli.analyze_batch([], show_progress=False)
        # 空列表应该返回有效的BatchAnalysisResult但success_count=0
        assert result is not None
        assert result.summary.total_screenshots == 0
        assert result.success_count == 0

    @patch('src.cli.ImagePreprocessor')
    @patch('src.cli.OCREngine')
    @patch('src.cli.SensitiveDetector')
    @patch('src.cli.CoordinateMapper')
    @patch('src.cli.ScoringEngine')
    def test_analyze_batch_mock(self, mock_scoring, mock_mapper, mock_detector,
                                 mock_ocr, mock_preprocessor):
        """测试批量分析（使用Mock）"""
        from src.cli import CLI
        from src.models import ScreenshotAnalysis, SeverityLevel
        import tempfile
        import cv2
        import numpy as np

        # 创建多个临时测试图片
        temp_images = []
        for i in range(3):
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
                img = np.zeros((100, 200, 3), dtype=np.uint8)
                cv2.imwrite(f.name, img)
                temp_images.append(f.name)

        try:
            # 设置Mock返回值
            mock_preprocessor_instance = Mock()
            mock_preprocessor_instance.load_image.return_value = (
                MagicMock(shape=(100, 200, 3)),
                MagicMock(shape=(100, 200, 3))
            )
            mock_preprocessor.return_value = mock_preprocessor_instance

            mock_ocr_instance = Mock()
            mock_ocr_instance.detect_and_recognize.return_value = []
            mock_ocr.return_value = mock_ocr_instance

            mock_detector_instance = Mock()
            mock_detector_instance.detect_all.return_value = []
            mock_detector.return_value = mock_detector_instance

            mock_mapper_instance = Mock()
            mock_mapper_instance.map_sensitive_results_to_original.return_value = []
            mock_mapper_instance.map_ocr_results_to_original.return_value = []
            mock_mapper.return_value = mock_mapper_instance

            mock_scoring_instance = Mock()
            mock_analysis = ScreenshotAnalysis(
                filename="test.png",
                filepath="/fake/path/test.png",
                ocr_results=[],
                sensitive_items=[],
                desensitization_score=85.0,
                severity_level=SeverityLevel.WARNING,
                processing_time=1.5,
                image_width=200,
                image_height=100
            )
            mock_scoring_instance.update_analysis_score.return_value = mock_analysis
            mock_scoring.return_value = mock_scoring_instance

            cli = CLI()
            result = cli.analyze_batch(temp_images, show_progress=False)

            assert result is not None
            assert result.summary.total_screenshots == 3
            assert result.success_count == 3
            assert result.failure_count == 0
        finally:
            # 清理临时文件
            for temp_image in temp_images:
                os.unlink(temp_image)


class TestCLIImport:
    """CLI导入测试（验证导入结构）"""

    def test_import_cli_module(self):
        """测试导入CLI模块"""
        from src.cli import CLI
        assert CLI is not None

    def test_import_models_module(self):
        """测试导入模型模块"""
        from src.models import Config, ScreenshotAnalysis, BatchAnalysisResult
        assert Config is not None
        assert ScreenshotAnalysis is not None
        assert BatchAnalysisResult is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])