"""
导出功能单元测试 - JSON和CSV导出
"""

import os
import sys
import json
import csv
import tempfile
from datetime import datetime
from pathlib import Path

import pytest

# 添加src目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from models import (
    ScreenshotAnalysis,
    SensitiveInfoResult,
    BoundingBox,
    SeverityLevel,
    SensitiveType,
    StatisticsSummary,
    BatchAnalysisResult,
)
from report_generator import ReportGenerator


class TestExportToJson:
    """测试JSON导出功能"""

    def test_export_json_basic(self):
        """测试基本JSON导出"""
        generator = ReportGenerator()

        # 创建测试数据
        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=50)
        sensitive_item = SensitiveInfoResult(
            sensitive_type=SensitiveType.PHONE_NUMBER,
            text="13812345678",
            bbox=bbox,
            confidence=0.95,
            rule_description="手机号检测",
            severity=SeverityLevel.CRITICAL,
            suggestion="建议脱敏"
        )

        analysis = ScreenshotAnalysis(
            filename="test.png",
            filepath="/path/to/test.png",
            sensitive_items=[sensitive_item],
            desensitization_score=75.0,
            severity_level=SeverityLevel.WARNING,
            image_width=800,
            image_height=600,
            analyzed_at=datetime.now()
        )

        summary = StatisticsSummary(
            total_screenshots=1,
            total_sensitive_items=1,
            avg_score=75.0,
            critical_count=1,
            warning_count=0,
            info_count=0,
            type_distribution={"phone_number": 1}
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "export.json")
            result = generator.export_to_json([analysis], summary, output_path)

            assert result is True
            assert os.path.exists(output_path)

            with open(output_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            assert "generated_at" in data
            assert "version" in data
            assert data["version"] == "1.0"
            assert data["summary"]["total_screenshots"] == 1
            assert len(data["analyses"]) == 1
            assert data["analyses"][0]["filename"] == "test.png"

    def test_export_json_empty_analyses(self):
        """测试空分析结果导出"""
        generator = ReportGenerator()

        summary = StatisticsSummary(
            total_screenshots=0,
            total_sensitive_items=0,
            avg_score=100.0,
            critical_count=0,
            warning_count=0,
            info_count=0
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "empty.json")
            result = generator.export_to_json([], summary, output_path)

            assert result is True
            assert os.path.exists(output_path)

            with open(output_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            assert data["summary"]["total_screenshots"] == 0
            assert data["analyses"] == []
            assert data["problem_list"] == []

    def test_export_json_multiple_types(self):
        """测试多类型敏感信息导出"""
        generator = ReportGenerator()

        analyses = []
        for i in range(3):
            bbox = BoundingBox(x1=10 * i, y1=20 * i, x2=100 + i * 10, y2=50 + i * 10)
            item = SensitiveInfoResult(
                sensitive_type=SensitiveType.CHINESE_NAME,
                text="张三",
                bbox=bbox,
                confidence=0.9,
                severity=SeverityLevel.WARNING
            )
            analysis = ScreenshotAnalysis(
                filename=f"test{i}.png",
                filepath=f"/path/to/test{i}.png",
                sensitive_items=[item],
                desensitization_score=80.0 - i * 10,
                image_width=800,
                image_height=600
            )
            analyses.append(analysis)

        summary = StatisticsSummary(
            total_screenshots=3,
            total_sensitive_items=3,
            avg_score=70.0,
            critical_count=0,
            warning_count=3,
            info_count=0
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "multi.json")
            result = generator.export_to_json(analyses, summary, output_path)

            assert result is True

            with open(output_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            assert len(data["analyses"]) == 3
            assert len(data["problem_list"]) == 3


class TestExportToCsv:
    """测试CSV导出功能"""

    def test_export_csv_basic(self):
        """测试基本CSV导出"""
        generator = ReportGenerator()

        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=50)
        sensitive_item = SensitiveInfoResult(
            sensitive_type=SensitiveType.ID_CARD,
            text="110101199001011234",
            bbox=bbox,
            confidence=0.98,
            rule_description="身份证号检测",
            severity=SeverityLevel.CRITICAL,
            suggestion="建议脱敏"
        )

        analysis = ScreenshotAnalysis(
            filename="test_id.png",
            filepath="/path/to/test_id.png",
            sensitive_items=[sensitive_item],
            desensitization_score=60.0,
            severity_level=SeverityLevel.CRITICAL,
            image_width=800,
            image_height=600
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "export.csv")
            result = generator.export_to_csv([analysis], output_path)

            assert result is True
            assert os.path.exists(output_path)

            with open(output_path, 'r', encoding='utf-8-sig') as f:
                reader = csv.DictReader(f)
                rows = list(reader)

            assert len(rows) == 1
            assert rows[0]["filename"] == "test_id.png"
            assert rows[0]["sensitive_type"] == "id_card"
            assert rows[0]["text"] == "110101199001011234"
            assert rows[0]["masked_text"] == "110101********1234"
            assert rows[0]["severity"] == "critical"

    def test_export_csv_multiple_items(self):
        """测试多敏感项CSV导出"""
        generator = ReportGenerator()

        bbox1 = BoundingBox(x1=10, y1=20, x2=100, y2=50)
        bbox2 = BoundingBox(x1=200, y1=300, x2=400, y2=350)
        item1 = SensitiveInfoResult(
            sensitive_type=SensitiveType.PHONE_NUMBER,
            text="13812345678",
            bbox=bbox1,
            confidence=0.95,
            severity=SeverityLevel.CRITICAL
        )
        item2 = SensitiveInfoResult(
            sensitive_type=SensitiveType.CHINESE_NAME,
            text="李四",
            bbox=bbox2,
            confidence=0.88,
            severity=SeverityLevel.WARNING
        )

        analysis = ScreenshotAnalysis(
            filename="multi.png",
            filepath="/path/to/multi.png",
            sensitive_items=[item1, item2],
            desensitization_score=70.0,
            image_width=800,
            image_height=600
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "multi.csv")
            result = generator.export_to_csv([analysis], output_path)

            assert result is True

            with open(output_path, 'r', encoding='utf-8-sig') as f:
                reader = csv.DictReader(f)
                rows = list(reader)

            assert len(rows) == 2
            assert rows[0]["sensitive_type"] == "phone_number"
            assert rows[0]["masked_text"] == "138****5678"
            assert rows[1]["sensitive_type"] == "chinese_name"
            assert rows[1]["masked_text"] == "李*"

    def test_export_csv_empty(self):
        """测试空数据CSV导出"""
        generator = ReportGenerator()

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "empty.csv")
            result = generator.export_to_csv([], output_path)

            assert result is True
            assert os.path.exists(output_path)

            with open(output_path, 'r', encoding='utf-8-sig') as f:
                reader = csv.DictReader(f)
                rows = list(reader)

            # 空数据会创建一行空数据（保留表头）
            assert len(rows) == 1
            assert rows[0]["filename"] == ""

    def test_export_csv_all_sensitive_types(self):
        """测试所有敏感类型的CSV导出"""
        generator = ReportGenerator()

        analyses = []
        for stype in SensitiveType:
            if stype == SensitiveType.UNKNOWN:
                continue
            item = SensitiveInfoResult(
                sensitive_type=stype,
                text="test_text",
                bbox=BoundingBox(x1=0, y1=0, x2=100, y2=50),
                confidence=0.9,
                severity=SeverityLevel.INFO
            )
            analysis = ScreenshotAnalysis(
                filename=f"{stype.value}.png",
                filepath=f"/path/to/{stype.value}.png",
                sensitive_items=[item],
                desensitization_score=85.0,
                image_width=800,
                image_height=600
            )
            analyses.append(analysis)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "all_types.csv")
            result = generator.export_to_csv(analyses, output_path)

            assert result is True


class TestMaskText:
    """测试文本脱敏功能"""

    def test_mask_chinese_name(self):
        """测试中文姓名脱敏"""
        generator = ReportGenerator()

        assert generator._mask_text("张三", SensitiveType.CHINESE_NAME) == "张*"
        assert generator._mask_text("李四", SensitiveType.CHINESE_NAME) == "李*"
        assert generator._mask_text("王五", SensitiveType.CHINESE_NAME) == "王*"
        assert generator._mask_text("欧阳锋", SensitiveType.CHINESE_NAME) == "欧**"

    def test_mask_phone_number(self):
        """测试手机号脱敏"""
        generator = ReportGenerator()

        assert generator._mask_text("13812345678", SensitiveType.PHONE_NUMBER) == "138****5678"
        assert generator._mask_text("13900001111", SensitiveType.PHONE_NUMBER) == "139****1111"

    def test_mask_id_card(self):
        """测试身份证号脱敏"""
        generator = ReportGenerator()

        assert generator._mask_text("110101199001011234", SensitiveType.ID_CARD) == "110101********1234"

    def test_mask_amount(self):
        """测试金额脱敏"""
        generator = ReportGenerator()

        assert generator._mask_text("¥1234.56", SensitiveType.AMOUNT) == "¥***"
        assert generator._mask_text("1000元", SensitiveType.AMOUNT) == "¥***"

    def test_mask_empty(self):
        """测试空文本脱敏"""
        generator = ReportGenerator()

        assert generator._mask_text("", SensitiveType.CHINESE_NAME) == ""
        assert generator._mask_text(None, SensitiveType.PHONE_NUMBER) == ""


class TestBatchExport:
    """测试批量导出"""

    def test_batch_analysis_json_export(self):
        """测试批量分析的JSON导出"""
        generator = ReportGenerator()

        analyses = []
        for i in range(5):
            item = SensitiveInfoResult(
                sensitive_type=SensitiveType.PHONE_NUMBER,
                text=f"138{i:08d}",
                bbox=BoundingBox(x1=i*10, y1=i*20, x2=i*10+100, y2=i*20+50),
                confidence=0.95,
                severity=SeverityLevel.CRITICAL if i < 2 else SeverityLevel.WARNING
            )
            analysis = ScreenshotAnalysis(
                filename=f"batch_{i}.png",
                filepath=f"/path/to/batch_{i}.png",
                sensitive_items=[item],
                desensitization_score=100.0 - i * 5,
                image_width=800,
                image_height=600
            )
            analyses.append(analysis)

        summary = StatisticsSummary(
            total_screenshots=5,
            total_sensitive_items=5,
            avg_score=80.0,
            critical_count=2,
            warning_count=3,
            info_count=0,
            type_distribution={"phone_number": 5}
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "batch_report.json")
            result = generator.export_to_json(analyses, summary, output_path)

            assert result is True

            with open(output_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            assert data["summary"]["total_screenshots"] == 5
            assert data["summary"]["critical_count"] == 2
            assert len(data["analyses"]) == 5
            assert len(data["problem_list"]) == 5

    def test_batch_analysis_csv_export(self):
        """测试批量分析的CSV导出"""
        generator = ReportGenerator()

        analyses = []
        for i in range(3):
            item = SensitiveInfoResult(
                sensitive_type=SensitiveType.ADDRESS,
                text=f"北京市朝阳区某街道{i}号",
                bbox=BoundingBox(x1=10, y1=20, x2=200, y2=80),
                confidence=0.85,
                severity=SeverityLevel.WARNING
            )
            analysis = ScreenshotAnalysis(
                filename=f"addr_{i}.png",
                filepath=f"/path/to/addr_{i}.png",
                sensitive_items=[item],
                desensitization_score=75.0,
                image_width=800,
                image_height=600
            )
            analyses.append(analysis)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "batch_report.csv")
            result = generator.export_to_csv(analyses, output_path)

            assert result is True

            with open(output_path, 'r', encoding='utf-8-sig') as f:
                reader = csv.DictReader(f)
                rows = list(reader)

            assert len(rows) == 3
            assert all(row["sensitive_type"] == "address" for row in rows)


class TestExportEdgeCases:
    """测试边界情况"""

    def test_export_with_none_bbox(self):
        """测试无边界框的导出"""
        generator = ReportGenerator()

        item = SensitiveInfoResult(
            sensitive_type=SensitiveType.CHINESE_NAME,
            text="无位置",
            bbox=None,
            confidence=0.8,
            severity=SeverityLevel.INFO
        )

        analysis = ScreenshotAnalysis(
            filename="no_bbox.png",
            filepath="/path/to/no_bbox.png",
            sensitive_items=[item],
            desensitization_score=90.0,
            image_width=800,
            image_height=600
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            # JSON导出
            json_path = os.path.join(tmpdir, "no_bbox.json")
            result_json = generator.export_to_json([analysis], StatisticsSummary(), json_path)
            assert result_json is True

            # CSV导出
            csv_path = os.path.join(tmpdir, "no_bbox.csv")
            result_csv = generator.export_to_csv([analysis], csv_path)
            assert result_csv is True

    def test_export_special_characters(self):
        """测试特殊字符处理"""
        generator = ReportGenerator()

        item = SensitiveInfoResult(
            sensitive_type=SensitiveType.DIAGNOSIS,
            text="患者确诊「新冠病毒」<感染>,体温38.5°C",
            bbox=BoundingBox(x1=10, y1=20, x2=300, y2=50),
            confidence=0.9,
            severity=SeverityLevel.CRITICAL
        )

        analysis = ScreenshotAnalysis(
            filename="special.png",
            filepath="/path/to/special.png",
            sensitive_items=[item],
            desensitization_score=65.0,
            image_width=800,
            image_height=600
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "special.json")
            result = generator.export_to_json([analysis], StatisticsSummary(), json_path)
            assert result is True

            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # 诊断文本会被脱敏处理（长文本中间脱敏）
            assert len(data["problem_list"]) == 1
            assert data["problem_list"][0]["sensitive_type"] == "诊断信息"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])