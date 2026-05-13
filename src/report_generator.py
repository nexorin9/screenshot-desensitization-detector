"""
HTML报告生成器模块 - 生成可视化HTML报告
包含敏感信息标注图片、问题清单、统计图表、整改建议
"""

import os
import base64
import json
from datetime import datetime
from io import BytesIO
from typing import List, Dict, Optional, Any
from pathlib import Path
from dataclasses import asdict

import cv2
import numpy as np
from jinja2 import Environment, FileSystemLoader, select_autoescape

# 处理相对导入问题
if __name__ == "report_generator" or "." not in __name__:
    from models import (
        ScreenshotAnalysis,
        SensitiveInfoResult,
        ProblemItem,
        ReportData,
        StatisticsSummary,
        SeverityLevel,
        SensitiveType,
        BatchAnalysisResult,
    )
    from coordinate_mapper import CoordinateMapper
else:
    from .models import (
        ScreenshotAnalysis,
        SensitiveInfoResult,
        ProblemItem,
        ReportData,
        StatisticsSummary,
        SeverityLevel,
        SensitiveType,
        BatchAnalysisResult,
    )
    from .coordinate_mapper import CoordinateMapper


class ReportGenerator:
    """HTML报告生成器"""

    # 敏感类型中文映射
    SENSITIVE_TYPE_NAMES = {
        SensitiveType.CHINESE_NAME: "中文姓名",
        SensitiveType.PHONE_NUMBER: "手机号码",
        SensitiveType.ID_CARD: "身份证号",
        SensitiveType.ADDRESS: "地址信息",
        SensitiveType.DIAGNOSIS: "诊断信息",
        SensitiveType.AMOUNT: "费用金额",
        SensitiveType.HOSPITAL_NUMBER: "住院号/门诊号",
        SensitiveType.MEDICAL_INSURANCE: "医保卡号",
        SensitiveType.BANK_CARD: "银行卡号",
        SensitiveType.EMAIL: "电子邮箱",
        SensitiveType.BIRTHDAY: "出生日期",
        SensitiveType.FAMILY_CONTACT: "家属联系信息",
        SensitiveType.UNKNOWN: "未知类型",
    }

    # 严重度颜色映射
    SEVERITY_COLORS = {
        SeverityLevel.CRITICAL: (231, 76, 60),   # 红色
        SeverityLevel.WARNING: (243, 156, 18),   # 橙色
        SeverityLevel.INFO: (52, 152, 219),     # 蓝色
    }

    # 严重度中文映射
    SEVERITY_NAMES = {
        SeverityLevel.CRITICAL: "严重",
        SeverityLevel.WARNING: "警告",
        SeverityLevel.INFO: "提示",
    }

    def __init__(self, template_dir: Optional[str] = None):
        """
        初始化报告生成器

        Args:
            template_dir: 模板目录路径，如果为None则使用内置模板
        """
        if template_dir and os.path.exists(template_dir):
            self.env = Environment(
                loader=FileSystemLoader(template_dir),
                autoescape=select_autoescape(['html', 'xml'])
            )
        else:
            # 使用内置模板
            template_path = os.path.join(
                os.path.dirname(__file__), '..', 'templates'
            )
            if os.path.exists(template_path):
                self.env = Environment(
                    loader=FileSystemLoader(template_path),
                    autoescape=select_autoescape(['html', 'xml'])
                )
            else:
                self.env = None
        self.template = self._get_template()

    def _get_template(self):
        """获取Jinja2模板"""
        if self.env:
            try:
                return self.env.get_template('report_template.html')
            except Exception:
                pass
        # 返回None时使用内置HTML生成
        return None

    def render_annotated_image(
        self,
        analysis: ScreenshotAnalysis,
        original_image: Optional[np.ndarray] = None
    ) -> Optional[str]:
        """
        生成敏感信息标注图片

        Args:
            analysis: 截图分析结果
            original_image: 原始图片numpy数组，如果为None则使用文件路径读取

        Returns:
            Base64编码的图片数据或None
        """
        try:
            # 读取原始图片
            if original_image is None:
                if not os.path.exists(analysis.filepath):
                    return None
                original_image = cv2.imread(analysis.filepath)

            if original_image is None:
                return None

            # 复制图片用于标注
            annotated = original_image.copy()

            # 为每个敏感信息绘制标注框
            for item in analysis.sensitive_items:
                if item.bbox:
                    color = self.SEVERITY_COLORS.get(item.severity, (255, 0, 0))
                    # 绘制边界框
                    cv2.rectangle(
                        annotated,
                        (item.bbox.x1, item.bbox.y1),
                        (item.bbox.x2, item.bbox.y2),
                        color,
                        2
                    )
                    # 添加标签背景
                    label = self.SENSITIVE_TYPE_NAMES.get(
                        item.sensitive_type,
                        item.sensitive_type.value
                    )
                    (label_w, label_h), _ = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                    )
                    cv2.rectangle(
                        annotated,
                        (item.bbox.x1, item.bbox.y1 - label_h - 10),
                        (item.bbox.x1 + label_w + 10, item.bbox.y1),
                        color,
                        -1
                    )
                    # 添加标签文字
                    cv2.putText(
                        annotated,
                        label,
                        (item.bbox.x1 + 5, item.bbox.y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1
                    )

            # 转换为Base64
            _, buffer = cv2.imencode('.png', annotated)
            image_bytes = buffer.tobytes()
            image_base64 = base64.b64encode(image_bytes).decode('utf-8')
            return f"data:image/png;base64,{image_base64}"

        except Exception as e:
            return None

    def render_problem_list(
        self,
        analyses: List[ScreenshotAnalysis]
    ) -> List[ProblemItem]:
        """
        生成问题清单

        Args:
            analyses: 截图分析结果列表

        Returns:
            问题清单列表
        """
        problem_list = []

        for analysis in analyses:
            for item in analysis.sensitive_items:
                # 生成文本预览（脱敏）
                text_preview = self._mask_text(item.text, item.sensitive_type)

                # 生成位置描述
                if item.bbox:
                    location = f"({item.bbox.x1}, {item.bbox.y1}) - ({item.bbox.x2}, {item.bbox.y2})"
                else:
                    location = "未知"

                problem_item = ProblemItem(
                    filename=analysis.filename,
                    sensitive_type=self.SENSITIVE_TYPE_NAMES.get(
                        item.sensitive_type,
                        item.sensitive_type.value
                    ),
                    text_preview=text_preview,
                    severity=self.SEVERITY_NAMES.get(item.severity, item.severity.value),
                    location=location,
                    suggestion=item.suggestion or self._get_default_suggestion(item.sensitive_type)
                )
                problem_list.append(problem_item)

        return problem_list

    def export_to_json(
        self,
        analyses: List[ScreenshotAnalysis],
        summary: StatisticsSummary,
        output_path: str
    ) -> bool:
        """
        导出分析结果为JSON格式

        Args:
            analyses: 截图分析结果列表
            summary: 统计摘要
            output_path: 输出文件路径

        Returns:
            是否导出成功
        """
        try:
            export_data = {
                "generated_at": datetime.now().isoformat(),
                "version": "1.0",
                "summary": summary.to_dict(),
                "analyses": [a.to_dict() for a in analyses],
                "problem_list": self._generate_problem_list_for_export(analyses),
            }

            os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, ensure_ascii=False, indent=2)
            return True
        except Exception:
            return False

    def export_to_csv(
        self,
        analyses: List[ScreenshotAnalysis],
        output_path: str
    ) -> bool:
        """
        导出分析结果为CSV格式

        Args:
            analyses: 截图分析结果列表
            output_path: 输出文件路径

        Returns:
            是否导出成功
        """
        try:
            import csv

            rows = []
            for analysis in analyses:
                for item in analysis.sensitive_items:
                    bbox_str = ""
                    if item.bbox:
                        bbox_str = f"({item.bbox.x1},{item.bbox.y1})-({item.bbox.x2},{item.bbox.y2})"

                    rows.append({
                        "filename": analysis.filename,
                        "sensitive_type": item.sensitive_type.value,
                        "text": item.text,
                        "masked_text": self._mask_text(item.text, item.sensitive_type),
                        "severity": item.severity.value,
                        "confidence": round(item.confidence, 4),
                        "location": bbox_str,
                        "suggestion": item.suggestion or "",
                        "score": round(analysis.desensitization_score, 1),
                    })

            os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
            if not rows:
                # 空结果也创建文件，只写表头
                rows = [{
                    "filename": "", "sensitive_type": "", "text": "", "masked_text": "",
                    "severity": "", "confidence": "", "location": "", "suggestion": "", "score": ""
                }]

            with open(output_path, 'w', encoding='utf-8-sig', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=[
                    "filename", "sensitive_type", "text", "masked_text",
                    "severity", "confidence", "location", "suggestion", "score"
                ])
                writer.writeheader()
                writer.writerows(rows)
            return True
        except Exception:
            return False

    def _generate_problem_list_for_export(
        self,
        analyses: List[ScreenshotAnalysis]
    ) -> List[Dict[str, str]]:
        """生成问题清单（用于JSON导出）"""
        problem_list = []

        for analysis in analyses:
            for item in analysis.sensitive_items:
                bbox_str = ""
                if item.bbox:
                    bbox_str = f"({item.bbox.x1}, {item.bbox.y1}) - ({item.bbox.x2}, {item.bbox.y2})"

                problem_list.append({
                    "filename": analysis.filename,
                    "sensitive_type": self.SENSITIVE_TYPE_NAMES.get(item.sensitive_type, item.sensitive_type.value),
                    "text_preview": self._mask_text(item.text, item.sensitive_type),
                    "severity": self.SEVERITY_NAMES.get(item.severity, item.severity.value),
                    "location": bbox_str,
                    "suggestion": item.suggestion or "",
                })
        return problem_list

    def _mask_text(self, text: str, sensitive_type: SensitiveType) -> str:
        """
        对敏感文本进行脱敏处理

        Args:
            text: 原始文本
            sensitive_type: 敏感类型

        Returns:
            脱敏后的文本
        """
        if not text:
            return ""

        if sensitive_type == SensitiveType.CHINESE_NAME:
            if len(text) >= 2:
                return text[0] + "*" * (len(text) - 1)
            return text

        elif sensitive_type == SensitiveType.PHONE_NUMBER:
            if len(text) >= 11:
                return text[:3] + "****" + text[-4:]
            return text

        elif sensitive_type == SensitiveType.ID_CARD:
            if len(text) >= 18:
                return text[:6] + "********" + text[-4:]
            return text

        elif sensitive_type == SensitiveType.AMOUNT:
            return "¥***"

        else:
            if len(text) > 10:
                return text[:6] + "***" + text[-2:]
            elif len(text) > 4:
                return text[:2] + "***"
            return "***"

    def _get_default_suggestion(self, sensitive_type: SensitiveType) -> str:
        """获取默认整改建议"""
        suggestions = {
            SensitiveType.CHINESE_NAME: "建议对姓名进行脱敏处理，如使用「张*」形式",
            SensitiveType.PHONE_NUMBER: "建议对手机号进行脱敏处理，如使用「138****5678」形式",
            SensitiveType.ID_CARD: "建议对身份证号进行脱敏处理，如使用「110101**********1234」形式",
            SensitiveType.ADDRESS: "建议对详细地址进行脱敏处理，如使用「北京市朝阳区」形式",
            SensitiveType.DIAGNOSIS: "建议对诊断信息进行脱敏处理，如使用「疾病类别」形式",
            SensitiveType.AMOUNT: "建议对费用金额进行脱敏处理，如使用「¥***」形式",
            SensitiveType.HOSPITAL_NUMBER: "建议对住院号/门诊号进行脱敏处理",
            SensitiveType.MEDICAL_INSURANCE: "建议对医保卡号进行脱敏处理",
            SensitiveType.BANK_CARD: "建议对银行卡号进行脱敏处理",
            SensitiveType.EMAIL: "建议对邮箱地址进行脱敏处理",
            SensitiveType.BIRTHDAY: "建议对出生日期进行脱敏处理",
            SensitiveType.FAMILY_CONTACT: "建议对家属联系信息进行脱敏处理",
            SensitiveType.UNKNOWN: "建议人工复核此敏感信息",
        }
        return suggestions.get(sensitive_type, "建议进行脱敏处理")

    def render_statistics(
        self,
        summary: StatisticsSummary
    ) -> Dict[str, Any]:
        """
        生成统计数据用于图表渲染

        Args:
            summary: 统计摘要

        Returns:
            包含图表数据的字典
        """
        # 类型分布数据
        type_distribution = summary.type_distribution or {}
        type_distribution_data = [
            {
                "name": self.SENSITIVE_TYPE_NAMES.get(
                    SensitiveType(k), k
                ),
                "value": v
            }
            for k, v in type_distribution.items()
        ]

        # 严重度分布数据
        severity_distribution_data = [
            summary.critical_count,
            summary.warning_count,
            summary.info_count,
        ]

        return {
            "type_distribution_data": type_distribution_data,
            "severity_distribution_data": severity_distribution_data,
        }

    def render_heatmap_data(
        self,
        analyses: List[ScreenshotAnalysis],
        image_width: int = 800,
        image_height: int = 600
    ) -> Dict[str, Any]:
        """
        生成敏感区域热力图数据

        Args:
            analyses: 截图分析结果列表
            image_width: 热力图宽度（归一化坐标）
            image_height: 热力图高度（归一化坐标）

        Returns:
            热力图数据字典，包含热力点列表和元数据
        """
        heatmap_points = []
        grid_size = 50  # 将图片划分为50x50的网格

        # 初始化网格计数
        grid_count = [[0 for _ in range(grid_size)] for _ in range(grid_size)]

        for analysis in analyses:
            if not analysis.sensitive_items:
                continue

            for item in analysis.sensitive_items:
                if item.bbox:
                    # 计算中心点
                    center_x = (item.bbox.x1 + item.bbox.x2) // 2
                    center_y = (item.bbox.y1 + item.bbox.y2) // 2

                    # 映射到网格
                    grid_x = min(int(center_x * grid_size / max(image_width, 1)), grid_size - 1)
                    grid_y = min(int(center_y * grid_size / max(image_height, 1)), grid_size - 1)

                    # 根据严重度确定权重
                    if item.severity == SeverityLevel.CRITICAL:
                        weight = 3
                    elif item.severity == SeverityLevel.WARNING:
                        weight = 2
                    else:
                        weight = 1

                    grid_count[grid_y][grid_x] += weight

        # 转换为热力图数据点
        max_value = 1
        for y in range(grid_size):
            for x in range(grid_size):
                if grid_count[y][x] > max_value:
                    max_value = grid_count[y][x]

        for y in range(grid_size):
            for x in range(grid_size):
                if grid_count[y][x] > 0:
                    # 计算归一化的坐标和值
                    value = grid_count[y][x] / max_value if max_value > 0 else 0
                    heatmap_points.append([x, y, round(value * 100, 2)])

        # 计算热力区域统计
        hotspot_regions = []
        threshold = max_value * 0.5 if max_value > 0 else 0
        for y in range(grid_size):
            for x in range(grid_size):
                if grid_count[y][x] >= threshold:
                    hotspot_regions.append({
                        "grid_x": x,
                        "grid_y": y,
                        "count": grid_count[y][x]
                    })

        return {
            "heatmap_data": heatmap_points,
            "grid_size": grid_size,
            "max_value": max_value,
            "total_points": len(heatmap_points),
            "hotspot_regions": sorted(hotspot_regions, key=lambda r: r["count"], reverse=True)[:10],
            "image_width": image_width,
            "image_height": image_height,
        }

    def generate_html_report(
        self,
        analyses: List[ScreenshotAnalysis],
        summary: StatisticsSummary,
        annotated_images: Optional[List[Dict[str, Any]]] = None,
        suggestions: Optional[List[str]] = None,
        output_path: Optional[str] = None
    ) -> str:
        """
        生成HTML报告

        Args:
            analyses: 截图分析结果列表
            summary: 统计摘要
            annotated_images: 标注图片列表
            suggestions: 整改建议列表
            output_path: 输出文件路径

        Returns:
            HTML报告内容
        """
        # 生成问题清单
        problem_list = self.render_problem_list(analyses)

        # 生成统计数据
        stats_data = self.render_statistics(summary)

        # 计算整体评分
        avg_score = summary.avg_score
        if avg_score >= 90:
            score_description = "优秀"
            severity = "success"
            severity_text = "脱敏处理良好，建议继续保持"
        elif avg_score >= 70:
            score_description = "良好"
            severity = "success"
            severity_text = "存在少量敏感信息，建议进行整改"
        elif avg_score >= 50:
            score_description = "一般"
            severity = "warning"
            severity_text = "存在较多敏感信息，需要进行整改"
        elif avg_score >= 30:
            score_description = "较差"
            severity = "warning"
            severity_text = "存在大量敏感信息，亟需进行整改"
        else:
            score_description = "危险"
            severity = "critical"
            severity_text = "敏感信息泄露风险极高，必须立即整改"

        overview = {
            "score": round(avg_score, 1),
            "score_description": score_description,
            "severity": severity,
            "severity_text": severity_text,
        }

        # 准备建议列表
        suggestion_list = []
        if suggestions:
            for suggestion in suggestions:
                if "身份证" in suggestion or "医保卡" in suggestion or "银行卡" in suggestion:
                    suggestion_list.append({"text": suggestion, "severity": "critical"})
                elif "手机" in suggestion or "诊断" in suggestion or "住院号" in suggestion:
                    suggestion_list.append({"text": suggestion, "severity": "warning"})
                else:
                    suggestion_list.append({"text": suggestion, "severity": ""})

        # 生成热力图数据
        heatmap_data = self.render_heatmap_data(analyses)

        # 渲染模板
        if self.template:
            html_content = self.template.render(
                generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                report_version="1.0",
                overview=overview,
                problem_list=[asdict(p) for p in problem_list],
                statistics=asdict(summary),
                suggestions=suggestion_list,
                annotated_images=annotated_images or [],
                type_distribution_data=json.dumps(stats_data["type_distribution_data"]),
                severity_distribution_data=json.dumps(stats_data["severity_distribution_data"]),
                heatmap_data=heatmap_data,
            )
        else:
            # 使用内置HTML生成
            html_content = self._generate_inline_html(
                overview=overview,
                problem_list=problem_list,
                summary=summary,
                suggestions=suggestion_list,
                annotated_images=annotated_images or [],
                stats_data=stats_data,
                heatmap_data=heatmap_data,
            )

        # 保存文件
        if output_path:
            self.save_report(html_content, output_path)

        return html_content

    def _generate_inline_html(
        self,
        overview: Dict[str, Any],
        problem_list: List[ProblemItem],
        summary: StatisticsSummary,
        suggestions: List[Dict[str, str]],
        annotated_images: List[Dict[str, Any]],
        stats_data: Dict[str, Any],
        heatmap_data: Optional[Dict[str, Any]] = None,
    ) -> str:
        """生成内联HTML报告（当模板不可用时）"""
        # 构建问题列表HTML
        problem_items_html = ""
        for p in problem_list:
            problem_items_html += f'<li>{p.filename}: {p.sensitive_type} - {p.text_preview} <span class="severity-badge {p.severity}">{p.severity}</span></li>'

        # 统计数据
        type_data_json = json.dumps(stats_data["type_distribution_data"])
        severity_data_json = json.dumps(stats_data["severity_distribution_data"])

        # 热力图数据
        heatmap_data_json = json.dumps(heatmap_data or {})

        html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>截图敏感信息脱敏检测报告</title>
    <script src="https://cdn.jsdelivr.net/npm/echarts@5.4.3/dist/echarts.min.js"></script>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f5f7fa; margin: 0; padding: 20px; }}
        .container {{ max-width: 1200px; margin: 0 auto; }}
        .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 30px; border-radius: 10px; text-align: center; margin-bottom: 20px; }}
        .overview-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin-bottom: 20px; }}
        .overview-card {{ background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); text-align: center; }}
        .overview-card .value {{ font-size: 32px; font-weight: bold; }}
        .section {{ background: white; padding: 25px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); margin-bottom: 20px; }}
        .section-title {{ font-size: 18px; font-weight: bold; margin-bottom: 20px; padding-bottom: 10px; border-bottom: 2px solid #667eea; }}
        .severity-badge {{ display: inline-block; padding: 4px 10px; border-radius: 20px; font-size: 12px; }}
        .severity-badge.critical {{ background: #fdeaea; color: #e74c3c; }}
        .severity-badge.warning {{ background: #fef5e6; color: #f39c12; }}
        .severity-badge.info {{ background: #eaf4fe; color: #3498db; }}
        .footer {{ text-align: center; padding: 20px; color: #999; font-size: 12px; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>截图敏感信息脱敏检测报告</h1>
            <p>生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | 版本: 1.0</p>
        </div>

        <div class="overview-grid">
            <div class="overview-card"><div class="label">截图数量</div><div class="value">{summary.total_screenshots}</div></div>
            <div class="overview-card"><div class="label">敏感信息项</div><div class="value">{summary.total_sensitive_items}</div></div>
            <div class="overview-card"><div class="label">严重</div><div class="value" style="color: #e74c3c;">{summary.critical_count}</div></div>
            <div class="overview-card"><div class="label">警告</div><div class="value" style="color: #f39c12;">{summary.warning_count}</div></div>
            <div class="overview-card"><div class="label">提示</div><div class="value" style="color: #3498db;">{summary.info_count}</div></div>
        </div>

        <div class="section">
            <h3 class="section-title">敏感信息问题清单</h3>
            <ul>
                {problem_items_html}
            </ul>
        </div>

        <div class="section">
            <h3 class="section-title">统计分析</h3>
            <div id="typeChart" style="height: 300px;"></div>
            <div id="severityChart" style="height: 300px;"></div>
        </div>
    </div>

    <script>
        var typeChart = echarts.init(document.getElementById('typeChart'));
        typeChart.setOption({{
            title: {{ text: '敏感信息类型分布', left: 'center' }},
            tooltip: {{ trigger: 'item' }},
            series: [{{
                type: 'pie',
                radius: '50%',
                data: {type_data_json}
            }}]
        }});

        var severityChart = echarts.init(document.getElementById('severityChart'));
        severityChart.setOption({{
            title: {{ text: '问题严重度分布', left: 'center' }},
            tooltip: {{ trigger: 'axis' }},
            xAxis: {{ type: 'category', data: ['严重', '警告', '提示'] }},
            yAxis: {{ type: 'value' }},
            series: [{{ type: 'bar', data: {severity_data_json}}}]
        }});
    </script>
</body>
</html>"""
        return html

    def save_report(self, html_content: str, output_path: str) -> bool:
        """
        保存HTML报告到文件

        Args:
            html_content: HTML报告内容
            output_path: 输出文件路径

        Returns:
            是否保存成功
        """
        try:
            # 确保目录存在
            output_dir = os.path.dirname(output_path)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir, exist_ok=True)

            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
            return True
        except Exception as e:
            return False

    def generate_batch_report(
        self,
        batch_result: BatchAnalysisResult,
        output_dir: str,
        report_filename: str = "report.html"
    ) -> str:
        """
        生成批量分析报告

        Args:
            batch_result: 批量分析结果
            output_dir: 输出目录
            report_filename: 报告文件名

        Returns:
            报告文件路径
        """
        output_path = os.path.join(output_dir, report_filename)

        # 生成标注图片列表
        annotated_images = []
        for analysis in batch_result.analyses:
            if analysis.sensitive_items:
                annotated_data = self.render_annotated_image(analysis)
                if annotated_data:
                    annotated_images.append({
                        "filename": analysis.filename,
                        "image_data": annotated_data,
                        "score": analysis.desensitization_score
                    })

        # 生成整改建议
        suggestions = []
        for analysis in batch_result.analyses:
            suggestions.extend(self._generate_suggestions_for_analysis(analysis))

        # 生成报告
        self.generate_html_report(
            analyses=batch_result.analyses,
            summary=batch_result.summary,
            annotated_images=annotated_images,
            suggestions=suggestions,
            output_path=output_path
        )

        return output_path

    def _generate_suggestions_for_analysis(
        self,
        analysis: ScreenshotAnalysis
    ) -> List[str]:
        """为单个分析结果生成建议"""
        suggestions = []
        seen_types = set()

        for item in analysis.sensitive_items:
            type_name = self.SENSITIVE_TYPE_NAMES.get(
                item.sensitive_type,
                item.sensitive_type.value
            )
            if type_name not in seen_types:
                suggestions.append(
                    f"{analysis.filename}: {item.suggestion or self._get_default_suggestion(item.sensitive_type)}"
                )
                seen_types.add(type_name)

        return suggestions


def create_report_generator(template_dir: Optional[str] = None) -> ReportGenerator:
    """
    创建报告生成器的便捷函数

    Args:
        template_dir: 模板目录路径

    Returns:
        ReportGenerator实例
    """
    return ReportGenerator(template_dir)


class Exporter:
    """数据导出器"""

    @staticmethod
    def export_to_json(
        analyses: List[ScreenshotAnalysis],
        summary: StatisticsSummary,
        output_path: str
    ) -> bool:
        """
        导出分析结果为JSON格式

        Args:
            analyses: 截图分析结果列表
            summary: 统计摘要
            output_path: 输出文件路径

        Returns:
            是否导出成功
        """
        try:
            export_data = {
                "generated_at": datetime.now().isoformat(),
                "version": "1.0",
                "summary": summary.to_dict(),
                "analyses": [a.to_dict() for a in analyses],
                "problem_list": Exporter._generate_problem_list(analyses),
            }

            os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, ensure_ascii=False, indent=2)
            return True
        except Exception:
            return False

    @staticmethod
    def export_to_csv(
        analyses: List[ScreenshotAnalysis],
        output_path: str
    ) -> bool:
        """
        导出分析结果为CSV格式

        Args:
            analyses: 截图分析结果列表
            output_path: 输出文件路径

        Returns:
            是否导出成功
        """
        try:
            import csv

            rows = []
            for analysis in analyses:
                for item in analysis.sensitive_items:
                    bbox_str = ""
                    if item.bbox:
                        bbox_str = f"({item.bbox.x1},{item.bbox.y1})-({item.bbox.x2},{item.bbox.y2})"

                    rows.append({
                        "filename": analysis.filename,
                        "sensitive_type": item.sensitive_type.value,
                        "text": item.text,
                        "masked_text": ReportGenerator._mask_text_static(item.text, item.sensitive_type),
                        "severity": item.severity.value,
                        "confidence": round(item.confidence, 4),
                        "location": bbox_str,
                        "suggestion": item.suggestion or "",
                        "score": round(analysis.desensitization_score, 1),
                    })

            os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
            if not rows:
                # 空结果也创建文件，只写表头
                rows = [{"filename": "", "sensitive_type": "", "text": "", "masked_text": "",
                         "severity": "", "confidence": "", "location": "", "suggestion": "", "score": ""}]

            with open(output_path, 'w', encoding='utf-8-sig', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=[
                    "filename", "sensitive_type", "text", "masked_text",
                    "severity", "confidence", "location", "suggestion", "score"
                ])
                writer.writeheader()
                writer.writerows(rows)
            return True
        except Exception:
            return False

    @staticmethod
    def _generate_problem_list(
        analyses: List[ScreenshotAnalysis]
    ) -> List[Dict[str, str]]:
        """生成问题清单（用于JSON导出）"""
        problem_list = []
        type_names = {
            SensitiveType.CHINESE_NAME: "中文姓名",
            SensitiveType.PHONE_NUMBER: "手机号码",
            SensitiveType.ID_CARD: "身份证号",
            SensitiveType.ADDRESS: "地址信息",
            SensitiveType.DIAGNOSIS: "诊断信息",
            SensitiveType.AMOUNT: "费用金额",
            SensitiveType.HOSPITAL_NUMBER: "住院号/门诊号",
            SensitiveType.MEDICAL_INSURANCE: "医保卡号",
            SensitiveType.BANK_CARD: "银行卡号",
            SensitiveType.EMAIL: "电子邮箱",
            SensitiveType.BIRTHDAY: "出生日期",
            SensitiveType.FAMILY_CONTACT: "家属联系信息",
            SensitiveType.UNKNOWN: "未知类型",
        }
        severity_names = {
            SeverityLevel.CRITICAL: "严重",
            SeverityLevel.WARNING: "警告",
            SeverityLevel.INFO: "提示",
        }

        for analysis in analyses:
            for item in analysis.sensitive_items:
                bbox_str = ""
                if item.bbox:
                    bbox_str = f"({item.bbox.x1}, {item.bbox.y1}) - ({item.bbox.x2}, {item.bbox.y2})"

                problem_list.append({
                    "filename": analysis.filename,
                    "sensitive_type": type_names.get(item.sensitive_type, item.sensitive_type.value),
                    "text_preview": ReportGenerator._mask_text_static(item.text, item.sensitive_type),
                    "severity": severity_names.get(item.severity, item.severity.value),
                    "location": bbox_str,
                    "suggestion": item.suggestion or "",
                })
        return problem_list


# 静态方法版本（用于Exporter不依赖ReportGenerator实例）
class ReportGeneratorHelper:
    """报告生成器辅助方法"""

    @staticmethod
    def _mask_text_static(text: str, sensitive_type: SensitiveType) -> str:
        """对敏感文本进行脱敏处理（静态版本）"""
        if not text:
            return ""

        if sensitive_type == SensitiveType.CHINESE_NAME:
            if len(text) >= 2:
                return text[0] + "*" * (len(text) - 1)
            return text
        elif sensitive_type == SensitiveType.PHONE_NUMBER:
            if len(text) >= 11:
                return text[:3] + "****" + text[-4:]
            return text
        elif sensitive_type == SensitiveType.ID_CARD:
            if len(text) >= 18:
                return text[:6] + "********" + text[-4:]
            return text
        elif sensitive_type == SensitiveType.AMOUNT:
            return "¥***"
        else:
            if len(text) > 10:
                return text[:6] + "***" + text[-2:]
            elif len(text) > 4:
                return text[:2] + "***"
            return "***"


# Patch ReportGenerator to use static helper
ReportGenerator._mask_text_static = staticmethod(ReportGeneratorHelper._mask_text_static)