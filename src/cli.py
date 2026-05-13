"""
CLI主界面模块 - 使用Rich库实现交互式CLI界面
支持单图分析、批量分析、配置管理等命令
"""

import os
import sys
import time
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime

# 处理相对导入问题
if __name__ == "cli" or "." not in __name__:
    from models import (
        ScreenshotAnalysis,
        BatchAnalysisResult,
        Config,
        StatisticsSummary,
        SeverityLevel,
        SensitiveType,
        OCRResult,
        BoundingBox,
    )
    from image_preprocessor import ImagePreprocessor
    from ocr_engine import OCREngine, create_ocr_engine
    from sensitive_detector import SensitiveDetector, create_sensitive_detector
    from coordinate_mapper import CoordinateMapper, create_coordinate_mapper
    from scoring_engine import ScoringEngine, create_scoring_engine
    from report_generator import ReportGenerator, create_report_generator
else:
    from .models import (
        ScreenshotAnalysis,
        BatchAnalysisResult,
        Config,
        StatisticsSummary,
        SeverityLevel,
        SensitiveType,
        OCRResult,
        BoundingBox,
    )
    from .image_preprocessor import ImagePreprocessor
    from .ocr_engine import OCREngine, create_ocr_engine
    from .sensitive_detector import SensitiveDetector, create_sensitive_detector
    from .coordinate_mapper import CoordinateMapper, create_coordinate_mapper
    from .scoring_engine import ScoringEngine, create_scoring_engine
    from .report_generator import ReportGenerator, create_report_generator


class CLI:
    """CLI主类"""

    VERSION = "1.0.0"
    APP_NAME = "截图敏感信息自动脱敏检测器"

    def __init__(self, config: Optional[Config] = None):
        """
        初始化CLI

        Args:
            config: 配置对象，如果为None则使用默认配置
        """
        self.config = config or Config.default_config()
        self.ocr_engine: Optional[OCREngine] = None
        self.sensitive_detector: Optional[SensitiveDetector] = None
        self.scoring_engine: Optional[ScoringEngine] = None
        self.report_generator: Optional[ReportGenerator] = None
        self._initialized = False

    def initialize(self) -> bool:
        """
        初始化各组件

        Returns:
            初始化是否成功
        """
        try:
            # 初始化OCR引擎
            self.ocr_engine = create_ocr_engine(use_gpu=False)
            self.ocr_engine.init_engine()

            # 初始化敏感信息检测器
            self.sensitive_detector = create_sensitive_detector(self.config)

            # 初始化评分引擎
            self.scoring_engine = create_scoring_engine(self.config)

            # 初始化报告生成器
            self.report_generator = create_report_generator()

            self._initialized = True
            return True
        except Exception as e:
            print(f"初始化失败: {e}")
            return False

    def analyze_single(
        self,
        image_path: str,
        output_dir: Optional[str] = None,
        show_progress: bool = True
    ) -> Optional[ScreenshotAnalysis]:
        """
        分析单张图片

        Args:
            image_path: 图片路径
            output_dir: 输出目录
            show_progress: 是否显示进度

        Returns:
            分析结果
        """
        if not self._initialized:
            if not self.initialize():
                return None

        start_time = time.time()

        try:
            # 检查文件是否存在
            if not os.path.exists(image_path):
                print(f"错误: 文件不存在 - {image_path}")
                return None

            filename = os.path.basename(image_path)

            if show_progress:
                print(f"\n正在分析: {filename}")

            # 1. 图像预处理
            if show_progress:
                print("  [1/5] 预处理图像...")
            preprocessor = ImagePreprocessor()
            preprocessed_image, original_image = preprocessor.load_image(image_path)

            if preprocessed_image is None:
                print(f"错误: 无法读取图片 - {image_path}")
                return None

            # 2. OCR识别
            if show_progress:
                print("  [2/5] OCR文字识别...")
            ocr_results = self.ocr_engine.detect_and_recognize(preprocessed_image)

            if show_progress:
                print(f"      识别到 {len(ocr_results)} 个文本区域")

            # 3. 敏感信息检测
            if show_progress:
                print("  [3/5] 检测敏感信息...")
            sensitive_results = self.sensitive_detector.detect_all(ocr_results)

            if show_progress:
                print(f"      检测到 {len(sensitive_results)} 处敏感信息")

            # 4. 坐标映射
            if show_progress:
                print("  [4/5] 映射坐标位置...")
            mapper = create_coordinate_mapper(
                original_width=original_image.shape[1],
                original_height=original_image.shape[0],
                preprocessed_width=preprocessed_image.shape[1],
                preprocessed_height=preprocessed_image.shape[0]
            )
            sensitive_results = mapper.map_sensitive_results_to_original(sensitive_results)
            ocr_results = mapper.map_ocr_results_to_original(ocr_results)

            # 5. 计算评分
            if show_progress:
                print("  [5/5] 计算脱敏评分...")
            analysis = ScreenshotAnalysis(
                filename=filename,
                filepath=os.path.abspath(image_path),
                ocr_results=ocr_results,
                sensitive_items=sensitive_results,
                image_width=original_image.shape[1],
                image_height=original_image.shape[0],
                analyzed_at=datetime.now()
            )
            analysis = self.scoring_engine.update_analysis_score(analysis)

            processing_time = time.time() - start_time
            analysis.processing_time = processing_time

            # 生成报告
            if output_dir:
                self._save_single_report(analysis, output_dir)

            return analysis

        except Exception as e:
            print(f"分析失败: {e}")
            if show_progress:
                import traceback
                traceback.print_exc()
            return None

    def _save_single_report(
        self,
        analysis: ScreenshotAnalysis,
        output_dir: str
    ) -> Optional[str]:
        """保存单张图片的分析报告"""
        try:
            os.makedirs(output_dir, exist_ok=True)

            # 生成HTML报告
            from .report_generator import ReportGenerator
            generator = ReportGenerator()
            html_content = generator.generate_html_report(
                analyses=[analysis],
                summary=StatisticsSummary(
                    total_screenshots=1,
                    total_sensitive_items=analysis.get_sensitive_count(),
                    avg_score=analysis.desensitization_score,
                    critical_count=sum(1 for i in analysis.sensitive_items if i.severity == SeverityLevel.CRITICAL),
                    warning_count=sum(1 for i in analysis.sensitive_items if i.severity == SeverityLevel.WARNING),
                    info_count=sum(1 for i in analysis.sensitive_items if i.severity == SeverityLevel.INFO),
                )
            )

            report_path = os.path.join(output_dir, f"{analysis.filename}_report.html")
            generator.save_report(html_content, report_path)
            return report_path
        except Exception as e:
            print(f"生成报告失败: {e}")
            return None

    def analyze_batch(
        self,
        image_paths: List[str],
        output_dir: Optional[str] = None,
        show_progress: bool = True,
        output_format: str = "html"
    ) -> Optional[BatchAnalysisResult]:
        """
        批量分析图片

        Args:
            image_paths: 图片路径列表
            output_dir: 输出目录
            show_progress: 是否显示进度

        Returns:
            批量分析结果
        """
        if not self._initialized:
            if not self.initialize():
                return None

        start_time = time.time()
        analyses: List[ScreenshotAnalysis] = []
        success_count = 0
        failure_count = 0

        total = len(image_paths)

        if show_progress:
            print(f"\n开始批量分析: 共 {total} 张图片")

        for i, image_path in enumerate(image_paths, 1):
            if show_progress:
                print(f"\n[{i}/{total}] 正在处理: {os.path.basename(image_path)}")

            analysis = self.analyze_single(image_path, output_dir=None, show_progress=False)

            if analysis:
                analyses.append(analysis)
                success_count += 1
                if show_progress:
                    print(f"      评分: {analysis.desensitization_score:.1f} | 敏感项: {analysis.get_sensitive_count()}")
            else:
                failure_count += 1
                if show_progress:
                    print(f"      [失败]")

        total_processing_time = time.time() - start_time

        # 生成汇总统计
        summary = StatisticsSummary()
        summary.total_screenshots = total
        summary.total_sensitive_items = sum(a.get_sensitive_count() for a in analyses)
        summary.avg_score = sum(a.desensitization_score for a in analyses) / len(analyses) if analyses else 100.0
        summary.critical_count = sum(
            sum(1 for item in a.sensitive_items if item.severity == SeverityLevel.CRITICAL)
            for a in analyses
        )
        summary.warning_count = sum(
            sum(1 for item in a.sensitive_items if item.severity == SeverityLevel.WARNING)
            for a in analyses
        )
        summary.info_count = sum(
            sum(1 for item in a.sensitive_items if item.severity == SeverityLevel.INFO)
            for a in analyses
        )

        # 类型分布
        type_dist: Dict[str, int] = {}
        for a in analyses:
            for item in a.sensitive_items:
                type_name = item.sensitive_type.value
                type_dist[type_name] = type_dist.get(type_name, 0) + 1
        summary.type_distribution = type_dist

        batch_result = BatchAnalysisResult(
            analyses=analyses,
            summary=summary,
            total_processing_time=total_processing_time,
            success_count=success_count,
            failure_count=failure_count
        )

        # 生成批量报告
        if output_dir:
            self._save_batch_report(batch_result, output_dir, output_format)

        return batch_result

    def _save_batch_report(
        self,
        batch_result: BatchAnalysisResult,
        output_dir: str,
        output_format: str = "html"
    ) -> Optional[str]:
        """保存批量分析报告"""
        try:
            os.makedirs(output_dir, exist_ok=True)
            generator = ReportGenerator()

            if output_format == "json":
                report_path = os.path.join(output_dir, "report.json")
                success = generator.export_to_json(
                    analyses=batch_result.analyses,
                    summary=batch_result.summary,
                    output_path=report_path
                )
                if success:
                    return report_path
                else:
                    print(f"JSON导出失败")
                    return None
            elif output_format == "csv":
                report_path = os.path.join(output_dir, "report.csv")
                success = generator.export_to_csv(
                    analyses=batch_result.analyses,
                    output_path=report_path
                )
                if success:
                    return report_path
                else:
                    print(f"CSV导出失败")
                    return None
            else:
                # 默认HTML
                report_path = generator.generate_batch_report(
                    batch_result=batch_result,
                    output_dir=output_dir
                )
                return report_path
        except Exception as e:
            print(f"生成批量报告失败: {e}")
            return None

    def show_report(self, report_path: str) -> bool:
        """
        显示报告

        Args:
            report_path: 报告文件路径

        Returns:
            是否成功
        """
        if not os.path.exists(report_path):
            print(f"错误: 报告文件不存在 - {report_path}")
            return False

        try:
            # 根据文件类型处理
            if report_path.endswith('.html'):
                print(f"\n报告文件: {report_path}")
                print("请使用浏览器打开报告文件查看详细结果")
                # 尝试打开浏览器
                import webbrowser
                webbrowser.open(f"file://{os.path.abspath(report_path)}")
            elif report_path.endswith('.json'):
                import json
                with open(report_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                print("\n=== 报告摘要 ===")
                print(json.dumps(data, ensure_ascii=False, indent=2))
            else:
                print(f"不支持的报告格式: {report_path}")
                return False

            return True
        except Exception as e:
            print(f"显示报告失败: {e}")
            return False

    def config_show(self) -> None:
        """显示当前配置"""
        print("\n=== 当前配置 ===")
        print(f"图片最大尺寸: {self.config.image_max_size}px")
        print(f"OCR语言: {self.config.ocr_lang}")
        print(f"输出格式: {', '.join(self.config.output_formats)}")
        print("\n敏感类型权重:")
        for key, value in self.config.sensitive_type_weights.items():
            print(f"  {key}: {value}")
        print("\n检测规则:")
        for key, value in self.config.detection_rules.items():
            status = "启用" if value else "禁用"
            print(f"  {key}: {status}")

    def config_update(self, key: str, value: Any) -> bool:
        """
        更新配置

        Args:
            key: 配置键
            value: 配置值

        Returns:
            是否成功
        """
        try:
            if key in self.config.sensitive_type_weights:
                self.config.sensitive_type_weights[key] = float(value)
                print(f"已更新敏感类型权重: {key} = {value}")
            elif key in self.config.detection_rules:
                self.config.detection_rules[key] = bool(value)
                print(f"已更新检测规则: {key} = {value}")
            elif key == "image_max_size":
                self.config.image_max_size = int(value)
                print(f"已更新图片最大尺寸: {value}px")
            elif key == "ocr_lang":
                self.config.ocr_lang = str(value)
                print(f"已更新OCR语言: {value}")
            else:
                print(f"错误: 未知配置键 - {key}")
                return False
            return True
        except Exception as e:
            print(f"更新配置失败: {e}")
            return False


def create_cli(config: Optional[Config] = None) -> CLI:
    """
    创建CLI实例的便捷函数

    Args:
        config: 配置对象

    Returns:
        CLI实例
    """
    return CLI(config)


def main():
    """CLI主入口"""
    import argparse

    parser = argparse.ArgumentParser(
        description="截图敏感信息自动脱敏检测器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s single image.png                    分析单张图片
  %(prog)s batch ./images/                    批量分析图片
  %(prog)s report output/report.html           显示报告
  %(prog)s config --show                     显示当前配置
  %(prog)s config --set chinese_name=true     更新配置
        """
    )

    parser.add_argument(
        '--version', '-v',
        action='version',
        version=f"%(prog)s {CLI.VERSION}"
    )

    subparsers = parser.add_subparsers(dest='command', help='子命令')

    # 单图分析命令
    single_parser = subparsers.add_parser('single', help='分析单张图片')
    single_parser.add_argument('image', help='图片路径')
    single_parser.add_argument('-o', '--output', help='输出目录', default=None)
    single_parser.add_argument('--no-progress', action='store_true', help='不显示进度')

    # 批量分析命令
    batch_parser = subparsers.add_parser('batch', help='批量分析图片')
    batch_parser.add_argument('directory', help='图片目录或文件列表')
    batch_parser.add_argument('-o', '--output', help='输出目录', default=None)
    batch_parser.add_argument('--no-progress', action='store_true', help='不显示进度')
    batch_parser.add_argument('--extensions', default='png,jpg,jpeg,bmp', help='图片扩展名(逗号分隔)')
    batch_parser.add_argument('--format', choices=['html', 'json', 'csv'], default='html', help='输出格式(默认html)')

    # 报告命令
    report_parser = subparsers.add_parser('report', help='显示报告')
    report_parser.add_argument('path', help='报告文件路径')

    # 配置命令
    config_parser = subparsers.add_parser('config', help='配置管理')
    config_parser.add_argument('--show', action='store_true', help='显示配置')
    config_parser.add_argument('--set', nargs=2, metavar=('KEY', 'VALUE'), help='设置配置')
    config_parser.add_argument('--save', metavar='FILE', help='保存配置到文件')
    config_parser.add_argument('--load', metavar='FILE', help='从文件加载配置')

    args = parser.parse_args()

    # 创建CLI实例
    cli = CLI()

    # 执行命令
    if args.command == 'single':
        analysis = cli.analyze_single(
            image_path=args.image,
            output_dir=args.output,
            show_progress=not args.no_progress
        )
        if analysis:
            print(f"\n=== 分析结果 ===")
            print(f"文件名: {analysis.filename}")
            print(f"评分: {analysis.desensitization_score:.1f}")
            print(f"严重度: {analysis.severity_level.value}")
            print(f"敏感信息项: {analysis.get_sensitive_count()}")
            print(f"处理时间: {analysis.processing_time:.2f}秒")

            if analysis.get_sensitive_count() > 0:
                print("\n敏感信息详情:")
                for i, item in enumerate(analysis.sensitive_items, 1):
                    print(f"  {i}. [{item.severity.value}] {item.sensitive_type.value}: {item.text[:20]}...")
        else:
            print("\n分析失败")
            sys.exit(1)

    elif args.command == 'batch':
        # 获取图片列表
        directory = args.directory
        extensions = [ext.strip() for ext in args.extensions.split(',')]

        if os.path.isdir(directory):
            image_paths = []
            for ext in extensions:
                image_paths.extend(Path(directory).glob(f"*.{ext}"))
                image_paths.extend(Path(directory).glob(f"*.{ext.upper()}"))
            image_paths = [str(p) for p in image_paths]
        elif os.path.isfile(directory):
            # 逗号分隔的文件列表
            image_paths = [p.strip() for p in directory.split(',')]
        else:
            image_paths = directory.split(',')
            # 扩展shell glob模式
            import glob
            expanded_paths = []
            for path in image_paths:
                if '*' in path or '?' in path:
                    expanded_paths.extend(glob.glob(path))
                else:
                    expanded_paths.append(path)
            image_paths = expanded_paths

        if not image_paths:
            print(f"错误: 未找到图片文件")
            sys.exit(1)

        batch_result = cli.analyze_batch(
            image_paths=image_paths,
            output_dir=args.output,
            show_progress=not args.no_progress,
            output_format=args.format
        )

        if batch_result:
            print(f"\n=== 批量分析结果 ===")
            print(f"总图片数: {batch_result.summary.total_screenshots}")
            print(f"成功: {batch_result.success_count}")
            print(f"失败: {batch_result.failure_count}")
            print(f"平均评分: {batch_result.summary.avg_score:.1f}")
            print(f"敏感信息总数: {batch_result.summary.total_sensitive_items}")
            print(f"严重: {batch_result.summary.critical_count}")
            print(f"警告: {batch_result.summary.warning_count}")
            print(f"提示: {batch_result.summary.info_count}")
            print(f"总处理时间: {batch_result.total_processing_time:.2f}秒")

            if args.output:
                print(f"\n报告已保存到: {args.output}")
        else:
            print("\n批量分析失败")
            sys.exit(1)

    elif args.command == 'report':
        success = cli.show_report(args.path)
        if not success:
            sys.exit(1)

    elif args.command == 'config':
        if args.show:
            cli.config_show()
        elif args.set:
            key, value = args.set
            if not cli.config_update(key, value):
                sys.exit(1)
        elif args.save:
            import yaml
            try:
                with open(args.save, 'w', encoding='utf-8') as f:
                    yaml.dump(cli.config.to_dict(), f, allow_unicode=True)
                print(f"配置已保存到: {args.save}")
            except Exception as e:
                print(f"保存配置失败: {e}")
                sys.exit(1)
        elif args.load:
            import yaml
            try:
                with open(args.load, 'r', encoding='utf-8') as f:
                    data = yaml.safe_load(f)
                cli.config = Config(
                    sensitive_type_weights=data.get('sensitive_type_weights', {}),
                    detection_rules=data.get('detection_rules', {}),
                    scoring_thresholds=data.get('scoring_thresholds', {}),
                    image_max_size=data.get('image_max_size', 2048),
                    ocr_lang=data.get('ocr_lang', 'ch'),
                    output_formats=data.get('output_formats', ['html'])
                )
                print(f"配置已从 {args.load} 加载")
            except Exception as e:
                print(f"加载配置失败: {e}")
                sys.exit(1)
        else:
            config_parser.print_help()

    else:
        parser.print_help()


if __name__ == '__main__':
    main()
