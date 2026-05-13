"""
截图敏感信息自动脱敏检测器 - 主入口程序

整合所有模块，提供命令行接口
"""

import os
import sys
import logging
import argparse
from pathlib import Path
from typing import Optional

# 设置相对导入
if __name__ == "__main__" or "." not in __name__:
    from models import Config
    from cli import CLI
else:
    from .models import Config
    from .cli import CLI


# 日志配置
def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger:
    """
    配置日志系统

    Args:
        log_level: 日志级别 (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: 日志文件路径，如果为None则只输出到控制台

    Returns:
        配置好的logger对象
    """
    logger = logging.getLogger("screenshot-desensitization-detector")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))

    # 清除已有的处理器
    logger.handlers.clear()

    # 日志格式
    formatter = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # 控制台处理器
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件处理器（如果指定）
    if log_file:
        log_dir = os.path.dirname(log_file)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def load_config_from_yaml(config_path: str) -> Optional[Config]:
    """
    从YAML文件加载配置

    Args:
        config_path: 配置文件路径

    Returns:
        配置对象，加载失败返回None
    """
    import yaml

    if not os.path.exists(config_path):
        return None

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        if not data:
            return Config.default_config()

        config = Config(
            sensitive_type_weights=data.get("sensitive_type_weights", {}),
            detection_rules=data.get("detection_rules", {}),
            scoring_thresholds=data.get("scoring_thresholds", {}),
            image_max_size=data.get("image_max_size", 2048),
            ocr_lang=data.get("ocr_lang", "ch"),
            output_formats=data.get("output_formats", ["html"]),
            log_level=data.get("log_level", "INFO"),
        )
        return config
    except Exception as e:
        print(f"加载配置文件失败: {e}")
        return None


def get_default_config_path() -> Optional[str]:
    """
    获取默认配置文件路径

    搜索顺序：
    1. ./config.yaml
    2. ./config/config.yaml
    3. ~/.screenshot-desensitization-detector/config.yaml
    """
    possible_paths = [
        os.path.join(os.getcwd(), "config.yaml"),
        os.path.join(os.getcwd(), "config", "config.yaml"),
        os.path.expanduser("~/.screenshot-desensitization-detector/config.yaml"),
    ]

    for path in possible_paths:
        if os.path.exists(path):
            return path

    return None


def main() -> int:
    """
    程序主入口

    Returns:
        程序退出码 (0=成功, 1=失败)
    """
    parser = argparse.ArgumentParser(
        description="截图敏感信息自动脱敏检测器 - 医院系统截图敏感信息自动脱敏检测",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s single image.png                    分析单张图片
  %(prog)s batch ./images/                    批量分析图片
  %(prog)s report output/report.html           显示报告
  %(prog)s config --show                      显示当前配置
  %(prog)s -c config.yaml single image.png     使用指定配置分析

环境变量:
  SCRREENSHOT_DETECTOR_CONFIG    配置文件路径
  SCRREENSHOT_DETECTOR_LOG_LEVEL 日志级别 (DEBUG, INFO, WARNING, ERROR)
        """
    )

    parser.add_argument(
        "--version", "-v",
        action="version",
        version="截图敏感信息自动脱敏检测器 v1.0.0"
    )

    parser.add_argument(
        "-c", "--config",
        metavar="FILE",
        help="指定配置文件路径 (YAML格式)"
    )

    parser.add_argument(
        "-l", "--log",
        metavar="FILE",
        help="指定日志文件路径"
    )

    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default="INFO",
        help="设置日志级别 (默认: INFO)"
    )

    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="不显示进度信息"
    )

    parser.add_argument(
        "-o", "--output",
        metavar="DIR",
        help="输出目录"
    )

    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # 单图分析命令
    single_parser = subparsers.add_parser("single", help="分析单张图片")
    single_parser.add_argument("image", help="图片路径")
    single_parser.add_argument("-o", "--output", metavar="DIR", help="输出目录")

    # 批量分析命令
    batch_parser = subparsers.add_parser("batch", help="批量分析图片")
    batch_parser.add_argument("directory", help="图片目录或文件列表")
    batch_parser.add_argument("-o", "--output", metavar="DIR", help="输出目录")
    batch_parser.add_argument(
        "--extensions",
        default="png,jpg,jpeg,bmp",
        help="图片扩展名(逗号分隔, 默认: png,jpg,jpeg,bmp)"
    )

    # 报告命令
    report_parser = subparsers.add_parser("report", help="显示报告")
    report_parser.add_argument("path", help="报告文件路径")

    # 配置命令
    config_parser = subparsers.add_parser("config", help="配置管理")
    config_parser.add_argument("--show", action="store_true", help="显示配置")
    config_parser.add_argument("--set", nargs=2, metavar=("KEY", "VALUE"), help="设置配置")
    config_parser.add_argument("--save", metavar="FILE", help="保存配置到文件")
    config_parser.add_argument("--load", metavar="FILE", help="从文件加载配置")

    args = parser.parse_args()

    # 确定配置路径
    config_path = args.config or os.environ.get("SCREENSHOT_DETECTOR_CONFIG")

    if not config_path:
        config_path = get_default_config_path()

    # 加载配置
    config: Config
    if config_path and os.path.exists(config_path):
        loaded_config = load_config_from_yaml(config_path)
        if loaded_config:
            config = loaded_config
            print(f"已加载配置: {config_path}")
        else:
            config = Config.default_config()
            print("使用默认配置")
    else:
        config = Config.default_config()
        print("使用默认配置")

    # 确定日志级别
    log_level = getattr(logging, args.log_level.upper(), logging.INFO)
    if hasattr(config, "log_level") and config.log_level:
        log_level = getattr(logging, config.log_level.upper(), logging.INFO)

    # 设置日志
    log_file = args.log
    if not log_file:
        log_dir = os.path.join(os.getcwd(), "logs")
        if os.path.exists(os.path.join(os.getcwd(), "data")):
            log_dir = os.path.join(os.getcwd(), "data", "logs")
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, f"detector_{Path(__file__).stem}.log")

    logger = setup_logging(log_level=logging.getLevelName(log_level), log_file=log_file)
    logger.info("=" * 60)
    logger.info("截图敏感信息自动脱敏检测器启动")
    logger.info(f"配置: {config_path or '默认配置'}")
    logger.info(f"日志级别: {logging.getLevelName(log_level)}")
    logger.info("=" * 60)

    # 创建CLI实例
    cli = CLI(config)

    exit_code = 0

    try:
        if args.command == "single":
            if not args.image:
                parser.parse_args(["single", "-h"])
                return 0

            logger.info(f"开始分析单张图片: {args.image}")

            output_dir = args.output or (args.o if hasattr(args, "o") else None)
            analysis = cli.analyze_single(
                image_path=args.image,
                output_dir=output_dir,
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
                        text_preview = item.text[:30] + "..." if len(item.text) > 30 else item.text
                        print(f"  {i}. [{item.severity.value}] {item.sensitive_type.value}: {text_preview}")

                logger.info(f"分析完成: {analysis.filename}, 评分: {analysis.desensitization_score:.1f}")
            else:
                print("\n分析失败")
                logger.error(f"分析失败: {args.image}")
                exit_code = 1

        elif args.command == "batch":
            import glob
            from pathlib import Path as PathLib

            directory = args.directory
            extensions = [ext.strip() for ext in args.extensions.split(",")]

            # 收集图片路径
            if os.path.isdir(directory):
                image_paths = []
                for ext in extensions:
                    image_paths.extend(PathLib(directory).glob(f"*.{ext}"))
                    image_paths.extend(PathLib(directory).glob(f"*.{ext.upper()}"))
                image_paths = [str(p) for p in image_paths]
            elif os.path.isfile(directory):
                image_paths = [p.strip() for p in directory.split(",")]
            else:
                image_paths = directory.split(",")
                expanded_paths = []
                for path in image_paths:
                    if "*" in path or "?" in path:
                        expanded_paths.extend(glob.glob(path))
                    else:
                        expanded_paths.append(path)
                image_paths = expanded_paths

            if not image_paths:
                print("错误: 未找到图片文件")
                logger.error("未找到图片文件")
                return 1

            logger.info(f"开始批量分析: 共 {len(image_paths)} 张图片")

            output_dir = args.output or (args.o if hasattr(args, "o") else None)
            batch_result = cli.analyze_batch(
                image_paths=image_paths,
                output_dir=output_dir,
                show_progress=not args.no_progress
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

                logger.info(f"批量分析完成: 成功 {batch_result.success_count}/{batch_result.summary.total_screenshots}")
            else:
                print("\n批量分析失败")
                logger.error("批量分析失败")
                exit_code = 1

        elif args.command == "report":
            if not os.path.exists(args.path):
                print(f"错误: 报告文件不存在 - {args.path}")
                logger.error(f"报告文件不存在: {args.path}")
                return 1

            success = cli.show_report(args.path)
            if not success:
                exit_code = 1

        elif args.command == "config":
            if args.show:
                cli.config_show()
            elif args.set:
                key, value = args.set
                if not cli.config_update(key, value):
                    exit_code = 1
            elif args.save:
                import yaml
                try:
                    with open(args.save, "w", encoding="utf-8") as f:
                        yaml.dump(cli.config.to_dict(), f, allow_unicode=True, default_flow_style=False)
                    print(f"配置已保存到: {args.save}")
                    logger.info(f"配置已保存: {args.save}")
                except Exception as e:
                    print(f"保存配置失败: {e}")
                    logger.error(f"保存配置失败: {e}")
                    exit_code = 1
            elif args.load:
                loaded_config = load_config_from_yaml(args.load)
                if loaded_config:
                    cli.config = loaded_config
                    print(f"配置已从 {args.load} 加载")
                    logger.info(f"配置已加载: {args.load}")
                else:
                    exit_code = 1
            else:
                config_parser.print_help()

        else:
            parser.print_help()
            return 0

    except KeyboardInterrupt:
        print("\n\n操作已取消")
        logger.warning("操作被用户取消")
        exit_code = 130  # 标准退出码: Ctrl+C

    except Exception as e:
        print(f"\n程序执行出错: {e}")
        logger.exception(f"程序执行出错: {e}")
        exit_code = 1

    finally:
        logger.info(f"程序退出, 退出码: {exit_code}")
        logger.info("=" * 60)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())