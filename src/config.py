"""
配置管理模块 - 配置加载、保存、验证和默认值管理

提供统一的配置管理接口，支持YAML格式配置文件的读写操作。
"""

import os
import copy
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field


# 敏感类型枚举（与 models.py 保持一致）
SENSITIVE_TYPES = [
    "chinese_name",
    "phone_number",
    "id_card",
    "address",
    "diagnosis",
    "amount",
    "hospital_number",
    "medical_insurance",
    "bank_card",
    "email",
    "birthday",
    "family_contact",
]


@dataclass
class Config:
    """配置数据类"""
    sensitive_type_weights: Dict[str, float] = field(default_factory=dict)
    detection_rules: Dict[str, bool] = field(default_factory=dict)
    scoring_thresholds: Dict[str, float] = field(default_factory=dict)
    image_max_size: int = 2048
    ocr_lang: str = "ch"
    output_formats: List[str] = field(default_factory=lambda: ["html"])
    log_level: str = "INFO"

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "sensitive_type_weights": self.sensitive_type_weights,
            "detection_rules": self.detection_rules,
            "scoring_thresholds": self.scoring_thresholds,
            "image_max_size": self.image_max_size,
            "ocr_lang": self.ocr_lang,
            "output_formats": self.output_formats,
            "log_level": self.log_level
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Config":
        """从字典创建配置"""
        return cls(
            sensitive_type_weights=data.get("sensitive_type_weights", {}),
            detection_rules=data.get("detection_rules", {}),
            scoring_thresholds=data.get("scoring_thresholds", {}),
            image_max_size=data.get("image_max_size", 2048),
            ocr_lang=data.get("ocr_lang", "ch"),
            output_formats=data.get("output_formats", ["html"]),
            log_level=data.get("log_level", "INFO"),
        )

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
                "family_contact": 8.0,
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
                "family_contact": True,
            },
            scoring_thresholds={
                "critical": 30.0,
                "warning": 70.0,
                "info": 100.0,
            },
            image_max_size=2048,
            ocr_lang="ch",
            output_formats=["html"],
            log_level="INFO",
        )


class ConfigValidationError(Exception):
    """配置验证异常"""
    pass


class ConfigManager:
    """配置管理器"""

    def __init__(self, config: Optional[Config] = None):
        """
        初始化配置管理器

        Args:
            config: 初始配置，如果为None则使用默认配置
        """
        self.config = config or Config.default_config()

    def load_config(self, config_path: str) -> bool:
        """
        从YAML文件加载配置

        Args:
            config_path: 配置文件路径

        Returns:
            加载是否成功
        """
        import yaml

        if not os.path.exists(config_path):
            return False

        try:
            with open(config_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)

            if not data:
                self.config = Config.default_config()
                return True

            # 验证配置
            validated_data = self.validate_config(data)

            # 合并配置
            self.config = self._merge_config(validated_data)
            return True

        except yaml.YAMLError as e:
            raise ConfigValidationError(f"YAML解析失败: {e}")
        except Exception as e:
            raise ConfigValidationError(f"加载配置失败: {e}")

    def save_config(self, config_path: str) -> bool:
        """
        保存配置到YAML文件

        Args:
            config_path: 配置文件路径

        Returns:
            保存是否成功
        """
        import yaml

        try:
            # 确保目录存在
            config_dir = os.path.dirname(config_path)
            if config_dir:
                os.makedirs(config_dir, exist_ok=True)

            with open(config_path, "w", encoding="utf-8") as f:
                yaml.dump(
                    self.config.to_dict(),
                    f,
                    allow_unicode=True,
                    default_flow_style=False,
                    sort_keys=False
                )
            return True

        except Exception as e:
            raise ConfigValidationError(f"保存配置失败: {e}")

    def validate_config(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        验证配置数据的有效性和完整性

        Args:
            data: 配置数据字典

        Returns:
            验证通过的数据

        Raises:
            ConfigValidationError: 配置验证失败
        """
        validated = {}

        # 验证 sensitive_type_weights
        weights = data.get("sensitive_type_weights", {})
        if not isinstance(weights, dict):
            raise ConfigValidationError("sensitive_type_weights 必须是字典")
        for key, value in weights.items():
            if key not in SENSITIVE_TYPES:
                raise ConfigValidationError(f"未知的敏感类型: {key}")
            if not isinstance(value, (int, float)) or value < 0:
                raise ConfigValidationError(f"敏感类型权重值必须为非负数: {key}")
        validated["sensitive_type_weights"] = weights

        # 验证 detection_rules
        rules = data.get("detection_rules", {})
        if not isinstance(rules, dict):
            raise ConfigValidationError("detection_rules 必须是字典")
        for key, value in rules.items():
            if key not in SENSITIVE_TYPES:
                raise ConfigValidationError(f"未知的敏感类型: {key}")
            if not isinstance(value, bool):
                raise ConfigValidationError(f"检测规则值必须为布尔值: {key}")
        validated["detection_rules"] = rules

        # 验证 scoring_thresholds
        thresholds = data.get("scoring_thresholds", {})
        if not isinstance(thresholds, dict):
            raise ConfigValidationError("scoring_thresholds 必须是字典")
        required_thresholds = ["critical", "warning", "info"]
        for key in required_thresholds:
            if key in thresholds:
                value = thresholds[key]
                if not isinstance(value, (int, float)) or value < 0 or value > 100:
                    raise ConfigValidationError(f"评分阈值必须在0-100之间: {key}")
        validated["scoring_thresholds"] = thresholds

        # 验证 image_max_size
        image_max_size = data.get("image_max_size", 2048)
        if not isinstance(image_max_size, int) or image_max_size < 100:
            raise ConfigValidationError("image_max_size 必须是大于100的整数")
        validated["image_max_size"] = image_max_size

        # 验证 ocr_lang
        ocr_lang = data.get("ocr_lang", "ch")
        if not isinstance(ocr_lang, str) or len(ocr_lang) == 0:
            raise ConfigValidationError("ocr_lang 必须是非空字符串")
        validated["ocr_lang"] = ocr_lang

        # 验证 output_formats
        output_formats = data.get("output_formats", ["html"])
        if not isinstance(output_formats, list):
            raise ConfigValidationError("output_formats 必须是列表")
        valid_formats = ["html", "json", "csv"]
        for fmt in output_formats:
            if fmt not in valid_formats:
                raise ConfigValidationError(f"不支持的输出格式: {fmt}")
        validated["output_formats"] = output_formats

        # 验证 log_level
        log_level = data.get("log_level", "INFO")
        valid_log_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if log_level not in valid_log_levels:
            raise ConfigValidationError(f"无效的日志级别: {log_level}")
        validated["log_level"] = log_level

        return validated

    def _merge_config(self, new_data: Dict[str, Any]) -> Config:
        """
        合并新配置与默认配置

        Args:
            new_data: 新配置数据

        Returns:
            合并后的配置对象
        """
        default = Config.default_config()

        # 深拷贝默认配置
        merged = Config(
            sensitive_type_weights=copy.deepcopy(default.sensitive_type_weights),
            detection_rules=copy.deepcopy(default.detection_rules),
            scoring_thresholds=copy.deepcopy(default.scoring_thresholds),
            image_max_size=default.image_max_size,
            ocr_lang=default.ocr_lang,
            output_formats=copy.deepcopy(default.output_formats),
            log_level=default.log_level,
        )

        # 合并敏感类型权重
        if "sensitive_type_weights" in new_data:
            merged.sensitive_type_weights.update(new_data["sensitive_type_weights"])

        # 合并检测规则
        if "detection_rules" in new_data:
            merged.detection_rules.update(new_data["detection_rules"])

        # 合并评分阈值
        if "scoring_thresholds" in new_data:
            merged.scoring_thresholds.update(new_data["scoring_thresholds"])

        # 更新其他字段
        if "image_max_size" in new_data:
            merged.image_max_size = new_data["image_max_size"]
        if "ocr_lang" in new_data:
            merged.ocr_lang = new_data["ocr_lang"]
        if "output_formats" in new_data:
            merged.output_formats = new_data["output_formats"]
        if "log_level" in new_data:
            merged.log_level = new_data["log_level"]

        return merged

    def update_config(self, key: str, value: Any) -> bool:
        """
        更新单个配置项

        Args:
            key: 配置键
            value: 配置值

        Returns:
            更新是否成功
        """
        try:
            if key in self.config.sensitive_type_weights:
                self.config.sensitive_type_weights[key] = float(value)
            elif key in self.config.detection_rules:
                self.config.detection_rules[key] = bool(value)
            elif key in self.config.scoring_thresholds:
                self.config.scoring_thresholds[key] = float(value)
            elif key == "image_max_size":
                self.config.image_max_size = int(value)
            elif key == "ocr_lang":
                self.config.ocr_lang = str(value)
            elif key == "output_formats":
                if isinstance(value, str):
                    self.config.output_formats = [v.strip() for v in value.split(",")]
                else:
                    self.config.output_formats = list(value)
            elif key == "log_level":
                self.config.log_level = str(value)
            else:
                return False
            return True
        except (ValueError, TypeError):
            return False

    def reset_to_default(self) -> None:
        """重置配置为默认值"""
        self.config = Config.default_config()

    def get_sensitive_types(self) -> List[str]:
        """获取所有敏感类型列表"""
        return SENSITIVE_TYPES.copy()

    def get_enabled_sensitive_types(self) -> List[str]:
        """获取已启用的敏感类型列表"""
        return [t for t in SENSITIVE_TYPES if self.config.detection_rules.get(t, False)]

    def set_detection_rule(self, sensitive_type: str, enabled: bool) -> bool:
        """
        设置检测规则开关

        Args:
            sensitive_type: 敏感类型
            enabled: 是否启用

        Returns:
            设置是否成功
        """
        if sensitive_type not in SENSITIVE_TYPES:
            return False
        self.config.detection_rules[sensitive_type] = enabled
        return True

    def set_weight(self, sensitive_type: str, weight: float) -> bool:
        """
        设置敏感类型权重

        Args:
            sensitive_type: 敏感类型
            weight: 权重值

        Returns:
            设置是否成功
        """
        if sensitive_type not in SENSITIVE_TYPES:
            return False
        if weight < 0:
            return False
        self.config.sensitive_type_weights[sensitive_type] = weight
        return True


def create_config_manager(config: Optional[Config] = None) -> ConfigManager:
    """
    创建配置管理器的便捷函数

    Args:
        config: 初始配置

    Returns:
        ConfigManager实例
    """
    return ConfigManager(config)


def load_config_from_yaml(config_path: str) -> Optional[Config]:
    """
    从YAML文件加载配置的便捷函数

    Args:
        config_path: 配置文件路径

    Returns:
        Config对象，加载失败返回None
    """
    manager = ConfigManager()
    try:
        if manager.load_config(config_path):
            return manager.config
    except ConfigValidationError:
        pass
    return None


def save_config_to_yaml(config: Config, config_path: str) -> bool:
    """
    保存配置到YAML文件的便捷函数

    Args:
        config: Config对象
        config_path: 配置文件路径

    Returns:
        保存是否成功
    """
    manager = ConfigManager(config)
    try:
        return manager.save_config(config_path)
    except ConfigValidationError:
        return False


def get_default_config_path() -> Optional[str]:
    """
    获取默认配置文件路径

    搜索顺序：
    1. ./config.yaml
    2. ./config/config.yaml
    3. ~/.screenshot-desensitization-detector/config.yaml

    Returns:
        找到的配置文件路径，未找到返回None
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
