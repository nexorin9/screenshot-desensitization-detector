"""
敏感信息检测器模块 - 检测截图中的敏感信息
支持：姓名、手机号、身份证号、地址、诊断、费用、住院号、医保卡号等
"""

import re
from typing import List, Optional, Callable
from dataclasses import dataclass

from .models import (
    OCRResult,
    SensitiveInfoResult,
    SensitiveType,
    SeverityLevel,
    BoundingBox,
    Config,
)


# 敏感类型到严重度的默认映射
SENSITIVE_TYPE_SEVERITY = {
    SensitiveType.ID_CARD: SeverityLevel.CRITICAL,
    SensitiveType.MEDICAL_INSURANCE: SeverityLevel.CRITICAL,
    SensitiveType.BANK_CARD: SeverityLevel.CRITICAL,
    SensitiveType.PHONE_NUMBER: SeverityLevel.WARNING,
    SensitiveType.DIAGNOSIS: SeverityLevel.WARNING,
    SensitiveType.HOSPITAL_NUMBER: SeverityLevel.WARNING,
    SensitiveType.FAMILY_CONTACT: SeverityLevel.WARNING,
    SensitiveType.CHINESE_NAME: SeverityLevel.INFO,
    SensitiveType.ADDRESS: SeverityLevel.INFO,
    SensitiveType.AMOUNT: SeverityLevel.INFO,
    SensitiveType.EMAIL: SeverityLevel.INFO,
    SensitiveType.BIRTHDAY: SeverityLevel.INFO,
}

# 敏感类型到整改建议的默认映射
SENSITIVE_TYPE_SUGGESTION = {
    SensitiveType.CHINESE_NAME: "建议对姓名进行脱敏处理，如使用「张*」形式",
    SensitiveType.PHONE_NUMBER: "建议对手机号进行脱敏处理，如使用「138****5678」形式",
    SensitiveType.ID_CARD: "建议对身份证号进行脱敏处理，如使用「110101**********1234」形式",
    SensitiveType.ADDRESS: "建议对详细地址进行脱敏处理，如使用「北京市朝阳区」形式",
    SensitiveType.DIAGNOSIS: "建议对诊断信息进行脱敏处理，如使用「疾病类别」形式",
    SensitiveType.AMOUNT: "建议对费用金额进行脱敏处理，如使用「¥***」形式",
    SensitiveType.HOSPITAL_NUMBER: "建议对住院号/门诊号进行脱敏处理，如使用「***」形式",
    SensitiveType.MEDICAL_INSURANCE: "建议对医保卡号进行脱敏处理，如使用「***」形式",
    SensitiveType.BANK_CARD: "建议对银行卡号进行脱敏处理，如使用「**** **** **** 1234」形式",
    SensitiveType.EMAIL: "建议对邮箱地址进行脱敏处理，如使用「u***@example.com」形式",
    SensitiveType.BIRTHDAY: "建议对出生日期进行脱敏处理，如使用「****年**月**日」形式",
    SensitiveType.FAMILY_CONTACT: "建议对家属联系信息进行脱敏处理，如使用「家属：***」形式",
}


@dataclass
class SensitivityFilter:
    """敏感信息检测结果过滤器"""
    min_confidence: float = 0.5
    enabled_types: Optional[List[SensitiveType]] = None

    def should_include(self, result: SensitiveInfoResult) -> bool:
        """判断检测结果是否应该保留"""
        if result.confidence < self.min_confidence:
            return False
        if self.enabled_types is not None and result.sensitive_type not in self.enabled_types:
            return False
        return True


class BaseDetector:
    """检测器基类"""

    def __init__(self, sensitive_type: SensitiveType):
        self.sensitive_type = sensitive_type
        self._pattern: Optional[re.Pattern] = None

    def detect(self, ocr_result: OCRResult) -> Optional[SensitiveInfoResult]:
        """检测单条OCR结果"""
        raise NotImplementedError

    def _create_result(
        self,
        text: str,
        ocr_result: OCRResult,
        confidence: float,
        rule_description: str
    ) -> SensitiveInfoResult:
        """创建检测结果"""
        return SensitiveInfoResult(
            sensitive_type=self.sensitive_type,
            text=text,
            bbox=ocr_result.bbox,
            confidence=confidence,
            rule_description=rule_description,
            severity=SENSITIVE_TYPE_SEVERITY.get(self.sensitive_type, SeverityLevel.INFO),
            suggestion=SENSITIVE_TYPE_SUGGESTION.get(self.sensitive_type, "建议进行脱敏处理")
        )


class ChineseNameDetector(BaseDetector):
    """中文姓名检测器 - 检测2-4字的中文姓名"""

    # 常见姓氏列表（用于提高置信度）
    COMMON_SURNAMES = {
        # 单姓
        '王', '李', '张', '刘', '陈', '杨', '黄', '赵', '周', '吴',
        '徐', '孙', '马', '朱', '胡', '郭', '林', '何', '高', '梁',
        '郑', '罗', '宋', '谢', '唐', '韩', '曹', '许', '邓', '萧',
        '冯', '曾', '程', '蔡', '彭', '潘', '袁', '於', '董', '余',
        '苏', '叶', '吕', '魏', '蒋', '田', '杜', '丁', '沈', '姜',
        '范', '江', '傅', '钟', '卢', '汪', '戴', '崔', '任', '陆',
        '廖', '姚', '方', '金', '邱', '夏', '谭', '韦', '贾', '邹',
        '石', '熊', '孟', '秦', '阎', '薛', '侯', '雷', '白', '龙',
        '段', '焦', '孔', '丘', '毛', '江', '洪', '龚', '万', '严',
        '章', '武', '符', '左', '石', '崔', '吉', '钮', '龚', '嵇',
        '滑', '赖', '卓', '阚', '诸', '刺', '慎', '同情', '上官', '欧阳',
        '司马', '诸葛', '南宫', '夏侯', '诸葛', '闻人', '东方', '赫连', '皇甫', '尉迟',
        '公羊', '澹台', '公冶', '宗政', '濮阳', '淳于', '单于', '太叔', '申屠', '公孙',
        '仲孙', '轩辕', '令狐', '钟离', '宇文', '长孙', '慕容', '鲜于', '闾丘', '司徒',
        '司空', '亓官', '司寇', '仉', '督', '子车', '颛孙', '端木', '巫马', '公西',
        '漆雕', '乐正', '壤驷', '公良', '拓跋', '夹谷', '宰父', '谷利', '木闻', '闻',
        '百里', '东门', '南门', '北门', '西门', '列姓',
    }

    # 常见名字用字（用于排除非姓名模式）
    COMMON_NAME_CHARS = {
        '伟', '芳', '娜', '秀', '敏', '静', '丽', '强', '磊', '军',
        '洋', '勇', '艳', '杰', '娟', '涛', '明', '超', '秀', '霞',
        '平', '刚', '桂', '英', '华', '慧', '巧', '美', '娟', '兰',
        '红', '梅', '建军', '桂英', '辉', '玲', '莉', '鹏', '飞', '欢',
    }

    def __init__(self):
        super().__init__(SensitiveType.CHINESE_NAME)
        # 2-4个汉字组成的字符串，不包含数字和常见标点
        self._pattern = re.compile(r'^[\u4e00-\u9fa5]{2,4}$')

    def detect(self, ocr_result: OCRResult) -> Optional[SensitiveInfoResult]:
        """检测中文姓名"""
        text = ocr_result.text.strip()

        if not self._pattern.match(text):
            return None

        # 至少包含一个姓氏
        if text[0] not in self.COMMON_SURNAMES and len(text) == 2:
            return None

        # 计算置信度
        confidence = 0.6  # 基础置信度

        # 如果首字是常见姓氏，增加置信度
        if text[0] in self.COMMON_SURNAMES:
            confidence += 0.2

        # 如果末字是常见名字用字，增加置信度
        if text[-1] in self.COMMON_NAME_CHARS:
            confidence += 0.1

        # 如果是2字名且首字是常见姓氏，置信度更高
        if len(text) == 2 and text[0] in self.COMMON_SURNAMES:
            confidence = 0.85

        # 如果是3-4字且符合姓名结构
        if len(text) >= 3:
            confidence = min(confidence + 0.1, 0.9)

        return self._create_result(
            text=text,
            ocr_result=ocr_result,
            confidence=min(confidence, 0.95),
            rule_description=f"中文姓名检测：{len(text)}字，符合姓名结构"
        )


class PhoneNumberDetector(BaseDetector):
    """手机号检测器 - 检测11位手机号"""

    def __init__(self):
        super().__init__(SensitiveType.PHONE_NUMBER)
        # 手机号正则：1开头，第二位3-9，共11位
        self._pattern = re.compile(r'^1[3-9]\d{9}$')
        # 宽松模式：可能包含分隔符的手机号
        self._loose_pattern = re.compile(r'1[3-9][\s\-]?\d{4}[\s\-]?\d{4}')

    def detect(self, ocr_result: OCRResult) -> Optional[SensitiveInfoResult]:
        """检测手机号"""
        text = ocr_result.text.strip().replace(' ', '').replace('-', '')

        # 严格匹配
        if self._pattern.match(text):
            return self._create_result(
                text=text,
                ocr_result=ocr_result,
                confidence=0.95,
                rule_description="严格匹配11位手机号格式"
            )

        # 宽松匹配
        loose_match = self._loose_pattern.search(ocr_result.text)
        if loose_match:
            matched = loose_match.group().replace(' ', '').replace('-', '')
            if self._pattern.match(matched):
                return self._create_result(
                    text=matched,
                    ocr_result=ocr_result,
                    confidence=0.8,
                    rule_description="宽松匹配手机号格式（可能包含分隔符）"
                )

        return None


class IDCardDetector(BaseDetector):
    """身份证号检测器 - 检测18位身份证号"""

    def __init__(self):
        super().__init__(SensitiveType.ID_CARD)
        # 18位身份证号正则
        self._pattern = re.compile(r'^[1-9]\d{5}(19|20)\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])\d{3}[\dXx]$')
        # 宽松模式
        self._loose_pattern = re.compile(r'[1-9]\d{5}(19|20)\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])\d{3}[\dXx]')

    def _validate_checksum(self, id_card: str) -> bool:
        """验证身份证校验位"""
        if len(id_card) != 18:
            return False

        # 加权因子
        weights = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2]
        # 校验码映射
        check_codes = '10X98765432'

        sum_value = sum(int(id_card[i]) * weights[i] for i in range(17))
        expected_check = check_codes[sum_value % 11]
        return expected_check == id_card[17].upper()

    def detect(self, ocr_result: OCRResult) -> Optional[SensitiveInfoResult]:
        """检测身份证号"""
        text = ocr_result.text.strip().upper()

        # 严格匹配
        if self._pattern.match(text):
            checksum_valid = self._validate_checksum(text)
            return self._create_result(
                text=text,
                ocr_result=ocr_result,
                confidence=0.95 if checksum_valid else 0.75,
                rule_description=f"严格匹配18位身份证号（校验位{'有效' if checksum_valid else '无效但格式正确'}）"
            )

        # 宽松匹配
        loose_match = self._loose_pattern.search(ocr_result.text.upper())
        if loose_match:
            matched = loose_match.group()
            checksum_valid = self._validate_checksum(matched)
            return self._create_result(
                text=matched,
                ocr_result=ocr_result,
                confidence=0.8 if checksum_valid else 0.6,
                rule_description="宽松匹配身份证号格式"
            )

        return None


class AddressDetector(BaseDetector):
    """地址检测器 - 检测地址关键词"""

    ADDRESS_KEYWORDS = [
        '省', '市', '区', '县', '街', '路', '道', '巷', '弄', '号',
        '村', '镇', '乡', '委会', '栋', '单元', '楼层', '室', '房',
        '号楼', '幢', '大厦', '小区', '花园', '苑', '公寓', '广场',
        '楼', '层', '单元',
    ]

    ADDRESS_PREFIXES = [
        '住', '地址', '户籍', '家庭住址', '现住址', '住址', '家庭地址',
        '联系地址', '通讯地址', '送达地址',
    ]

    def __init__(self):
        super().__init__(SensitiveType.ADDRESS)
        # 地址关键词组合（至少包含2个关键词或包含省市区）
        self._pattern = re.compile(
            r'[\u4e00-\u9fa5]+(?:省|市|区|县|街|路|道|巷|弄|号|村|镇|乡)[^\n]{5,50}'
        )
        self._prefix_pattern = re.compile(
            r'(?:住|地址|户籍|家庭住址|现住址|住址|家庭地址|联系地址|通讯地址|送达地址)[:：]?\s*([\u4e00-\u9fa50-9]{10,100})',
            re.IGNORECASE
        )

    def detect(self, ocr_result: OCRResult) -> Optional[SensitiveInfoResult]:
        """检测地址信息"""
        text = ocr_result.text.strip()

        # 检查是否包含地址前缀
        prefix_match = self._prefix_pattern.search(text)
        if prefix_match:
            address = prefix_match.group(1).strip()
            if len(address) >= 8:
                return self._create_result(
                    text=address,
                    ocr_result=ocr_result,
                    confidence=0.85,
                    rule_description=f"通过地址前缀识别：包含「{prefix_match.group(0)[:2]}」"
                )

        # 检查是否匹配地址模式
        if self._pattern.match(text):
            # 检查关键词数量
            keyword_count = sum(1 for kw in self.ADDRESS_KEYWORDS if kw in text)
            confidence = min(0.6 + keyword_count * 0.1, 0.9)
            return self._create_result(
                text=text,
                ocr_result=ocr_result,
                confidence=confidence,
                rule_description=f"地址模式匹配，包含{keyword_count}个地址关键词"
            )

        # 简单关键词检测
        keyword_count = sum(1 for kw in self.ADDRESS_KEYWORDS if kw in text)
        if keyword_count >= 3:
            return self._create_result(
                text=text,
                ocr_result=ocr_result,
                confidence=0.55,
                rule_description=f"地址关键词检测：包含{keyword_count}个地址关键词"
            )

        return None


class DiagnosisDetector(BaseDetector):
    """诊断信息检测器 - 检测诊断相关关键词"""

    DIAGNOSIS_KEYWORDS = [
        '诊断', '患有', '确诊', '入院诊断', '出院诊断', '门诊诊断', '急诊诊断',
        '术前诊断', '术后诊断', '最终诊断', '印象', '检查诊断',
        '西医诊断', '中医诊断', '主要诊断', '次要诊断', '合并诊断',
        '病历诊断', '会诊诊断', '治疗诊断',
    ]

    # 常见诊断术语
    COMMON_DIAGNOSIS_TERMS = [
        '高血压', '糖尿病', '冠心病', '肺炎', '肝炎', '胃炎', '肠炎', '胆囊炎',
        '肾炎', '膀胱炎', '脑梗塞', '脑出血', '心梗', '心绞痛', '心衰', '心律失常',
        '哮喘', '支气管炎', '肺癌', '胃癌', '肝癌', '乳腺癌', '宫颈癌', '白血病',
        '贫血', '血小板减少', '肝硬化', '肾功能不全', '尿毒症', '癫痫', '帕金森',
        '精神分裂', '抑郁症', '焦虑症', '失眠', '头痛', '眩晕', '腹痛', '腹泻',
    ]

    def __init__(self):
        super().__init__(SensitiveType.DIAGNOSIS)
        self._pattern = re.compile(
            r'(?:诊断|患有|确诊|入院|出院|门诊|急诊|术前|术后|主要|次要)[:：]\s*([^\n]{5,100})',
            re.IGNORECASE
        )

    def detect(self, ocr_result: OCRResult) -> Optional[SensitiveInfoResult]:
        """检测诊断信息"""
        text = ocr_result.text.strip()

        # 匹配诊断格式
        match = self._pattern.search(text)
        if match:
            diagnosis = match.group(1).strip()
            if len(diagnosis) >= 3:
                return self._create_result(
                    text=diagnosis,
                    ocr_result=ocr_result,
                    confidence=0.85,
                    rule_description="诊断格式匹配"
                )

        # 检查是否包含诊断关键词
        keyword_count = sum(1 for kw in self.DIAGNOSIS_KEYWORDS if kw in text)
        if keyword_count >= 1:
            # 检查是否包含常见诊断术语
            term_count = sum(1 for term in self.COMMON_DIAGNOSIS_TERMS if term in text)
            confidence = min(0.6 + keyword_count * 0.1 + term_count * 0.05, 0.9)
            return self._create_result(
                text=text,
                ocr_result=ocr_result,
                confidence=confidence,
                rule_description=f"诊断关键词检测：包含{keyword_count}个诊断关键词，{term_count}个常见诊断术语"
            )

        return None


class AmountDetector(BaseDetector):
    """费用金额检测器 - 检测费用金额"""

    def __init__(self):
        super().__init__(SensitiveType.AMOUNT)
        # 金额正则：¥符号开头，支持千分位
        self._pattern = re.compile(
            r'[¥￥$]?\s*(\d{1,10}(?:,\d{3})*(?:\.\d{1,2})?)\s*(?:元|块)?',
            re.IGNORECASE
        )
        # 纯数字金额
        self._amount_only_pattern = re.compile(r'\d+\.\d{2}')

    def detect(self, ocr_result: OCRResult) -> Optional[SensitiveInfoResult]:
        """检测费用金额"""
        text = ocr_result.text.strip()

        # 排除日期格式（如 2024年5月、2024-01-01 等）
        if re.search(r'\d{4}[\-年]\d{1,2}[\-月日]', text):
            return None

        # 匹配金额格式
        match = self._pattern.search(text)
        if match:
            amount = match.group(0).strip()
            try:
                value = float(match.group(1).replace(',', ''))
                # 大额金额置信度更高
                confidence = 0.8 if value > 1000 else 0.7
                return self._create_result(
                    text=amount,
                    ocr_result=ocr_result,
                    confidence=confidence,
                    rule_description=f"费用金额检测：{value}元"
                )
            except ValueError:
                pass

        # 检查纯数字金额（两位小数）
        if self._amount_only_pattern.search(text):
            # 排除日期等干扰
            if '年' not in text and '月' not in text and '日' not in text:
                return self._create_result(
                    text=text,
                    ocr_result=ocr_result,
                    confidence=0.5,
                    rule_description="可能的费用金额检测"
                )

        return None


class HospitalNumberDetector(BaseDetector):
    """住院号/门诊号检测器"""

    HOSPITAL_NUMBER_PREFIXES = [
        '住院号', '门诊号', '就诊号', '病案号', '病历号', '患者ID', '患者ID号',
        '住院号:', '门诊号:', '就诊号:', '病案号:', '病历号:', '患者ID:',
        '住院号：', '门诊号：', '就诊号：', '病案号：', '病历号：', '患者ID：',
    ]

    def __init__(self):
        super().__init__(SensitiveType.HOSPITAL_NUMBER)
        # 住院号格式：通常为数字，部分有前缀
        self._pattern = re.compile(
            r'(?:住院号|门诊号|就诊号|病案号|病历号|患者ID)[:：]?\s*([A-Z]?\d{6,12})',
            re.IGNORECASE
        )
        # 纯数字格式
        self._number_pattern = re.compile(r'^\d{6,12}$')

    def detect(self, ocr_result: OCRResult) -> Optional[SensitiveInfoResult]:
        """检测住院号/门诊号"""
        text = ocr_result.text.strip()

        # 匹配带前缀的格式
        match = self._pattern.search(text)
        if match:
            number = match.group(1).strip()
            prefix = match.group(0)[:4]
            return self._create_result(
                text=number,
                ocr_result=ocr_result,
                confidence=0.9,
                rule_description=f"通过「{prefix}」前缀识别"
            )

        # 纯数字格式（需要配合上下文判断）
        if self._number_pattern.match(text):
            # 6-12位数字可能是住院号/门诊号
            return self._create_result(
                text=text,
                ocr_result=ocr_result,
                confidence=0.5,
                rule_description="可能的住院号/门诊号（纯数字格式）"
            )

        return None


class MedicalInsuranceDetector(BaseDetector):
    """医保卡号检测器"""

    MEDICAL_INSURANCE_PREFIXES = [
        '医保号', '医保卡号', '社保号', '社会保险号', '医保编号',
        '医保号:', '医保卡号:', '社保号:', '社会保险号:', '医保编号:',
        '医保号：', '医保卡号：', '社保号：', '社会保险号：', '医保编号：',
    ]

    def __init__(self):
        super().__init__(SensitiveType.MEDICAL_INSURANCE)
        # 医保号格式：通常为数字或字母数字组合
        self._pattern = re.compile(
            r'(?:医保号|医保卡号|社保号|社会保险号|医保编号)[:：]?\s*([A-Z0-9]{8,20})',
            re.IGNORECASE
        )
        # 常见医保号格式（18位或10位）
        self._common_pattern = re.compile(r'^[A-Z0-9]{10,18}$')

    def detect(self, ocr_result: OCRResult) -> Optional[SensitiveInfoResult]:
        """检测医保卡号"""
        text = ocr_result.text.strip().upper()

        # 匹配带前缀的格式
        match = self._pattern.search(ocr_result.text.upper())
        if match:
            number = match.group(1).strip()
            return self._create_result(
                text=number,
                ocr_result=ocr_result,
                confidence=0.9,
                rule_description="通过医保相关前缀识别"
            )

        # 常见格式匹配
        if self._common_pattern.match(text):
            return self._create_result(
                text=text,
                ocr_result=ocr_result,
                confidence=0.6,
                rule_description="可能的医保卡号（符合格式）"
            )

        return None


class BankCardDetector(BaseDetector):
    """银行卡号检测器 - 检测16-19位银行卡号"""

    BANK_CARD_PREFIXES = [
        '卡号', '银行卡', '信用卡', ' debit', 'credit',
        '卡号:', '银行卡:', '信用卡:', '卡号：', '银行卡：', '信用卡：',
    ]

    def __init__(self):
        super().__init__(SensitiveType.BANK_CARD)
        # 银行卡号正则：16-19位数字，可带分隔符
        self._pattern = re.compile(
            r'\b(\d{4}[\s\-]?\d{4}[\s\-]?\d{4}[\s\-]?\d{4,7})\b'
        )
        # 纯数字格式（16-19位）
        self._number_pattern = re.compile(r'^\d{16,19}$')
        # 带前缀的银行卡格式
        self._prefix_pattern = re.compile(
            r'(?:卡号|银行卡|信用卡)[:：]?\s*(\d{4}[\s\-]?\d{4}[\s\-]?\d{4}[\s\-]?\d{4,7})',
            re.IGNORECASE
        )

    def _luhn_check(self, card_number: str) -> bool:
        """Luhn算法校验银行卡号"""
        digits = [int(d) for d in card_number if d.isdigit()]
        checksum = 0
        for i, digit in enumerate(reversed(digits)):
            if i % 2 == 1:
                digit *= 2
                if digit > 9:
                    digit -= 9
            checksum += digit
        return checksum % 10 == 0

    def detect(self, ocr_result: OCRResult) -> Optional[SensitiveInfoResult]:
        """检测银行卡号"""
        text = ocr_result.text.strip().replace(' ', '').replace('-', '')

        # 匹配带前缀的格式
        prefix_match = self._prefix_pattern.search(ocr_result.text)
        if prefix_match:
            card_number = prefix_match.group(1).replace(' ', '').replace('-', '')
            if self._number_pattern.match(card_number):
                luhn_valid = self._luhn_check(card_number)
                return self._create_result(
                    text=card_number,
                    ocr_result=ocr_result,
                    confidence=0.95 if luhn_valid else 0.75,
                    rule_description=f"通过卡号前缀识别（Luhn校验{'通过' if luhn_valid else '未通过'}）"
                )

        # 严格16-19位数字匹配
        if self._number_pattern.match(text):
            luhn_valid = self._luhn_check(text)
            return self._create_result(
                text=text,
                ocr_result=ocr_result,
                confidence=0.9 if luhn_valid else 0.7,
                rule_description=f"银行卡号格式匹配（Luhn校验{'通过' if luhn_valid else '未通过'}）"
            )

        # 宽松匹配（带分隔符）
        loose_match = self._pattern.search(ocr_result.text)
        if loose_match:
            card_number = loose_match.group(1).replace(' ', '').replace('-', '')
            if self._number_pattern.match(card_number):
                luhn_valid = self._luhn_check(card_number)
                return self._create_result(
                    text=card_number,
                    ocr_result=ocr_result,
                    confidence=0.85 if luhn_valid else 0.65,
                    rule_description="银行卡号宽松匹配（Luhn校验未通过）" if not luhn_valid else "银行卡号宽松匹配"
                )

        return None


class EmailDetector(BaseDetector):
    """邮箱地址检测器"""

    EMAIL_PATTERN = re.compile(
        r'[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}'
    )

    EMAIL_PREFIXES = [
        '邮箱', '电子邮件', 'E-mail', 'email', '邮箱地址', '邮件地址',
        '邮箱:', '电子邮件:', 'E-mail:', 'email:', '邮箱地址：', '邮件地址：',
    ]

    def __init__(self):
        super().__init__(SensitiveType.EMAIL)
        self._prefix_pattern = re.compile(
            r'(?:邮箱|电子邮件|E-mail|email|邮箱地址|邮件地址)[:：]?\s*([a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,})',
            re.IGNORECASE
        )

    def detect(self, ocr_result: OCRResult) -> Optional[SensitiveInfoResult]:
        """检测邮箱地址"""
        text = ocr_result.text.strip()

        # 匹配带前缀的格式
        prefix_match = self._prefix_pattern.search(text)
        if prefix_match:
            email = prefix_match.group(1).strip()
            return self._create_result(
                text=email,
                ocr_result=ocr_result,
                confidence=0.95,
                rule_description="通过邮箱前缀识别"
            )

        # 标准邮箱格式匹配
        match = self.EMAIL_PATTERN.search(text)
        if match:
            email = match.group(0)
            # 检查是否是医院/医疗相关邮箱（更高敏感度）
            hospital_keywords = ['hospital', 'medical', 'health', 'cn', 'com']
            is_medical = any(kw in email.lower() for kw in hospital_keywords)
            confidence = 0.85 if is_medical else 0.75
            return self._create_result(
                text=email,
                ocr_result=ocr_result,
                confidence=confidence,
                rule_description=f"邮箱格式匹配{'（医疗相关）' if is_medical else ''}"
            )

        return None


class BirthdayDetector(BaseDetector):
    """出生日期检测器"""

    BIRTHDAY_PREFIXES = [
        '出生日期', '生日', '出生年月', '出生', '生于', '出生于',
        '出生日期:', '生日:', '出生年月:', '出生：', '生于：', '出生于：',
    ]

    def __init__(self):
        super().__init__(SensitiveType.BIRTHDAY)
        # 出生日期格式：YYYY-MM-DD, YYYY/MM/DD, YYYYMMDD, YYYY年
        self._pattern = re.compile(
            r'(?:出生日期|生日|出生年月|出生|生于|出生于)[:：]?\s*'
            r'(\d{4}[\-\/]\d{1,2}[\-\/]\d{1,2}|\d{8}|\d{4}年)',
            re.IGNORECASE
        )
        # 独立日期格式（年月日）
        self._date_pattern = re.compile(
            r'\d{4}[\-\/]\d{1,2}[\-\/]\d{1,2}|\d{8}'
        )
        # 年龄表示（如 25岁）
        self._age_pattern = re.compile(r'\d{1,3}\s*岁')

    def detect(self, ocr_result: OCRResult) -> Optional[SensitiveInfoResult]:
        """检测出生日期"""
        text = ocr_result.text.strip()

        # 匹配带前缀的格式
        match = self._pattern.search(text)
        if match:
            date_str = match.group(1)
            return self._create_result(
                text=date_str,
                ocr_result=ocr_result,
                confidence=0.9,
                rule_description="通过出生日期前缀识别"
            )

        # 检查年龄表示
        age_match = self._age_pattern.search(text)
        if age_match:
            return self._create_result(
                text=age_match.group(0),
                ocr_result=ocr_result,
                confidence=0.6,
                rule_description="年龄表示（需结合上下文确认为出生日期）"
            )

        # 独立日期格式（需要是合理的出生日期范围）
        date_match = self._date_pattern.search(text)
        if date_match:
            date_str = date_match.group(0)
            # 验证年份范围（1900-当前年份）
            year_match = re.search(r'\d{4}', date_str)
            if year_match:
                year = int(year_match.group(0))
                if 1900 <= year <= 2025:
                    return self._create_result(
                        text=date_str,
                        ocr_result=ocr_result,
                        confidence=0.5,
                        rule_description=f"可能的出生日期（年份{year}）"
                    )

        return None


class FamilyContactDetector(BaseDetector):
    """家属联系信息检测器"""

    FAMILY_KEYWORDS = [
        '家属', '联系人', '紧急联系人', '家属姓名', '家属电话', '家属手机',
        '联系人姓名', '联系人电话', '联系人手机', '家属关系', '与患者关系',
        '关系',
    ]

    FAMILY_RELATIONS = [
        '父亲', '母亲', '丈夫', '妻子', '儿子', '女儿', '兄弟', '姐妹',
        '祖父', '祖母', '外祖父', '外祖母', '岳父', '岳母', '公公', '婆婆',
        '叔叔', '阿姨', '伯父', '伯母', '表哥', '表姐', '堂兄', '堂妹',
        '甥', '甥女', '侄子', '侄女', '其他',
    ]

    def __init__(self):
        super().__init__(SensitiveType.FAMILY_CONTACT)
        # 家属联系信息格式
        self._pattern = re.compile(
            r'(?:家属|联系人|紧急联系人|家属姓名|联系人姓名)[:：]?\s*'
            r'([\u4e00-\u9fa5]{2,4}(?:\s*[\u4e00-\u9fa5]{1,4})?)\s*,?\s*'
            r'(?:电话|手机)[:：]?\s*(\d{11})',
            re.IGNORECASE
        )
        # 关系格式
        self._relation_pattern = re.compile(
            r'(?:关系|与患者关系|家属关系)[:：]?\s*([\u4e00-\u9fa5]{2,4})',
            re.IGNORECASE
        )
        # 简化的关系格式（用于短文本）
        self._simple_relation_pattern = re.compile(
            r'^(?:关系|与患者关系|家属关系)[:：]?\s*([\u4e00-\u9fa5]{2,4})$',
            re.IGNORECASE
        )

    def detect(self, ocr_result: OCRResult) -> Optional[SensitiveInfoResult]:
        """检测家属联系信息"""
        text = ocr_result.text.strip()

        # 匹配完整的家属联系信息（姓名+电话）
        match = self._pattern.search(text)
        if match:
            name = match.group(1).strip()
            phone = match.group(2).strip()
            return self._create_result(
                text=f"{name} {phone}",
                ocr_result=ocr_result,
                confidence=0.9,
                rule_description="完整的家属联系信息（姓名+电话）"
            )

        # 检查是否包含家属关键词
        keyword_count = sum(1 for kw in self.FAMILY_KEYWORDS if kw in text)
        if keyword_count >= 1:
            # 检查是否包含关系词
            relation_match = self._relation_pattern.search(text)
            if relation_match:
                relation = relation_match.group(1).strip()
                return self._create_result(
                    text=text[:50],  # 截取前50字符
                    ocr_result=ocr_result,
                    confidence=0.8,
                    rule_description=f"家属信息（包含关系：{relation}）"
                )

            # 简化关系格式匹配（用于短文本如"关系：父亲"）
            simple_match = self._simple_relation_pattern.search(text)
            if simple_match:
                relation = simple_match.group(1).strip()
                return self._create_result(
                    text=text,
                    ocr_result=ocr_result,
                    confidence=0.8,
                    rule_description=f"家属关系：{relation}"
                )

            # 检查是否包含常见家属称谓
            for relation in self.FAMILY_RELATIONS:
                if relation in text:
                    return self._create_result(
                        text=text[:50],
                        ocr_result=ocr_result,
                        confidence=0.75,
                        rule_description=f"可能的家属信息（包含关系词：{relation}）"
                    )

            # 只有家属关键词的情况
            return self._create_result(
                text=text[:50],
                ocr_result=ocr_result,
                confidence=0.55,
                rule_description="可能包含家属联系信息"
            )

        return None


class SensitiveDetector:
    """敏感信息检测器主类 - 整合所有检测器"""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config.default_config()
        self._init_detectors()

    def _init_detectors(self):
        """初始化所有检测器"""
        self._detectors: List[BaseDetector] = []

        # 根据配置启用检测器
        if self.config.detection_rules.get("chinese_name", True):
            self._detectors.append(ChineseNameDetector())

        if self.config.detection_rules.get("phone_number", True):
            self._detectors.append(PhoneNumberDetector())

        if self.config.detection_rules.get("id_card", True):
            self._detectors.append(IDCardDetector())

        if self.config.detection_rules.get("address", True):
            self._detectors.append(AddressDetector())

        if self.config.detection_rules.get("diagnosis", True):
            self._detectors.append(DiagnosisDetector())

        if self.config.detection_rules.get("amount", True):
            self._detectors.append(AmountDetector())

        if self.config.detection_rules.get("hospital_number", True):
            self._detectors.append(HospitalNumberDetector())

        if self.config.detection_rules.get("medical_insurance", True):
            self._detectors.append(MedicalInsuranceDetector())

        if self.config.detection_rules.get("bank_card", True):
            self._detectors.append(BankCardDetector())

        if self.config.detection_rules.get("email", True):
            self._detectors.append(EmailDetector())

        if self.config.detection_rules.get("birthday", True):
            self._detectors.append(BirthdayDetector())

        if self.config.detection_rules.get("family_contact", True):
            self._detectors.append(FamilyContactDetector())

    def detect_all(self, ocr_results: List[OCRResult]) -> List[SensitiveInfoResult]:
        """对所有OCR结果进行敏感信息检测"""
        all_results: List[SensitiveInfoResult] = []

        for ocr_result in ocr_results:
            for detector in self._detectors:
                result = detector.detect(ocr_result)
                if result:
                    # 检查是否重复（同一个文本被多个检测器检测）
                    is_duplicate = any(
                        r.text == result.text and r.sensitive_type == result.sensitive_type
                        for r in all_results
                    )
                    if not is_duplicate:
                        all_results.append(result)

        return all_results

    def detect_single(self, ocr_result: OCRResult) -> List[SensitiveInfoResult]:
        """检测单条OCR结果"""
        results = []
        for detector in self._detectors:
            result = detector.detect(ocr_result)
            if result:
                results.append(result)
        return results

    def get_detector_count(self) -> int:
        """获取已启用的检测器数量"""
        return len(self._detectors)

    def get_enabled_types(self) -> List[SensitiveType]:
        """获取已启用的敏感类型"""
        return [d.sensitive_type for d in self._detectors]


def create_sensitive_detector(config: Optional[Config] = None) -> SensitiveDetector:
    """创建敏感信息检测器的便捷函数"""
    return SensitiveDetector(config)
