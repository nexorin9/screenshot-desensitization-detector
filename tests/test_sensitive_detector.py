"""
敏感信息检测器单元测试
"""

import pytest
from src.sensitive_detector import (
    SensitiveDetector,
    ChineseNameDetector,
    PhoneNumberDetector,
    IDCardDetector,
    AddressDetector,
    DiagnosisDetector,
    AmountDetector,
    HospitalNumberDetector,
    MedicalInsuranceDetector,
    BankCardDetector,
    EmailDetector,
    BirthdayDetector,
    FamilyContactDetector,
    BaseDetector,
    create_sensitive_detector,
)
from src.models import (
    OCRResult,
    SensitiveInfoResult,
    SensitiveType,
    SeverityLevel,
    BoundingBox,
    Config,
)


@pytest.fixture
def sample_bbox():
    """创建示例边界框"""
    return BoundingBox(x1=100, y1=200, x2=200, y2=220)


@pytest.fixture
def sample_ocr_result(sample_bbox):
    """创建示例OCR结果"""
    def _create(text: str, confidence: float = 0.9):
        return OCRResult(
            text=text,
            confidence=confidence,
            bbox=sample_bbox,
            language="chinese"
        )
    return _create


class TestChineseNameDetector:
    """中文姓名检测器测试"""

    def test_detect_common_surname(self, sample_ocr_result):
        detector = ChineseNameDetector()
        result = detector.detect(sample_ocr_result("王伟"))
        assert result is not None
        assert result.sensitive_type == SensitiveType.CHINESE_NAME
        assert result.text == "王伟"
        assert result.confidence > 0.8

    def test_detect_three_char_name(self, sample_ocr_result):
        detector = ChineseNameDetector()
        result = detector.detect(sample_ocr_result("张秀丽"))
        assert result is not None
        assert result.text == "张秀丽"

    def test_detect_four_char_name(self, sample_ocr_result):
        detector = ChineseNameDetector()
        result = detector.detect(sample_ocr_result("欧阳春华"))
        assert result is not None
        assert result.text == "欧阳春华"

    def test_detect_reject_single_char(self, sample_ocr_result):
        detector = ChineseNameDetector()
        result = detector.detect(sample_ocr_result("王"))
        assert result is None

    def test_detect_reject_too_long(self, sample_ocr_result):
        detector = ChineseNameDetector()
        result = detector.detect(sample_ocr_result("张秀丽秀气"))
        assert result is None

    def test_detect_reject_with_numbers(self, sample_ocr_result):
        detector = ChineseNameDetector()
        result = detector.detect(sample_ocr_result("王伟123"))
        assert result is None

    def test_detect_reject_english(self, sample_ocr_result):
        detector = ChineseNameDetector()
        result = detector.detect(sample_ocr_result("Wang Wei"))
        assert result is None


class TestPhoneNumberDetector:
    """手机号检测器测试"""

    def test_detect_standard_phone(self, sample_ocr_result):
        detector = PhoneNumberDetector()
        result = detector.detect(sample_ocr_result("13812345678"))
        assert result is not None
        assert result.sensitive_type == SensitiveType.PHONE_NUMBER
        assert result.text == "13812345678"
        assert result.confidence > 0.9

    def test_detect_phone_with_dashes(self, sample_ocr_result):
        detector = PhoneNumberDetector()
        result = detector.detect(sample_ocr_result("138-1234-5678"))
        assert result is not None
        assert result.text == "13812345678"

    def test_detect_phone_with_spaces(self, sample_ocr_result):
        detector = PhoneNumberDetector()
        result = detector.detect(sample_ocr_result("138 1234 5678"))
        assert result is not None
        assert result.text == "13812345678"

    def test_detect_phone_unicom(self, sample_ocr_result):
        detector = PhoneNumberDetector()
        result = detector.detect(sample_ocr_result("18612345678"))
        assert result is not None

    def test_detect_phone_invalid_length(self, sample_ocr_result):
        detector = PhoneNumberDetector()
        result = detector.detect(sample_ocr_result("138123456"))
        assert result is None

    def test_detect_phone_invalid_prefix(self, sample_ocr_result):
        detector = PhoneNumberDetector()
        result = detector.detect(sample_ocr_result("12812345678"))
        assert result is None


class TestIDCardDetector:
    """身份证号检测器测试"""

    def test_detect_valid_id_card(self, sample_ocr_result):
        detector = IDCardDetector()
        # 110101199001011234 是一个有效的身份证格式（校验位X）
        result = detector.detect(sample_ocr_result("110101199001011234"))
        assert result is not None
        assert result.sensitive_type == SensitiveType.ID_CARD
        assert result.text == "110101199001011234"

    def test_detect_id_card_with_x(self, sample_ocr_result):
        detector = IDCardDetector()
        # 11010119900101123X 是有效身份证格式
        result = detector.detect(sample_ocr_result("11010119900101123X"))
        assert result is not None
        assert result.text == "11010119900101123X"

    def test_detect_id_card_lowercase_x(self, sample_ocr_result):
        detector = IDCardDetector()
        result = detector.detect(sample_ocr_result("11010119900101123x"))
        assert result is not None
        assert result.text == "11010119900101123X"

    def test_detect_invalid_length(self, sample_ocr_result):
        detector = IDCardDetector()
        result = detector.detect(sample_ocr_result("11010119900101123"))
        assert result is None

    def test_detect_invalid_format(self, sample_ocr_result):
        detector = IDCardDetector()
        result = detector.detect(sample_ocr_result("123456789012345678"))
        assert result is None


class TestAddressDetector:
    """地址检测器测试"""

    def test_detect_address_with_prefix(self, sample_ocr_result):
        detector = AddressDetector()
        result = detector.detect(sample_ocr_result("住址：北京市朝阳区建国路88号"))
        assert result is not None
        assert result.sensitive_type == SensitiveType.ADDRESS

    def test_detect_address_simple(self, sample_ocr_result):
        detector = AddressDetector()
        result = detector.detect(sample_ocr_result("北京市朝阳区建国路88号1号楼2单元301室"))
        assert result is not None

    def test_detect_reject_short_text(self, sample_ocr_result):
        detector = AddressDetector()
        result = detector.detect(sample_ocr_result("北京"))
        assert result is None


class TestDiagnosisDetector:
    """诊断信息检测器测试"""

    def test_detect_diagnosis_with_prefix(self, sample_ocr_result):
        detector = DiagnosisDetector()
        result = detector.detect(sample_ocr_result("诊断：冠心病、高血压"))
        assert result is not None
        assert result.sensitive_type == SensitiveType.DIAGNOSIS

    def test_detect_diagnosis_suffer_from(self, sample_ocr_result):
        detector = DiagnosisDetector()
        result = detector.detect(sample_ocr_result("患有糖尿病十年"))
        assert result is not None

    def test_detect_diagnosis_common_terms(self, sample_ocr_result):
        detector = DiagnosisDetector()
        # "患有" is a keyword, but "有" alone is not
        result = detector.detect(sample_ocr_result("该患者患有高血压和糖尿病"))
        assert result is not None
        assert result.sensitive_type == SensitiveType.DIAGNOSIS


class TestAmountDetector:
    """费用金额检测器测试"""

    def test_detect_amount_with_yuan_symbol(self, sample_ocr_result):
        detector = AmountDetector()
        result = detector.detect(sample_ocr_result("¥1234.56"))
        assert result is not None
        assert result.sensitive_type == SensitiveType.AMOUNT
        assert "1234" in result.text

    def test_detect_amount_with_rmb_symbol(self, sample_ocr_result):
        detector = AmountDetector()
        result = detector.detect(sample_ocr_result("￥8888.00"))
        assert result is not None

    def test_detect_amount_with_unit(self, sample_ocr_result):
        detector = AmountDetector()
        result = detector.detect(sample_ocr_result("1500.50元"))
        assert result is not None

    def test_detect_reject_amount_like_number(self, sample_ocr_result):
        # 排除日期格式
        detector = AmountDetector()
        result = detector.detect(sample_ocr_result("2024年5月"))
        assert result is None


class TestHospitalNumberDetector:
    """住院号/门诊号检测器测试"""

    def test_detect_hospital_number_with_prefix(self, sample_ocr_result):
        detector = HospitalNumberDetector()
        result = detector.detect(sample_ocr_result("住院号：2024001234"))
        assert result is not None
        assert result.sensitive_type == SensitiveType.HOSPITAL_NUMBER
        assert "2024001234" in result.text

    def test_detect_clinic_number(self, sample_ocr_result):
        detector = HospitalNumberDetector()
        result = detector.detect(sample_ocr_result("门诊号:2024035678"))
        assert result is not None

    def test_detect_pure_number(self, sample_ocr_result):
        detector = HospitalNumberDetector()
        result = detector.detect(sample_ocr_result("2024001234"))
        assert result is not None
        assert result.confidence < 0.8  # 纯数字置信度较低


class TestMedicalInsuranceDetector:
    """医保卡号检测器测试"""

    def test_detect_with_prefix(self, sample_ocr_result):
        detector = MedicalInsuranceDetector()
        result = detector.detect(sample_ocr_result("医保号：1134567890123456"))
        assert result is not None
        assert result.sensitive_type == SensitiveType.MEDICAL_INSURANCE

    def test_detect_uppercase(self, sample_ocr_result):
        detector = MedicalInsuranceDetector()
        result = detector.detect(sample_ocr_result("SOCIAL1234567890"))
        assert result is not None


class TestBankCardDetector:
    """银行卡号检测器测试"""

    def test_detect_16_digit_card(self, sample_ocr_result):
        detector = BankCardDetector()
        # 16位有效银行卡（Luhn算法验证）
        result = detector.detect(sample_ocr_result("6234567890123456"))
        assert result is not None
        assert result.sensitive_type == SensitiveType.BANK_CARD

    def test_detect_19_digit_card(self, sample_ocr_result):
        detector = BankCardDetector()
        # 19位银行卡
        result = detector.detect(sample_ocr_result("6217991234567890123"))
        assert result is not None

    def test_detect_card_with_prefix(self, sample_ocr_result):
        detector = BankCardDetector()
        result = detector.detect(sample_ocr_result("卡号：6222021234567890123"))
        assert result is not None

    def test_detect_card_with_spaces(self, sample_ocr_result):
        detector = BankCardDetector()
        result = detector.detect(sample_ocr_result("6222 0212 3456 7890 123"))
        assert result is not None

    def test_detect_card_with_dashes(self, sample_ocr_result):
        detector = BankCardDetector()
        result = detector.detect(sample_ocr_result("6222-0212-3456-7890"))
        assert result is not None

    def test_detect_reject_short_number(self, sample_ocr_result):
        detector = BankCardDetector()
        result = detector.detect(sample_ocr_result("123456789012"))
        assert result is None


class TestEmailDetector:
    """邮箱地址检测器测试"""

    def test_detect_email_with_prefix(self, sample_ocr_result):
        detector = EmailDetector()
        result = detector.detect(sample_ocr_result("邮箱：patient@example.com"))
        assert result is not None
        assert result.sensitive_type == SensitiveType.EMAIL
        assert "example.com" in result.text

    def test_detect_email_standard(self, sample_ocr_result):
        detector = EmailDetector()
        result = detector.detect(sample_ocr_result("contact@hospital.com.cn"))
        assert result is not None
        assert "@" in result.text

    def test_detect_email_gmail(self, sample_ocr_result):
        detector = EmailDetector()
        result = detector.detect(sample_ocr_result("user123@gmail.com"))
        assert result is not None

    def test_detect_email_medical_related(self, sample_ocr_result):
        detector = EmailDetector()
        # 医疗相关邮箱应该有更高置信度
        result = detector.detect(sample_ocr_result("info@medical.org"))
        assert result is not None
        assert result.confidence >= 0.75

    def test_detect_reject_invalid_email(self, sample_ocr_result):
        detector = EmailDetector()
        result = detector.detect(sample_ocr_result("invalid-email"))
        assert result is None


class TestBirthdayDetector:
    """出生日期检测器测试"""

    def test_detect_birthday_with_prefix(self, sample_ocr_result):
        detector = BirthdayDetector()
        result = detector.detect(sample_ocr_result("出生日期：1990-05-15"))
        assert result is not None
        assert result.sensitive_type == SensitiveType.BIRTHDAY
        assert "1990" in result.text

    def test_detect_birthday_slash_format(self, sample_ocr_result):
        detector = BirthdayDetector()
        result = detector.detect(sample_ocr_result("生日：1990/05/15"))
        assert result is not None

    def test_detect_birthday_compact_format(self, sample_ocr_result):
        detector = BirthdayDetector()
        result = detector.detect(sample_ocr_result("19900515"))
        assert result is not None

    def test_detect_age_format(self, sample_ocr_result):
        detector = BirthdayDetector()
        result = detector.detect(sample_ocr_result("35岁"))
        assert result is not None
        assert "岁" in result.text

    def test_detect_birthday_year_only(self, sample_ocr_result):
        detector = BirthdayDetector()
        result = detector.detect(sample_ocr_result("出生于1985年"))
        assert result is not None

    def test_detect_reject_future_year(self, sample_ocr_result):
        detector = BirthdayDetector()
        result = detector.detect(sample_ocr_result("2050-01-01"))
        assert result is None


class TestFamilyContactDetector:
    """家属联系信息检测器测试"""

    def test_detect_family_with_phone(self, sample_ocr_result):
        detector = FamilyContactDetector()
        result = detector.detect(sample_ocr_result("家属：王明，电话：13912345678"))
        assert result is not None
        assert result.sensitive_type == SensitiveType.FAMILY_CONTACT

    def test_detect_contact_person(self, sample_ocr_result):
        detector = FamilyContactDetector()
        result = detector.detect(sample_ocr_result("联系人：李华，手机：18612345678"))
        assert result is not None

    def test_detect_emergency_contact(self, sample_ocr_result):
        detector = FamilyContactDetector()
        result = detector.detect(sample_ocr_result("紧急联系人：张三 13812345678"))
        assert result is not None

    def test_detect_family_relation(self, sample_ocr_result):
        detector = FamilyContactDetector()
        result = detector.detect(sample_ocr_result("关系：父亲"))
        assert result is not None

    def test_detect_family_keyword_only(self, sample_ocr_result):
        detector = FamilyContactDetector()
        result = detector.detect(sample_ocr_result("家属联系方式"))
        assert result is not None
        assert result.confidence < 0.7

    def test_detect_reject_no_family_keyword(self, sample_ocr_result):
        detector = FamilyContactDetector()
        result = detector.detect(sample_ocr_result("这是一段普通文本"))
        assert result is None


class TestSensitiveDetector:
    """敏感信息检测器主类测试"""

    def test_detector_initialization(self):
        detector = SensitiveDetector()
        assert detector.get_detector_count() >= 12

    def test_detect_all_empty(self):
        detector = SensitiveDetector()
        results = detector.detect_all([])
        assert len(results) == 0

    def test_detect_all_multiple_types(self, sample_ocr_result):
        detector = SensitiveDetector()
        ocr_results = [
            sample_ocr_result("王伟"),
            sample_ocr_result("13812345678"),
            sample_ocr_result("110101199001011234"),
        ]
        results = detector.detect_all(ocr_results)
        assert len(results) >= 3

        types_found = {r.sensitive_type for r in results}
        assert SensitiveType.CHINESE_NAME in types_found
        assert SensitiveType.PHONE_NUMBER in types_found
        assert SensitiveType.ID_CARD in types_found

    def test_detect_all_no_duplicates(self, sample_ocr_result):
        detector = SensitiveDetector()
        ocr_results = [
            sample_ocr_result("王伟"),
            sample_ocr_result("王伟"),  # 重复
        ]
        results = detector.detect_all(ocr_results)
        chinese_name_count = sum(
            1 for r in results if r.sensitive_type == SensitiveType.CHINESE_NAME
        )
        assert chinese_name_count == 1

    def test_detect_single(self, sample_ocr_result):
        detector = SensitiveDetector()
        result = detector.detect_single(sample_ocr_result("13812345678"))
        assert len(result) >= 1
        assert result[0].sensitive_type == SensitiveType.PHONE_NUMBER

    def test_custom_config(self):
        config = Config.default_config()
        config.detection_rules["chinese_name"] = False
        detector = SensitiveDetector(config)
        assert SensitiveType.CHINESE_NAME not in detector.get_enabled_types()

    def test_create_sensitive_detector_function(self):
        detector = create_sensitive_detector()
        assert isinstance(detector, SensitiveDetector)


class TestSeverityAndSuggestions:
    """严重度和建议测试"""

    def test_id_card_is_critical(self, sample_ocr_result):
        detector = IDCardDetector()
        result = detector.detect(sample_ocr_result("110101199001011234"))
        assert result is not None
        assert result.severity == SeverityLevel.CRITICAL

    def test_phone_is_warning(self, sample_ocr_result):
        detector = PhoneNumberDetector()
        result = detector.detect(sample_ocr_result("13812345678"))
        assert result is not None
        assert result.severity == SeverityLevel.WARNING

    def test_all_results_have_suggestions(self, sample_ocr_result):
        detector = SensitiveDetector()
        ocr_results = [
            sample_ocr_result("王伟"),
            sample_ocr_result("13812345678"),
            sample_ocr_result("110101199001011234"),
        ]
        results = detector.detect_all(ocr_results)
        for result in results:
            assert result.suggestion, f"Missing suggestion for {result.sensitive_type}"
