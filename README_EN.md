# Screenshot Sensitive Information Auto-Desensitization Detector

## Project Overview

A desensitization detector for sensitive information in screenshots before compliance inspections. Input hospital system screenshots, automatically identify and label sensitive information (patient names, phone numbers, ID numbers, billing data, diagnoses, etc.), and output desensitization scores and improvement suggestion reports. Designed for the Information Technology Department, Medical Affairs Office, and Infection Control Department.

## Features

- **OCR Text Recognition**: Chinese/English/numeric mixed recognition based on PaddleOCR
- **Sensitive Information Detection**: Supports detection of names, phone numbers, ID numbers, addresses, diagnoses, billing amounts, admission numbers, medical insurance numbers, and more
- **Smart Scoring**: Generates 0-100 desensitization scores with severity ratings based on detection results
- **Visual Reports**: HTML reports with annotated images, issue lists, and statistical charts
- **Batch Processing**: Supports batch analysis of multiple screenshots
- **CLI Interface**: Interactive command-line interface for easy workflow integration

## Tech Stack

- Python 3.8+
- PaddleOCR (OCR engine)
- OpenCV (image processing)
- Jinja2 (report templating)
- Rich (CLI interface)
- pytest (unit testing)

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Single Image Analysis

```bash
python -m src.main analyze-single path/to/screenshot.png
```

### Batch Analysis

```bash
python -m src.main analyze-batch path/to/screenshots/
```

### View Report

```bash
python -m src.main show-report output/report.html
```

## Configuration

Edit `config.yaml` to customize sensitive information detection rules and scoring weights.

### Sensitive Type Weight Configuration

```yaml
sensitive_types:
  chinese_name:
    enabled: true
    weight: 8
    description: "Chinese name 2-4 characters"
  phone_number:
    enabled: true
    weight: 10
    description: "11-digit phone number"
  id_card:
    enabled: true
    weight: 15
    description: "18-digit ID card number"
  bank_card:
    enabled: true
    weight: 12
    description: "Bank card number"
  email:
    enabled: true
    weight: 6
    description: "Email address"
  birthday:
    enabled: true
    weight: 5
    description: "Date of birth"
  address:
    enabled: true
    weight: 6
    description: "Address information"
  diagnosis:
    enabled: true
    weight: 8
    description: "Diagnosis keywords"
  amount:
    enabled: true
    weight: 5
    description: "Billing amount"
  hospital_number:
    enabled: true
    weight: 7
    description: "Admission/Outpatient number"
  medical_insurance:
    enabled: true
    weight: 9
    description: "Medical insurance card number"
  family_contact:
    enabled: true
    weight: 6
    description: "Family contact information"
```

### Scoring Threshold Configuration

```yaml
scoring:
  thresholds:
    critical: 0-30
    warning: 31-60
    info: 61-100
```

### OCR Engine Configuration

```yaml
ocr:
  lang: ch
  use_angle_cls: true
  use_gpu: false
  use_cache: true
  max_workers: 4
```

### Report Generation Configuration

```yaml
report:
  output_format: html
  include_annotated_image: true
  include_statistics: true
  include_suggestions: true
  theme: light
```

## Output Description

After analysis, the following files are generated:

- `annotated.png`: Original screenshot with sensitive information annotated
- `report.html`: Visual HTML report
- `report.json`: Structured JSON results

## Project Structure

```
screenshot-desensitization-detector/
├── src/
│   ├── main.py              # Main entry
│   ├── cli.py               # CLI interface
│   ├── config.py            # Configuration management
│   ├── models.py            # Data models
│   ├── image_preprocessor.py # Image preprocessing
│   ├── ocr_engine.py        # OCR engine
│   ├── sensitive_detector.py # Sensitive information detection
│   ├── coordinate_mapper.py  # Coordinate mapping
│   ├── scoring_engine.py     # Scoring engine
│   └── report_generator.py  # Report generation
├── data/
│   └── sample_screenshots/   # Sample screenshots
├── tests/                   # Unit tests
├── templates/
│   └── report_template.html # Report template
├── .gitignore
├── requirements.txt
└── README.md
```

## Sensitive Information Types

| Type | Description | Severity |
|------|-------------|----------|
| Name | Chinese name 2-4 characters | High |
| Phone Number | 11 digits | High |
| ID Number | 18-digit ID card | Critical |
| Address | Province/City/District/Street/Building | Medium |
| Diagnosis | Diagnosis-related keywords | High |
| Billing Amount | Amount data (¥ symbol) | Medium |
| Admission Number | Admission/Outpatient serial number | Medium |
| Medical Insurance | Medical insurance card number | High |

## Scoring Standards

- **90-100**: Excellent, virtually no sensitive information leakage
- **70-89**: Good, minor sensitive information present
- **50-69**: Warning, multiple sensitive information found
- **Below 50**: Critical, requires immediate correction

## Applicable Scenarios

- Internal self-inspection before compliance inspections
- Information security checks by Infection Control, Medical Affairs
- Screenshot release approval workflow for IT Department
- Teaching material desensitization review

## FAQ

### Q1: What environment does the tool depend on?
- Python 3.8+
- Runs on Windows/Linux/macOS
- OCR engine supports CPU and GPU modes (GPU requires CUDA)

### Q2: How to handle slow PaddleOCR downloads?
- Chinese users: use Tsinghua mirror: `pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple`
- Or install paddlepaddle first: `pip install paddlepaddle -i https://pypi.tuna.tsinghua.edu.cn/simple`

### Q3: Is detection 100% accurate?
- 100% accuracy is not guaranteed; this tool is for auxiliary inspection only
- Detection results are affected by screenshot quality, font size, text clarity, etc.
- Manual review is recommended, especially for high-risk sensitive information (ID cards, bank cards, etc.)
- Detection can be optimized by adjusting weights and thresholds in `config.yaml`

### Q4: What image formats are supported?
- Supports PNG, JPG, BMP and other common image formats
- Clear screenshots recommended; avoid heavy compression causing text blur

### Q5: How to handle batch screenshot analysis?
```bash
# Batch analyze entire directory
python -m src.main analyze-batch ./screenshots/ --output ./output/

# Specify output format
python -m src.main analyze-batch ./screenshots/ --format json

# Supports html/json/csv three formats
```

### Q6: How to customize sensitive information detection rules?
- Edit the `sensitive_types` section in `config.yaml`
- Enable/disable specific detectors
- Adjust weights for different types of sensitive information
- Higher weights mean greater impact on the score

### Q7: How is the scoring standard calculated?
- Score is based on detected sensitive information types, quantity, and weights
- Different severities have different deductions (ID card > Bank card > Phone number > Name > Address, etc.)
- Multiple occurrences of the same type have a cumulative effect
- Final score range: 0-100

### Q8: What does the heatmap in the report mean?
- Heatmap shows the distribution density of sensitive information in the screenshot
- Darker colors (more red) indicate higher concentration of sensitive information in that area
- Helps quickly locate high-risk areas

### Q9: How to integrate the tool into existing workflows?
- CLI mode: can be called directly in scripts
- JSON output: easy integration with existing systems
- Batch processing: supports scheduled tasks and automation

### Q10: How to provide feedback when encountering issues?
- Submit Issues on GitHub
- Please provide sample screenshots (desensitized), error logs, and operation steps

## Notes

- This tool is for auxiliary inspection only; final judgment requires manual review
- Detection results are affected by screenshot quality, font size, and other factors
- Adjust sensitive type weights according to actual hospital situations