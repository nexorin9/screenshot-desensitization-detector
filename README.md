# 截图敏感信息自动脱敏检测器

## 项目概述

飞行检查前截图敏感信息自动脱敏检测器：输入医院系统截图，自动识别并标注敏感信息（患者姓名、手机号、身份证号、费用数据、诊断等），输出脱敏评分和改进建议报告。对口信息科、医务处、院感科。

## 功能特性

- **OCR 文字识别**：基于 PaddleOCR 的中文/英文/数字混合识别
- **敏感信息检测**：支持姓名、手机号、身份证号、地址、诊断、费用、住院号、医保卡号等检测
- **智能评分**：基于检测结果生成 0-100 分脱敏评分及严重度评级
- **可视化报告**：生成 HTML 报告，包含标注图片、问题清单、统计图表
- **批量处理**：支持多张截图批量分析
- **CLI 界面**：交互式命令行界面，易于集成到工作流

## 技术栈

- Python 3.8+
- PaddleOCR（OCR 引擎）
- OpenCV（图像处理）
- Jinja2（报告模板）
- Rich（CLI 界面）
- pytest（单元测试）

## 安装

```bash
pip install -r requirements.txt
```

## 快速开始

### 单图分析

```bash
python -m src.main analyze-single path/to/screenshot.png
```

### 批量分析

```bash
python -m src.main analyze-batch path/to/screenshots/
```

### 查看报告

```bash
python -m src.main show-report output/report.html
```

## 配置

编辑 `config.yaml` 自定义敏感信息检测规则和评分权重。

### 敏感类型权重配置

```yaml
sensitive_types:
  chinese_name:
    enabled: true
    weight: 8
    description: "中文姓名 2-4 字"
  phone_number:
    enabled: true
    weight: 10
    description: "11 位手机号"
  id_card:
    enabled: true
    weight: 15
    description: "18 位身份证号"
  bank_card:
    enabled: true
    weight: 12
    description: "银行卡号"
  email:
    enabled: true
    weight: 6
    description: "邮箱地址"
  birthday:
    enabled: true
    weight: 5
    description: "出生日期"
  address:
    enabled: true
    weight: 6
    description: "地址信息"
  diagnosis:
    enabled: true
    weight: 8
    description: "诊断关键词"
  amount:
    enabled: true
    weight: 5
    description: "费用金额"
  hospital_number:
    enabled: true
    weight: 7
    description: "住院号/门诊号"
  medical_insurance:
    enabled: true
    weight: 9
    description: "医保卡号"
  family_contact:
    enabled: true
    weight: 6
    description: "家属联系信息"
```

### 评分阈值配置

```yaml
scoring:
  thresholds:
    critical: 0-30
    warning: 31-60
    info: 61-100
```

### OCR 引擎配置

```yaml
ocr:
  lang: ch
  use_angle_cls: true
  use_gpu: false
  use_cache: true
  max_workers: 4
```

### 报告生成配置

```yaml
report:
  output_format: html
  include_annotated_image: true
  include_statistics: true
  include_suggestions: true
  theme: light
```

## 输出说明

分析完成后，生成以下文件：

- `annotated.png`：标注了敏感信息的原始截图
- `report.html`：可视化 HTML 报告
- `report.json`：结构化 JSON 结果

## 项目结构

```
screenshot-desensitization-detector/
├── src/
│   ├── main.py              # 主入口
│   ├── cli.py               # CLI 界面
│   ├── config.py            # 配置管理
│   ├── models.py            # 数据模型
│   ├── image_preprocessor.py # 图像预处理
│   ├── ocr_engine.py        # OCR 引擎
│   ├── sensitive_detector.py # 敏感信息检测
│   ├── coordinate_mapper.py  # 坐标映射
│   ├── scoring_engine.py     # 评分引擎
│   └── report_generator.py  # 报告生成
├── data/
│   └── sample_screenshots/   # 示例截图
├── tests/                   # 单元测试
├── templates/
│   └── report_template.html # 报告模板
├── .gitignore
├── requirements.txt
└── README.md
```

## 敏感信息类型

| 类型 | 说明 | 权重 |
|------|------|------|
| 姓名 | 中文姓名 2-4 字 | 高 |
| 手机号 | 11 位数字 | 高 |
| 身份证号 | 18 位身份证 | 严重 |
| 地址 | 含省市区街道门牌 | 中 |
| 诊断 | 诊断相关关键词 | 高 |
| 费用 | 金额数据（¥符号） | 中 |
| 住院号 | 住院/门诊流水号 | 中 |
| 医保卡号 | 医保卡号 | 高 |

## 评分标准

- **90-100 分**：优秀，几乎无敏感信息泄露
- **70-89 分**：良好，少量敏感信息
- **50-69 分**：警告，多处敏感信息
- **50 分以下**：严重，需要立即整改

## 适用场景

- 飞行检查前内部自查
- 院感科、医务处信息安全检查
- 信息科截图发布审批流程
- 教学材料脱敏审核

## 常见问题 FAQ

### Q1: 工具依赖哪些环境？
- Python 3.8+
- Windows/Linux/macOS 均可运行
- OCR 引擎支持 CPU 和 GPU 模式（GPU 需要 CUDA 环境）

### Q2: 如何处理 PaddleOCR 下载慢的问题？
- 国内用户建议使用清华镜像源：`pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple`
- 或先安装 paddlepaddle：`pip install paddlepaddle -i https://pypi.tuna.tsinghua.edu.cn/simple`

### Q3: 检测结果是否 100% 准确？
- 不保证 100% 准确，本工具仅作为辅助检查手段
- 检测结果受截图质量、字体大小、文字清晰度等因素影响
- 建议结合人工复核，特别是高风险敏感信息（身份证、银行卡等）
- 可通过调整 `config.yaml` 中的权重和阈值来优化检测效果

### Q4: 支持哪些图片格式？
- 支持 PNG、JPG、BMP 等常见图片格式
- 建议使用清晰的截图，避免过度压缩导致文字模糊

### Q5: 如何处理批量截图分析？
```bash
# 批量分析整个目录
python -m src.main analyze-batch ./screenshots/ --output ./output/

# 指定输出格式
python -m src.main analyze-batch ./screenshots/ --format json

# 支持 html/json/csv 三种格式
```

### Q6: 如何自定义敏感信息检测规则？
- 编辑 `config.yaml` 中的 `sensitive_types` 部分
- 可以启用/禁用特定检测器
- 可以调整各类敏感信息的权重
- 权重越高，该类信息对评分影响越大

### Q7: 评分标准是如何计算的？
- 评分基于检测到的敏感信息类型、数量和权重综合计算
- 不同严重度的敏感信息扣分不同（身份证 > 银行卡 > 手机号 > 姓名 > 地址 等）
- 同一类型敏感信息出现多次会有累加效应
- 最终评分范围 0-100 分

### Q8: 报告中的热力图是什么意思？
- 热力图显示敏感信息在截图中的分布密度
- 颜色越深（偏红）表示该区域敏感信息越集中
- 有助于快速定位高风险区域

### Q9: 如何将工具集成到现有工作流？
- CLI 模式：可直接在脚本中调用
- JSON 输出：便于与现有系统集成
- 批量处理：支持定时任务和自动化流程

### Q10: 遇到问题如何反馈？
- 可在 GitHub 提交 Issue
- 请提供截图样本（脱敏后）、错误日志、操作步骤等信息

## 注意事项

- 本工具仅作为辅助检查手段，最终判断需人工复核
- 检测结果受截图质量、字体大小等因素影响
- 建议结合医院实际情况调整敏感类型权重

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
