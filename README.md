<div align="center">
<sub><b>MULTIMODAL E-COMMERCE &nbsp; / &nbsp; 01 / CONTENT GENERATION</b></sub>

# Product Content Generation

**把已有商品事实，写成清晰、可核对的中文内容**

<samp>Qwen3.5-4B · Python 3.11 · CUDA · Optional 4-bit</samp>

<p><a href="#quickstart">最小示例</a> · <a href="#io">输入输出</a> · <a href="#architecture">生成机制</a> · <a href="#parameters">参数</a> · <a href="#evaluation">质量评测</a></p>
</div>

---

**公共文案更新：** 真实商品主体与属性处理、同一30件的新运行见 [本机公共事实策略](../docs/module1_common_facts.md)。

**本机评测更新（2026-11-19）：** 商品文案页新增质量评测入口，固定批次和评分历史保存在主项目 `artifacts/module1_evaluations/`。[使用与验证](../docs/module1_evaluation.md)。

# E-commerce Multimodal Intelligent Content and Retrieval System

## Mac 本地适配与模块二接入（2026-11-19）

**本轮属性优化：** 新增明确字段映射、未识别字段提示、型号／尺码歧义检查、
逐项属性覆盖与来源／版本记录。网页可展开查看输入处理情况和文案覆盖。
新记录自动附带空白人工评分模板；工程汇总入口为上级目录 `scripts/evaluate_module_one.py`。
使用方法及实际限制见上级 `docs/module1_grounding.md`。

此目录下载自 `shz-dev`，原始提交为 `61d0c16a29ff5f34ccdc480be2da50d463c95932`。
原 CUDA 批处理脚本保留；新增 `scripts/local_copywriting.py`，复用原属性解析、
事实检查、品类规则、服饰标签与修复函数，通过本机 Ollama 生成。
不需要下载第二份权重，也不需要安装 CUDA、BitsAndBytes 或升级现有 Transformers。

双击上级目录的 `启动商品检索平台.command`，在侧栏点击“商品文案”，
会打开独立窗口。也可在任意商品详情中点击“为这件商品生成文案”，
带入原始标题、商品编号与参考图。已确认的商品属性需自行补充；图片不参与本次文案推理。

- 检索首页：<http://127.0.0.1:8766/>
- 文案工作台：<http://127.0.0.1:8766/module-one>
- 本机生成接口：Ollama `http://127.0.0.1:11434/api/chat`
- 日常生成：`qwen3.5:9b-q8_0`
- 复杂属性、详细文案及修复：`qwen3.5:27b-q4_K_M`
- 模块一本机入口仅允许上述两个模型，缺失时明确报错。
- 输出记录：`outputs/local/<运行编号>/record.json`，保留每次生成、修复与规则结果。

命令行在上级 `Multimodal_E-commerce` 目录运行：

```bash
.venv-mac/bin/python "Module One/scripts/local_copywriting.py"
.venv-mac/bin/python "Module One/scripts/local_copywriting.py" --input "Module One/examples/local_product.json" --check
.venv-mac/bin/python "Module One/scripts/local_copywriting.py" --input "Module One/examples/local_product.json"
```

第一条只检查模型是否安装，第二条只检查输入，第三条实际生成。
网页支持普通“属性名：属性值”逐行输入及原始 pv 格式，生成标题、详情和卖点，
并提供复制、JSON 导出、事实预览和待核对项。发现冲突时停止生成。
图搜、文搜与文案请求共用串行队列，生成前释放检索模型，生成后卸载 Ollama 模型。
规则通过不代表完成独立质量验收，发布前仍需核对商品事实。

模型会自动分流：普通简短／标准文案使用 9B；选择“详细”、源属性达到 8 项、
属性文本达到 800 字、多规格组合达到 4 种或含至少 3 类关键规格时，使用 27B。
首次输出未通过规则检查时，由 27B 做一次修复；输入本身存在冲突时仍先停止生成。
输出记录保存初始分流原因及每次实际使用的模型、摘要；网页显示实际使用的 9B／27B。

下面保留原分支说明，其 Windows/CUDA 环境不作为当前 Mac 的启动要求。

---


输入品牌、规格、材质等商品属性，生成**标题、详情文案与核心卖点**。面向 3C 数码、服饰穿搭和家居日用，用品类规则约束模型，再检查事实与属性覆盖；发现问题时进行有限局部修复，并保留每次尝试。

| 生成 | 控制 | 追溯 |
| :--- | :--- | :--- |
| 一条输入 → 三类中文内容 | 风格、长短、卖点数量与事实规则 | 逐商品 JSON、校验、耗时与续跑记录 |

<a id="quickstart"></a>
## 先跑通一条输入

切换到 `shz-dev`，在项目根目录将下方内容保存为 `products.demo.json`。这是自包含的格式示例；输入检查无需模型，真实生成需先完成后面的环境准备。

```json
{
  "demo_001": {
    "title": "示例直筒休闲裤",
    "label": "休闲裤",
    "pv": "服装版型#:#直筒#;#裤长#:#长裤#;#材质成分#:#聚酯纤维65% 棉35%",
    "url": "",
    "video": ""
  }
}
```

**① 检查格式** · 已有 Python 3.11 时，在项目根目录执行：

```bash
python scripts/test_copywriting_batch.py run --samples products.demo.json --dry-run
```

**② 生成文案** · 在已安装生成依赖的 CUDA 环境中，准备 `models/Qwen3.5-4B/` 后执行：

```bash
python scripts/test_copywriting_batch.py run   --samples products.demo.json --model-dir models/Qwen3.5-4B   --quantization 4bit --compact-prompt --use-cache --max-tokens 384 --limit 1
```

**③ 查看记录** · 在 `outputs/copywriting_v3/<运行时间>/records/` 查看逐商品 `result`、校验与耗时；`review.json` 用于后续质量评分。输出结构见下节。

<details>
<summary><strong>安装依赖、Windows 命令、批量生成与断点续跑</strong></summary>

### 完整环境与批量运行

### 环境准备

已验证的本地环境：

- Python 3.11
- PyTorch 2.9.1+cu128
- Transformers 5.3.0
- Accelerate 1.15.0
- BitsAndBytes 0.50.2
- NVIDIA RTX 4060 Laptop GPU，8GB显存

生成和检索建议使用不同虚拟环境，避免依赖版本冲突。

在项目根目录创建生成环境：

```powershell
py -3.11 -m venv .venv-generation
.\.venv-generation\Scripts\python.exe -m pip install --upgrade pip
.\.venv-generation\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv-generation\Scripts\python.exe -m pip install transformers==5.3.0 accelerate==1.15.0 bitsandbytes==0.50.2
```

将Qwen3.5-4B模型文件放入：

```text
models/Qwen3.5-4B/
```

模型目录需要包含config.json、模型权重和tokenizer相关文件。
模型权重不包含在本仓库中，需另行获取。

### 使用方法

以下命令均在项目根目录执行。
输入文件示例路径为 `data/test data/raw_samples.json`，
也可以通过--samples指定其他官方格式JSON文件。

1. 检查输入，不加载模型：

```powershell
.\.venv-generation\Scripts\python.exe .\scripts\test_copywriting_batch.py run --samples '.\data\test data\raw_samples.json' --dry-run
```

2. 生成一条商品文案：

```powershell
.\.venv-generation\Scripts\python.exe .\scripts\test_copywriting_batch.py run --samples '.\data\test data\raw_samples.json' --model-dir '.\models\Qwen3.5-4B' --quantization 4bit --compact-prompt --use-cache --max-tokens 384 --limit 1
```

3. 批量生成：

删除上述命令末尾的 `--limit 1`。

4. 自定义表达风格与长度：

在生成命令后添加：

```text
--style "专业简洁" --length short
```

length支持short、medium、long。
style控制文案语气，不应作为商品本身的属性。

5. 断点续跑：

```powershell
.\.venv-generation\Scripts\python.exe .\scripts\test_copywriting_batch.py run --resume-dir '.\outputs\copywriting_v3\<实际运行目录>' --model-dir '.\models\Qwen3.5-4B' --quantization 4bit --compact-prompt --use-cache --max-tokens 384
```

请将 `<实际运行目录>` 替换为已生成目录名。
断点续跑使用该目录保存的样本与配置；
修改生成逻辑后进行对比测试，应创建新的运行目录。

6. 查看全部可用参数：

```powershell
.\.venv-generation\Scripts\python.exe .\scripts\test_copywriting_batch.py --help
```

</details>

<a id="io"></a>
## 输入与输出

### 输入格式

保持官方数据集格式：顶层以商品ID为键，每个商品包含
title、label、pv、url、video字段。

```json
{
  "demo_001": {
    "title": "示例直筒休闲裤",
    "label": "休闲裤",
    "pv": "品牌#:#示例品牌#;#服装版型#:#直筒#;#裤长#:#长裤#;#材质成分#:#聚酯纤维65% 棉35%",
    "url": "",
    "video": ""
  }
}
```

pv使用 `#:#` 分隔属性名与属性值，使用 `#;#` 分隔属性项。
本子系统主要使用文本属性，url和video保留在输入中，
不代表当前生成流程已经使用图片或视频。

### 输出格式

每条商品保存为独立JSON文件。生成文案位于其中的result字段：

```json
{
  "title": "示例品牌直筒休闲长裤",
  "description": "这款休闲裤采用直筒版型，面料由65%聚酯纤维与35%棉混纺而成，裤长为长裤。",
  "selling_points": [
    "直筒版型，呈现直线裤腿轮廓",
    "65%聚酯纤维与35%棉混纺",
    "长裤款式"
  ]
}
```

以上为格式示例，不是模型效果评测结果。

结果目录：

```text
outputs/copywriting_v3/<运行时间>/
├── records/          # 每条商品的文案、输入、校验结果和生成耗时
├── manifest.json     # 本次样本与生成配置
├── loading.json      # 模型加载时间与设备信息
├── review.json       # 待填写的质量评分
└── summary.json      # 汇总与验收状态
```

records中的generation_seconds为该条文案的生成耗时，
包含修复重试，不包含模型加载时间。
attempts记录每次生成的耗时与输出token数量。


<a id="architecture"></a>
## 从商品事实到生成结果

```mermaid
%%{init: {"theme":"base","themeVariables":{"primaryColor":"#eff6ff","primaryBorderColor":"#60a5fa","primaryTextColor":"#172554","secondaryColor":"#f5f3ff","tertiaryColor":"#ecfdf5","lineColor":"#64748b","fontFamily":"sans-serif"},"flowchart":{"curve":"basis","nodeSpacing":28,"rankSpacing":38}}}%%
flowchart LR
 A["商品 JSON<br/>title · label · pv"] --> B["事实整理<br/>属性解析 + 品类规则"]
 B --> C["Qwen3.5-4B<br/>受控提示词生成"]
 C --> D{"格式 / 事实 / 覆盖检查"}
 D -- "需修复且未超限" --> E["局部修复"] --> D
 D -- "保存结果与状态" --> F["标题 · 详情 · 卖点<br/>JSON + 校验 + 耗时"]
 F --> G["独立质量评分"]
 classDef model fill:#f5f3ff,stroke:#a78bfa,color:#4c1d95;
 classDef gate fill:#fff7ed,stroke:#fb923c,color:#7c2d12;
 classDef out fill:#ecfdf5,stroke:#34d399,color:#065f46;
 class C model;
 class D,E gate;
 class F,G out;
```

| 层次 | 技术 / 机制 | 作用 |
| :--- | :--- | :--- |
| 事实整理 | Python · 属性解析 · 品类规则 | 整理品牌、规格、材质与缺失冲突 |
| 文案生成 | Qwen3.5-4B · PyTorch · Transformers | 按已知事实和表达要求生成文案 |
| 推理资源 | Accelerate · CUDA · 可选 BitsAndBytes 4-bit | 支持已验证的 8GB 显存设备环境 |
| 校验交付 | 格式 / 事实 / 覆盖检查 · 局部修复 | 保留状态和运行记录，支持批量续跑 |

采用预训练模型推理与规则约束，未进行专门微调。服饰标签来自已有属性映射；当前生成链路使用文本属性，输入中的图片 URL 与视频字段保留供数据兼容。

<a id="parameters"></a>
## 参数怎么选

| 参数 | 示例 / 选项 | 对运行的影响 |
| :--- | :--- | :--- |
| `--samples` | `products.demo.json` | 指定官方结构商品 JSON |
| `--limit` | `1` | 首次只生成一条；批量时移除限制 |
| `--style` | `专业简洁` | 控制语气，不作为商品属性 |
| `--length` | `short / medium / long`；默认 `medium` | 控制内容长短 |
| `--max-tokens` | 示例 `384`；默认 `512` | 限制生成 token 预算 |
| `--quantization` | `4bit` | 使用量化推理，需要对应 CUDA 依赖 |
| `--resume-dir` | 已有运行目录 | 读取原样本与配置续跑 |

完整参数见 `python scripts/test_copywriting_batch.py --help`；已验证的版本和设备见安装折叠区。

<a id="evaluation"></a>
## 评测与使用范围

目标验收指标：

- 文案相关度：≥80%。
- 文案通顺度：≥85%。

规则检查和核心属性覆盖率不能直接替代相关度、通顺度评分。
需要逐条审核文案，填写review.json，并使用独立样本验证效果。

当前尚未完成正式验收。规则检查可能存在同义表达漏判、
数值匹配误报和无依据效果表述漏检。
官方商品属性也可能存在缺失或冲突，因此生成内容需复核后使用。

## 源码导航

| 阅读目的 | 入口 |
| :--- | :--- |
| 理解生成、校验和修复 | [生成主流程](scripts/test_copywriting_batch.py) |
| 运行无模型逻辑测试 | [测试入口](scripts/test_copywriting_logic.py) · [单元测试](tests/unit/test_copywriting_logic.py) |
| 核对编码约定与开发依赖 | [工程规范](docs/copywriting-code-standard.md) · [开发依赖](requirements-copywriting-dev.txt) |
| 查看后续人工评测与 HTML 展示工具 | [增量集成分支](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/integrate/module1-update) |

---

[项目首页](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/main) · [商品检索](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/module2-dev) · [服饰理解](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/module3-dev) · [合并实验](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/experiment/module1-module2-merge) · [增量集成](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/integrate/module1-update) · [MIT License](LICENSE)
