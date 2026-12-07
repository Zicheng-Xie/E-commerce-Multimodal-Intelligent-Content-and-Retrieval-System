<div align="center">
<sub><b>MULTIMODAL E-COMMERCE &nbsp; / &nbsp; PROJECT OVERVIEW</b></sub>

# Multimodal E-commerce

**写清商品 · 找到商品 · 理解服饰**

<samp>Qwen · PyTorch · Transformers · GroundingDINO · HQ-SAM</samp>

<p><a href="#start">选择模块</a> · <a href="#design">系统设计</a> · <a href="#results">结果与口径</a> · <a href="#deep-dive">技术详解</a></p>
</div>

---


把商品属性、中文需求和商品图像，转化为**可检查的文案、可解释的检索结果与服饰实例轮廓**。本仓库围绕电商商品信息处理，分别建设生成、检索和服饰理解三条模型链路，并保留实验配置、历史结果与复现入口。

<table>
<tr><th align="left">01 &nbsp; GENERATE</th><th align="left">02 &nbsp; RETRIEVE</th><th align="left">03 &nbsp; UNDERSTAND</th></tr>
<tr><td><b>从属性到内容</b><br>标题 · 详情 · 核心卖点<br>事实校验、局部修复与批量续跑</td><td><b>从需求到商品</b><br>中文 · 图片 · 局部 ROI<br>图文召回、独立精排与本地网页</td><td><b>从图片到实例</b><br>上装 · 下装 · 连衣裙<br>候选框、实例轮廓、语义核验与连衣裙补报</td></tr>
<tr><td><a href="https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/shz-dev">模块 1 →</a></td><td><a href="https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/module2-dev">模块 2 →</a></td><td><a href="https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/module3-dev">模块 3 →</a></td></tr>
</table>

<a id="start"></a>
## 从这里开始

| 你想做什么 | 进入哪个分支 | 首次阅读 / 运行入口 |
| :--- | :--- | :--- |
| 了解整体设计、参数与结果 | [`main`](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/main) | 当前页面；本分支承担项目说明入口 |
| 生成中文商品文案 | [`shz-dev`](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/shz-dev) | [输入示例与最小运行](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/shz-dev/README.md#quickstart) |
| 体验图文检索网页 / 重算历史指标 | [`module2-dev`](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/module2-dev) | [两条运行路径](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module2-dev/README.md#quickstart) |
| 对服饰图片做实例分割 | [`module3-dev`](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/module3-dev) | [当前 v4 入口](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module3-dev/README.md#quickstart) |
| 检查模块 1 + 2 的源码合并 | [`experiment/module1-module2-merge`](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/experiment/module1-module2-merge) | [冲突处理与历史回归](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/experiment/module1-module2-merge/README.md#validation) |
| 查看生成模块的后续集成更新 | [`integrate/module1-update`](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/integrate/module1-update) | [文案展示与人工评测](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/integrate/module1-update/README.md#quickstart) |

> [!NOTE]
> 各模块使用独立环境；请先切换到相应分支再运行命令。模块 1 + 2 已开展源码集成实验，统一网页中的文案生成入口仍待接入。

<a id="design"></a>
## 系统如何工作

```mermaid
%%{init: {"theme":"base","themeVariables":{"fontFamily":"sans-serif","lineColor":"#64748b"},"flowchart":{"curve":"basis","rankSpacing":40}}}%%
flowchart LR
 subgraph GEN["01 · 事实驱动生成"]
  A["商品属性 JSON"] --> B["Qwen3.5-4B<br/>品类提示 + 事实检查"] --> C["标题 / 详情 / 卖点"]
 end
 subgraph RET["02 · 多模态检索"]
  D["中文 / 图片 / ROI"] --> E["2048D 图文编码<br/>召回 + 候选精排"] --> F["商品卡片 / 区域解释"]
 end
 subgraph VIS["03 · 服饰实例理解"]
  G["服饰图片"] --> H["GroundingDINO + HQ-SAM<br/>分类别质量评分"] --> I["框 / mask / 类别 / 分数"]
 end
 classDef blue fill:#eff6ff,stroke:#60a5fa,color:#1e3a8a;
 classDef violet fill:#f5f3ff,stroke:#a78bfa,color:#4c1d95;
 classDef green fill:#ecfdf5,stroke:#34d399,color:#065f46;
 class A,B,C blue;
 class D,E,F violet;
 class G,H,I green;
 style GEN fill:#f8fafc,stroke:#cbd5e1
 style RET fill:#faf5ff,stroke:#ddd6fe
 style VIS fill:#f0fdfa,stroke:#99f6e4
```

三条实线分别表示各模块的输入输出，不表示已完成跨模块自动调用。详细流程图、模型职责和参数见下方技术详解。

<a id="results"></a>
## 结果一览，连同测量条件

| 模块 | 关键数字 | 这个数字说明什么 | 原始依据 |
| :--- | :--- | :--- | :--- |
| 内容生成 | 相关度 **≥80%** / 通顺度 **≥85%** | 人工质量验收目标；正式验收待完成 | [生成分支](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/shz-dev/README.md#evaluation) |
| 商品检索 | **845** 件开发商品 / **2048** 维表征 / **Top20 → Top10** | 已记录的开发演示规模与选中链路配置 | [网页说明](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module2-dev/docs/module2_showcase.md) |
| 商品检索 | 开发人工 **P@10 95.64%** | 选中候选的开发成绩；独立验收尚未运行 | [运行与冻结口径](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module2-dev/docs/module2_selected_runtime.md) |
| 服饰理解 expanded_2 | 连衣裙 AP **46.8361% / 45.9117%** | 原 5,000 / 1,000 张已知回归；后者相对父链下降，上下装六项一致 | [最新完整报告](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module3-dev/artifacts/module3_semantic_expanded_regression_v1/report.md) |
| 合并实验 | **4** 个冲突文件 / **5** 个冲突块 | 已解决的源码合并冲突；与 CI 失败数量分别统计 | [合并记录](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/experiment/module1-module2-merge/docs/module12-merge-experiment.md) |

生成质量目标、检索开发成绩与分割回归成绩采用不同数据和协议，不能横向比较为统一准确率。历史检索六指标、失败实验及完整参数保留在下方。

<a id="deep-dive"></a>
## 深入技术与复现

按需展开各模块的流程图、输入输出、参数表和评测明细。

## 模块 1：商品内容智能生成

**把商品事实写成内容。** Qwen3.5-4B + 品类规则 + 事实校验与局部修复，输出标题、详情、卖点与逐商品记录。

[进入模块 1：架构、运行与证据](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/shz-dev)

<details>
<summary><strong>展开模块 1 技术详解、流程图与参数</strong></summary>

**输入商品事实，输出可追溯的中文电商内容。** 面向 3C 数码、服饰穿搭、家居日用，支持自定义表达风格与内容长度。

```mermaid
%%{init: {"theme":"base","themeVariables":{"fontFamily":"sans-serif","lineColor":"#94a3b8","primaryTextColor":"#0f172a"},"flowchart":{"curve":"basis","nodeSpacing":28,"rankSpacing":38}}}%%
flowchart TB
    subgraph INPUT["01 · 商品输入与事实整理"]
        direction TB
        A["官方商品 JSON<br/>商品 ID · title · label · pv"]
        B["属性解析与品类识别<br/>品牌 / 规格 / 材质<br/>冲突与缺失检查 · 服饰属性映射"]
        A --> B
    end

    subgraph ENGINE["02 · 受商品事实约束的内容生成"]
        direction TB
        C["构建品类提示词<br/>事实清单 + 表达风格 + 长度约束"]
        D["Qwen3.5-4B 预训练推理<br/>PyTorch + Transformers<br/>Accelerate · 可选 BitsAndBytes 4-bit"]
        E["生成三类内容<br/>商品标题 · 详情文案 · 核心卖点"]
        C --> D --> E
    end

    subgraph QUALITY["03 · 规则校验与有限修复"]
        direction TB
        F["格式 / 事实 / 属性覆盖检查<br/>数值与规格 · 无依据表述 · 重复内容"]
        G{"规则检查是否通过？"}
        H["局部修复 / 有限重试<br/>仅修复问题字段，保留已有事实"]
        I["标记待人工核验<br/>输入冲突、失败或修复次数耗尽"]
        F --> G
        G -- "否，仍可修复" --> H
        H --> F
        G -- "否，需人工处理" --> I
    end

    subgraph OUTPUT["04 · 交付与复核"]
        direction TB
        J["保存逐商品 JSON<br/>文案 / 标签 · 校验记录<br/>卖点依据 · 耗时"]
        K["批量运行 / 断点续跑<br/>manifest · summary · review 评分文件"]
        J --> K
    end

    B --> C
    E --> F
    G -- "是，待独立质量评审" --> J
    I --> J

    classDef input fill:#eff6ff,stroke:#60a5fa,color:#1e3a8a,stroke-width:1.5px;
    classDef model fill:#f5f3ff,stroke:#a78bfa,color:#4c1d95,stroke-width:1.5px;
    classDef quality fill:#fff7ed,stroke:#fb923c,color:#7c2d12,stroke-width:1.5px;
    classDef output fill:#ecfdf5,stroke:#34d399,color:#065f46,stroke-width:1.5px;
    class A,B input;
    class C,D,E model;
    class F,G,H,I quality;
    class J,K output;
    style INPUT fill:#f8fafc,stroke:#cbd5e1,stroke-dasharray:4 4
    style ENGINE fill:#faf5ff,stroke:#ddd6fe
    style QUALITY fill:#fffbeb,stroke:#fed7aa
    style OUTPUT fill:#f0fdfa,stroke:#99f6e4
```

| 技术层 | 实际使用 | 对应能力 |
| :--- | :--- | :--- |
| 数据与规则 | Python 3.11 · JSON · 商品属性解析与品类规则 | 整理商品事实，映射服饰标签，定位冲突与缺失 |
| 生成模型 | Qwen3.5-4B · PyTorch · Transformers | 根据商品事实生成三类简体中文文案 |
| 推理与资源 | Accelerate · BitsAndBytes（可选 4-bit）· CUDA | 在本地 GPU 执行推理，提供量化选项 |
| 质量与交付 | 格式/事实校验 · 局部修复 · 逐商品记录 · review 文件 | 支持批量生成、续跑、耗时分析及独立质量复核 |

当前为预训练模型推理与规则约束，未进行专门微调。具体输入、参数和验收口径见下文。

**源码入口：** [生成与修复主流程](scripts/test_copywriting_batch.py) · [环境与使用说明](docs/copywriting_human_evaluation.md)

### 1.1 解决什么问题

商家往往已经有品牌、材质、尺寸等信息，但这些信息分散在属性字段里，不能直接作为商品详情发布。模块 1 先把属性整理清楚，再让模型按品类和指定风格组织语言，最后检查是否遗漏关键事实、写错数字或添加没有依据的功效。

例如，一条商品只有“直筒、长裤、聚酯纤维 65% / 棉 35%”等属性时，系统可以把它组织成标题、详情和若干条有依据的卖点。这个例子用于说明输入输出；真实生成内容需要经过规则检查和质量复核。

### 1.2 输入与输出

输入为官方格式 JSON，顶层以商品 ID 为键。`pv` 中的 `#:#` 分隔属性名与属性值，`#;#` 分隔不同属性。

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

| 输出内容 | 含义 | 保存位置或字段 |
| :--- | :--- | :--- |
| 商品标题 | 编辑原题中有属性依据的片段，保留商品类型、已核实型号和关键特征 | 每条记录的 `result.title` |
| 详情文案 | 连贯介绍已知属性与设计信息 | `result.description` |
| 核心卖点 | 按要求提炼主要特征 | `result.selling_points` |
| 服饰标签 | 将已有服饰属性映射成结构化标签 | `fashion_tags`；来源是属性文本 |
| 检查与修复记录 | 保存格式、事实、覆盖检查与每次生成尝试 | `validation`、`attempts` |
| 运行与质量汇总 | 保存本次配置、加载信息、待填写评分和验收状态 | `manifest.json`、`loading.json`、`review.json`、`summary.json` |

结果写入 `outputs/copywriting_v3/<运行时间>/`，其中 `records/` 为逐商品 JSON。图片 URL 与视频字段随输入保留，当前生成过程使用商品文本属性。

标题优先沿用原题中有属性依据的表达。例如，原题同时出现 `AW3418DW` 和 `AW3418HW`，而属性表与规格选项支持 `AW3418DW` 时，标题保留已核实的 `AW3418DW`，例如「Dell/戴尔 AW3418DW 显示器 3440×1440」。型号仍有实质冲突时转人工核验。详情和卖点也会检查无依据的材质、功能与规格声明。

### 1.3 常用生成参数

下面是 `scripts/test_copywriting_batch.py` 的命令行默认值；“默认值”与分支 README 中的示例配置分开说明。

| 参数 | 默认值 / 可选值 | 通俗解释 |
| :--- | :--- | :--- |
| `--length` | `medium`；可选 `short / medium / long` | 选择整套文案长度上限，见下表 |
| `--points` | `3` | 每件商品要求生成的卖点数量 |
| `--max-tokens` | `512` | 每次生成的最大新 token 数；token 是模型处理文字的单位，不等于汉字数 |
| `--repair-attempts` | `1` | 首次生成之后最多再修复 1 次；不会无限重试 |
| `--quantization` | `none`；可选 `4bit` | 是否使用 4-bit 量化以减少模型权重的显存占用 |
| `--style` | 空字符串，可自定义 | 例如“专业简洁”；控制措辞风格，不会增加商品本身的功能 |
| `--limit` | `0` | 本次处理数量；`0` 表示不额外限制 |
| `--gpu-memory / --cpu-memory` | `5GiB / 10GiB` | 模型加载时的设备内存预算，不是实测峰值或整机最低配置 |
| `--compact-prompt` | 默认关闭 | 省略品类示例，保留事实与表达规则，缩短提示词 |
| `--use-cache` | 默认关闭 | 启用生成缓存；会改变推理的速度与显存使用 |
| `--dry-run` | 默认关闭 | 只解析输入和保存检查材料，不加载模型 |
| `--resume-dir` | 需显式指定 | 从已有运行目录继续；`--retry-failed` 可重做失败商品并保留旧记录 |
| `--profile-timing` | 默认关闭 | 记录首 token 等待时间及后续生成速度 |

| 长度档位 | 标题上限 | 详情上限 | 每条卖点上限 |
| :--- | ---: | ---: | ---: |
| `short` | 24 | 80 | 24 |
| `medium` | 40 | 150 | 40 |
| `long` | 40 | 300 | 60 |

上表为字符长度约束，可分别通过 `--title-max`、`--description-max`、`--point-max` 覆盖。分支使用示例采用 `4bit + compact-prompt + use-cache + max-tokens 384`，其中 `384` 是示例值，命令行默认仍为 `512`。

### 1.4 内容质量怎样衡量

| 指标 | 目标或统计口径 | 怎么理解 |
| :--- | :--- | :--- |
| 文案相关度 | **验收目标 ≥80%**；两维人工评测 | 核对核心属性命中与关键遗漏，存在无依据事实的文案记不通过 |
| 文案通顺度 | **验收目标 ≥85%**；两维人工评测 | 根据独立评分，检查语言是否自然、连贯、易读 |
| 格式通过率 | `format_pass_rate`；无单独公开验收阈值 | 是否按规定输出可解析的标题、详情和卖点结构 |
| 事实 / 文案规则通过率 | `fact_rule_pass_rate`、`copywriting_rule_pass_rate` | 自动规则有没有发现数值错误、无依据表述、重复等问题 |
| 综合规则通过率 | `quality_gate_pass_rate` | 自动检查这一关是否通过，之后仍需质量评分 |
| 核心属性覆盖率 | `core_coverage_mean` | 文案有没有表达应覆盖的商品事实；按有覆盖统计的记录求平均 |
| 交付通过率 | `delivery_pass_rate` | 事实、相关、完整、风格和通顺全部通过，且格式合格、无生成错误的商品比例 |
| 生成耗时 | `generation_seconds` | 单件商品全部生成与修复尝试的累计耗时，不含模型加载 |
| 首 token / 生成速度 | `ttft_seconds`、`decode_tokens_per_second` | 开始生成后多久出现第一个 token，以及之后每秒生成多少 token；需启用计时 |

规则通过率按本次计划商品总数计算，缺失记录不会从分母中删掉。`review.json` 使用 `1 / 0 / null` 表示通过、未通过和未评分；评分或运行未完成时，正式指标保持 `null`（待评测）。当前分支尚未公开完成正式验收的相关度、通顺度和统一性能成绩，因此本页展示目标与计算方法，不填写推测值。

参数和统计口径见[生成脚本](scripts/test_copywriting_batch.py)，运行说明见[模块 1 README](docs/copywriting_human_evaluation.md)。

### 模块 1 文件清单

| 文件 | 用途 |
|---|---|
| [README.md](README.md) | 项目说明、输入输出和快速开始 |
| [.gitignore](.gitignore) | 忽略模型、数据和本地输出 |
| [.flake8](.flake8) | Flake8 检查配置 |
| [pyproject.toml](pyproject.toml) | 格式化与类型检查配置 |
| [requirements-copywriting-dev.txt](requirements-copywriting-dev.txt) | 开发检查依赖 |
| [.github/workflows/copywriting-quality.yml](.github/workflows/copywriting-quality.yml) | GitHub Actions 质量检查 |
| [scripts/test_copywriting_batch.py](scripts/test_copywriting_batch.py) | 批量文案生成、原标题编辑与事实校验 |
| [scripts/test_copywriting_logic.py](scripts/test_copywriting_logic.py) | 单元测试入口 |
| [scripts/evaluate_copywriting.py](scripts/evaluate_copywriting.py) | 创建评测表、冻结样本和汇总人工评分 |
| [scripts/show_copywriting_results.py](scripts/show_copywriting_results.py) | 查看文案与导出 HTML |
| [tests/unit/test_copywriting_logic.py](tests/unit/test_copywriting_logic.py) | 文案生成与评测流程的测试用例 |
| [docs/copywriting_human_evaluation.md](docs/copywriting_human_evaluation.md) | 开发试评与独立验收操作说明 |
| [docs/copywriting-code-standard.md](docs/copywriting-code-standard.md) | 文案模块编码规范 |
| [docs/copywriting-timing.md](docs/copywriting-timing.md) | 耗时记录与统计说明 |

</details>

## 模块 2：多模态商品检索

**把文字和图片变成商品发现入口。** 2048 维图文编码、多视图召回、Top20 精排与本地网页演示；已有 845 件商品开发图库。

[进入模块 2：架构、运行与证据](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/module2-dev)

<details>
<summary><strong>展开模块 2 技术详解、流程图与参数</strong></summary>

**用中文或图片寻找相关商品，并查看匹配依据。** 支持整图、多区域及 ROI 局部检索；基础区域检索、后排序和模型精排是可选路径，按入口与配置使用。

```mermaid
%%{init: {"theme":"base","themeVariables":{"fontFamily":"sans-serif","lineColor":"#94a3b8","primaryTextColor":"#0f172a"},"flowchart":{"curve":"basis","nodeSpacing":28,"rankSpacing":38}}}%%
flowchart TB
    subgraph CATALOG["01 · 离线建立商品索引"]
        direction TB
        A["商品目录 JSONL<br/>商品图 · 原始标题 · 属性 · 图片摘要"]
        B["图片校验与多视图处理<br/>整图 + 自动区域裁切 · Pillow"]
        C["Qwen3-VL<br/>Embedding-2B<br/>编码图像与商品文本"]
        D[("商品向量索引<br/>NumPy · 多视图向量 + 元数据")]
        A --> B --> C --> D
        A -- "标题 / 属性文本" --> C
    end

    subgraph QUERY["02 · 在线查询编码"]
        direction TB
        Q["用户查询"]
        T["中文描述<br/>例如：双层壁挂调料架"]
        I["商品图片<br/>整图或用户框选 ROI"]
        V["局部裁切 / 多视图处理"]
        E["Qwen3-VL<br/>Embedding-2B<br/>编码为查询向量"]
        Q --> T --> E
        Q --> I --> V --> E
    end

    subgraph SEARCH["03 · 商品召回与可选排序"]
        direction TB
        R["区域相似度与注意力融合<br/>整图 / 区域 / 标题证据"]
        P["显式品类与属性偏好<br/>排除指定商品 · 选取 Top-K"]
        S["可选后排序策略<br/>互近邻 / 查询扩展 / 标题 RRF"]
        X["可选模型精排路径<br/>Qwen3-VL-Reranker-2B<br/>候选图文匹配 · 整图 / 放大上下文"]
        R --> P
        P -. "选择后排序入口" .-> S
        P -. "选择模型精排流程" .-> X
    end

    subgraph RESULT["04 · 结果呈现与可复核评测"]
        direction TB
        O["Top-K 商品与匹配解释<br/>相似度 · 区域预览 · JSON / HTML"]
        M["离线评测与历史结果回放<br/>P@10 · R@10 · mAP<br/>NDCG@10 · MRR · Hit@1"]
        O -. "配合独立评价标签" .-> M
    end

    D --> R
    E --> R
    P -- "基础检索结果" --> O
    S --> O
    X --> O

    classDef input fill:#eff6ff,stroke:#60a5fa,color:#1e3a8a,stroke-width:1.5px;
    classDef model fill:#f5f3ff,stroke:#a78bfa,color:#4c1d95,stroke-width:1.5px;
    classDef rank fill:#fff7ed,stroke:#fb923c,color:#7c2d12,stroke-width:1.5px;
    classDef output fill:#ecfdf5,stroke:#34d399,color:#065f46,stroke-width:1.5px;
    class A,B,Q,T,I,V input;
    class C,D,E model;
    class R,P,S,X rank;
    class O,M output;
    style CATALOG fill:#f8fafc,stroke:#cbd5e1,stroke-dasharray:4 4
    style QUERY fill:#f8fafc,stroke:#cbd5e1,stroke-dasharray:4 4
    style SEARCH fill:#faf5ff,stroke:#ddd6fe
    style RESULT fill:#f0fdfa,stroke:#99f6e4
```

实线表示主要数据流，虚线表示可选路径或配套评测。图中的排序分支是能力概览，具体组合与输入要求以各入口代码为准。

| 技术层 | 实际使用 | 对应能力与状态 |
| :--- | :--- | :--- |
| 基础工程 | Python 3.12 · NumPy · Pillow · JSONL | 商品目录校验、图像预处理、向量索引与结果导出 |
| 多模态表征 | Qwen3-VL-Embedding-2B · PyTorch · Transformers · qwen-vl-utils | 完整模型编码文本和图片，多视图与 ROI 检索 |
| 排序与解释 | 区域注意力融合 · 互近邻 · 查询扩展 · RRF | 提供可切换的检索/后排序策略与区域证据 |
| 模型精排 | Qwen3-VL-Reranker-2B | 独立候选精排路径，支持完整图文输入及严格分数缓存 |
| 主体与视觉研究 | GroundingDINO · SAM 2.1 · FG-CLIP 2 · Qwen3.5 / Ollama | 主体定位、分割与语义核验适配；新掩码未通过质量检查，保持停用 |
| 业务学习研究 | Multi-Similarity 共享投影 · DINOv2 双图联合注意力与匹配头 | 业务相关性学习、主售/道具识别与角色扩池对照；未替换默认方法 |
| 运行与验证 | Apple MPS / CUDA · 本地 HTTP 开发服务 · pytest · 指标回放 | 支持本地推理与历史结果复核；HTTP 及历史实验还需完整特征库与冻结协议 |

基础检索、模型精排和研究流程分别提供源码入口；模型、数据与完整运行条件见“环境与快速开始”，质量结果见“评测指标与实际结果”。

**源码入口：** [索引构建与区域检索](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module2-dev/scripts/retrieve_regions.py) · [可选后排序](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module2-dev/scripts/retrieve_postrank.py) · [完整模型精排](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module2-dev/src/multimodal_ecommerce/pair_reranker.py) · [复现与运行说明](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module2-dev/README.md)

### 2.1 解决什么问题

用户不一定知道商品的准确名称：可能只会描述“放在厨房墙上的双层架子”，也可能只有一张包含人物、道具和背景的图片。模块 2 将描述或图片转成可以比较的数字向量，在商品库里寻找相关结果；用户也可以框选图片里的目标区域，减少背景干扰。

| 使用方式 | 用户提供什么 | 系统做什么 |
| :--- | :--- | :--- |
| 中文搜商品 | 一句话描述 | 编码文本，与商品图片和商品文本表征比较 |
| 以图搜商品 | 一张商品图 | 使用整图或多区域特征检索相关商品 |
| 局部检索 | 图片和 ROI 框 | 裁出关注区域，再编码查询，聚焦该区域中的商品 |
| 带偏好查询 | 显式品类或属性 | 在融合策略中对匹配/冲突进行加减分；并非硬性过滤 |
| 结果解释 | 一次检索请求 | 返回排名、分数、区域权重、关注区域和属性匹配依据 |

“相关商品”按当前业务评测协议判断；向量相似度与精排分数用于排序，不能直接当成正确概率。模型精排的目标也会受配置指令影响，例如当前精排配置强调服饰同款匹配；跨品类使用需按业务定义复核。

### 2.2 主要输入与输出

商品目录使用 JSONL，即每行一个商品对象。`image_path` 相对目录文件所在位置，`image_sha256` 填写实际图片摘要，用于检查图片是否改变。

```json
{"id":"item_001","text":"原始商品标题","category":"家居日用","attributes":{},"evaluation_eligible":true,"image_path":"images/item_001.jpg","image_sha256":"填写该图片真实的SHA256"}
```

基础区域检索输出 `results.json` 与 `results.html`：JSON 用于程序处理，HTML 用于查看商品和匹配区域。结果包括 `rank`、`score`、整图/区域/文本分数、属性证据和 `focus_view`；运行记录另存模型配置、索引加载耗时与查询耗时。

### 2.3 检索参数：哪些可以调，分别影响什么

**命令行参数**（基础入口 `scripts/retrieve_regions.py`）：

| 参数 | 默认值 / 格式 | 通俗解释 |
| :--- | :--- | :--- |
| `--text / --image` | 查询时二选一 | 输入中文描述或图片；当前入口不同时接收两种输入 |
| `--top-k` | `10` | 返回前多少件商品；业务评测固定看前 10 件 |
| `--strategy` | `attention_fused` | 默认结合区域、整图和可用商品文本证据；另有 `global / mean / attention` 对照 |
| `--query-views` | `multi`；可选 `global` | 图片查询使用多视图还是仅整图；显式 ROI 会走裁切后的多视图处理 |
| `--roi` | `x1 y1 x2 y2`，归一化坐标 | 取值在 0–1，且左上坐标小于右下坐标；例如 `0.1 0.1 0.9 0.9` 表示保留图片中间 80% 宽高区域 |
| `--category` | 可选品类文本 | 提供明确的品类偏好，默认融合策略据此加减分 |
| `--attributes` | 属性 JSON 文件路径 | 属性名到期望值的映射；用于显式属性匹配和冲突判断 |
| `--exclude-id` | 可重复指定 | 将指定商品排除出结果 |
| `--index / --output` | 索引目录 / 新结果目录 | 查询必须对应已建索引；索引构建和结果导出均要求新目录，避免覆盖 |

**模型与区域配置**（项目固定配置值）：

| 配置项 | 当前值 | 含义 |
| :--- | :--- | :--- |
| 嵌入模型 / 向量维度 | Qwen3-VL-Embedding-2B / **2048 维** | 把图片和文字转成同一空间中的 2048 个数字，供相似度比较 |
| 嵌入推理 | `bfloat16`、`batch_size=1`、`max_length=2048`、`max_pixels=262144` | 模型数值精度、批量大小、序列与图像处理上限；`max_length` 不是向量维度 |
| 精排模型 | Qwen3-VL-Reranker-2B | 对候选配对进一步打分；独立于基础向量检索 |
| 精排推理 | `bfloat16`、`batch_size=1`、`max_length=10240` | 精排模型输入配置；图像像素范围 `4096–1843200` |
| `max_views / zoom_max_edge` | `7 / 768` | 每张图片最多保留 7 个视图，区域处理最长边为 768 像素；实际视图数由图片决定 |
| `center_fraction / tile_fraction` | `0.8 / 0.65` | 中心裁切与分块视图的比例参数 |
| `roi_padding` | `0.08` | 对目标区域增加上下文边缘的比例参数 |
| `attention_temperature` | `0.07` | 控制区域权重的集中程度，越小越偏向高相似区域 |
| `global_weight` | `0.6` | 整图与区域融合的权重；部分多查询视图融合也使用该参数 |
| `text_weight` | `0.2` | `attention_fused` 中商品文本分数权重；相应视觉分数权重为 `0.8` |
| `category_bonus / attribute_bonus` | `0.03 / 0.05` | 显式品类和属性匹配的分数调整系数，属于排序规则参数 |

这些数值是当前工程配置，不代表已通过验收的最优参数；独立实验有自己的冻结配置。来源：[嵌入模型配置](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module2-dev/configs/embedding_model.json)、[精排模型配置](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module2-dev/configs/reranker_model.json)、[区域配置](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module2-dev/configs/retrieval_regions_v1.json)。

### 2.4 可选研究能力与量化工作量

| 研究方向 | 关键结构或规模 | 当前结论 |
| :--- | :--- | :--- |
| 主体定位与分割 | GroundingDINO 检测、SAM 2.1 分割；435 张原图审计，412 次完整检测、383 次 SAM 调用 | 发现商品结构缺失、道具残留等问题，新掩码保持停用，保留整图回退 |
| 细粒度辅助 | FG-CLIP 2，全局/局部/文本特征，最高 5% 有效 patch 聚合 | 作为辅助证据，不自动进入默认方法 |
| 商品业务度量学习 | 冻结骨干，`2048→256→256` 共享投影，Multi-Similarity 困难样本学习 | 学习业务相关性；未知关系不直接当负例 |
| 双图匹配 | 12 层 DINOv2-small，`448×224` 联合输入、512 个 patch、384 维联合特征；只训练匹配头 | 已完成 7 方法、280 份排序；7,560 次真实配对、1,890 次批前向、18 个家族折头模型重放 |
| 主售修复与角色扩池 | 主售修复 22 方法 / 880 份排序；角色对照 8 方法 / 320 份排序 | 角色扩池在 fresh 开发组的 P/R/mAP/NDCG 退步，未采用 |

“主售”是图片真正要出售的商品，“道具”是搭配展示的其他物件。“家族隔离”是把同一商品家族放在同一分组，减少近似样本同时进入训练和验证造成的偏高结果。研究结果需要单独评价，不会因为代码存在就自动升级为默认策略。

</details>

## 模块 3：细粒度服饰语义理解

### 当前主线与最新回归 · 2026-12-07

默认采用 **`expanded_2`**：GroundingDINO Tiny → 原生 HQ-SAM HQ-only → 分类别评分、双视觉核验、单向去重、条件 LoRA → 0.50 难例核验 → FG-CLIP2 完整语义、服饰记忆库与 9B 双提示区域核验。保护原生及旧双核验预测，可信区域追加为连衣裙，并输出正式实例、补充候选与原因收据。

固定 **α=4、β=5、τ=0、`allow_new=true`、每图新旧补报合计最多 2 件**。保留用户明确采用记录；本次同步不训练、不调参、不回滚默认算法。

| 已知回归集 | 连衣裙 AP | AP50 | AP75 | 相对 HARD 0.50 的变化（百分点） | 上下装六项 | 补报目标记账精度 |
| :--- | ---: | ---: | ---: | :--- | :--- | ---: |
| 原 5,000 图 | **46.8361%** | **64.9437%** | **54.5082%** | **+0.2529 / +0.5191 / +0.1978** | 精确一致 | 43.01% |
| 原 1,000 图 | **45.9117%** | **66.4256%** | **51.2525%** | **−0.3064 / −0.2606 / −0.5490** | 精确一致 | 43.64% |

两批均为已曝光的**已知回归**，使用项目内实例 AP 协议，不是独立未见验收。5,000 图比父链多覆盖 17 个目标，但失去 3 个旧正确目标；1,000 图多覆盖 5 个，连衣裙三项 AP 仍下降。两批均未通过原 80% 自动条件，保留原判定。补报记账精度衡量新增覆盖的不同 GT；未获记账还可能包含重复覆盖，不能直接等同标准 AP 的误报数。

本轮复用哈希校验的检测、HQ-SAM 和语义特征，缺失的双提示核验真实执行：5,000／1,000 图分别新增 **4,770／1,000 次**核验请求，累计请求耗时 **429.93／94.96 分钟**。模型驻留最大 7.37 GiB；Ollama RSS 观测最大 20.57／19.65 GiB，不是整机峰值。官方 test 未使用。

[完整逐类对照与诊断](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module3-dev/artifacts/module3_semantic_expanded_regression_v1/report.md) · [结构化指标](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module3-dev/artifacts/module3_semantic_expanded_regression_v1/summary.json) · [当前主线](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module3-dev/docs/module3_mainline.md) · [采用配置](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module3-dev/configs/module3_selected_semantic_tiers.json)

```mermaid
flowchart TB
 A[商品服饰图像] --> B[GroundingDINO + HQ-SAM HQ-only]
 B --> C[分类别评分 / 双核验 / 去重 / 条件 LoRA]
 C --> D[0.50 难例核验父链]
 D --> P[保护原生及旧双核验实例]
 D --> E[FG-CLIP2 完整语义 + 服饰记忆库]
 E --> F[9B 双提示区域核验]
 F --> G[复核已有补报 / 追加可信区域]
 G --> H[掩码去重 / 新旧补报最多两件]
 P --> I[正式三大类实例结果]
 H --> I
 G --> J[补充候选 + 原因收据]
 style B fill:#eff6ff,stroke:#60a5fa
 style E fill:#f5f3ff,stroke:#a78bfa
 style F fill:#f5f3ff,stroke:#a78bfa
 style I fill:#ecfdf5,stroke:#34d399
```

<details>
<summary><strong>展开历史 v4 参数、流程与结果</strong></summary>

原 v4 快照保留如下，其“默认”指历史阶段。

### 历史 v4：细粒度服饰语义理解

**把服饰图片变成实例级视觉证据。** GroundingDINO + HQ-SAM HQ-only + 分类别评分；当前 v4 在已知 5,000 图上 AP 46.9318%、AP50 69.2380%，使用项目内协议。

[进入模块 3：架构、运行与证据](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/module3-dev)

<details>
<summary><strong>展开模块 3 技术详解、流程图与参数</strong></summary>

**当前默认v4：GroundingDINO → 官方原生HQ-SAM（HQ-only、原框）→ 上装/下装MLP16评分＋连衣裙质量分档线性评分。** 输入图像，输出上装、下装、连衣裙的实例轮廓、类别、框和置信评分。更新于2026-11-29，开发与采用证据来自`module3-dev`。

### 3.1 当前结果与采用依据

在同一批**已知5000张官方validation图片、8192个标注实例**上，当前v4总体AP为 **46.9318%**，AP50为 **69.2380%**。

| 三大类 | AP | AP50 | AP75 | 标注实例数 |
| :--- | ---: | ---: | ---: | ---: |
| 上装 | 52.15% | 73.81% | 57.37% | 3,637 |
| 下装 | 45.60% | 74.33% | 47.24% | 3,157 |
| 连衣裙 | 43.04% | 59.58% | 50.51% | 1,398 |

| 连衣裙指标 | 父版本v3 | 当前v4 | 变化（百分点） |
| :--- | ---: | ---: | ---: |
| AP | 42.7330% | 43.0416% | +0.3086 |
| AP50 | 59.5483% | 59.5770% | +0.0287 |
| AP75 | 50.1432% | 50.5147% | +0.3716 |

上装、下装的AP/AP50/AP75精确不变。用户接受连衣裙三项共同小幅提高，明确采用`G0_quality`为v4；原“每项增加1个百分点、轮廓改善及种子复验”的自动条件仍记录为未通过。**此次采用改变评分排序，框、mask、类别和候选集合保持原样，不代表分割轮廓或检测召回提高。** v3及原实验记录保留。

这些是项目内十个IoU阈值、101点的AP结果，非完整官方COCO协议；5000图已被开发分析，不是独立未见验收集，也不是全部32153张validation。原保留1000图与官方test继续隔离。

### 3.2 中文工程结构图

```mermaid
%%{init: {"theme":"base","themeVariables":{"primaryColor":"#eff6ff","primaryBorderColor":"#60a5fa","primaryTextColor":"#172554","secondaryColor":"#f5f3ff","tertiaryColor":"#ecfdf5","lineColor":"#64748b","fontFamily":"sans-serif"},"flowchart":{"curve":"basis","nodeSpacing":28,"rankSpacing":38}}}%%
flowchart TB
    CLI["单图和批量图片入口<br/>scripts/module3_selected.py"]
    CFG["当前默认v4配置<br/>configs/module3_selected_v4.json"]
    ACCEPT["用户采用记录与历史实验<br/>原自动判定保持未通过"]
    RELEASE["版本、证据与权重校验<br/>quality_adoption_release.py"]
    RUNTIME["图像独立推理组合<br/>dress_quality_runtime.py"]
    CORE["原框分割与分类别评分<br/>dress_quality.py · ap50_head.py"]
    MODELS["冻结的GroundingDINO Tiny<br/>原生HQ-SAM ViT-B"]
    HEADS["上装/下装MLP16<br/>连衣裙质量分档linear · 种子42"]
    OUT["逐实例预测及来源收据<br/>原图框 · mask · 类别 · 分数"]
    EVAL["独立评测与错误归因<br/>regression_metrics.py"]
    GT["GT只用于训练和评测<br/>不进入预测接口"]
    REPORT["指标表 · 分组 · 混淆 · 固定案例"]
    CLI --> RELEASE
    CFG --> RELEASE
    ACCEPT --> RELEASE
    RELEASE --> RUNTIME --> CORE
    MODELS --> CORE
    HEADS --> CORE
    CORE --> OUT --> EVAL --> REPORT
    GT --> EVAL
    classDef entry fill:#eff6ff,stroke:#60a5fa,color:#1e3a8a;
    classDef core fill:#f5f3ff,stroke:#a78bfa,color:#4c1d95;
    classDef result fill:#ecfdf5,stroke:#34d399,color:#065f46;
    class CLI,CFG,ACCEPT entry;
    class RELEASE,RUNTIME,CORE,MODELS,HEADS core;
    class OUT,EVAL,GT,REPORT result;
```

### 3.3 中文推理逻辑图

```mermaid
%%{init: {"theme":"base","themeVariables":{"primaryColor":"#eff6ff","primaryBorderColor":"#60a5fa","primaryTextColor":"#172554","secondaryColor":"#f5f3ff","tertiaryColor":"#ecfdf5","lineColor":"#64748b","fontFamily":"sans-serif"},"flowchart":{"curve":"basis","nodeSpacing":28,"rankSpacing":38}}}%%
flowchart LR
    I["输入原图"] --> D["GroundingDINO<br/>固定服饰提示"]
    D --> B["原图候选框与类别<br/>阈值0.25 同类NMS0.5 最多20实例"]
    I --> S["HQ-SAM图像编码"]
    B --> M["原框HQ-only解码<br/>每批4框 单mask"]
    S --> M
    M --> F["36维图像与区域特征"]
    I --> F
    B --> F
    F --> U["上装MLP16"]
    F --> L["下装MLP16"]
    F --> Q["连衣裙质量分档线性头"]
    U --> MIX["原检测分数和学习评分各占0.5"]
    L --> MIX
    Q --> MIX
    M --> O["三大类实例结果与收据"]
    MIX --> O
```

连衣裙质量目标是mask与同类标注的最大IoU通过0.50、0.55……0.95十个阈值的比例；训练仅使用官方train。当前采用**原框G0**，不启用5%/10%扩框、D2类别纠正或上下装mask拼接。检测提示、分辨率、候选集合与HQ-only后端保持原配置。

![当前v4主线与采用依据](https://raw.githubusercontent.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/module3-dev/artifacts/module3_quality_adoption_v4/figures/module3_quality_mainline.png)

### 3.4 已完成的开发过程

原512张train、500张开发图、5000张已知回归图，共 **6012张**，均重新运行GroundingDINO；有候选时真实执行HQ-SAM图像编码及mask解码，空检测如实保留。两进程、各两线程；同一轮内共享编码，没有用旧实验预测替代未运行图片。完整队列约 **5.47小时**，包含训练、评测和检查，早期接线另有逐图收据。

完成原框/扩框5%/扩框10%与二元/质量分档目标的六组开发对照。扩框5%在140件开发连衣裙中43件最佳IoU提高、71件降低；扩框10%为29件提高、85件降低，平均IoU/Dice均下降，因此不采用扩框。仅冻结`G0_quality`进入原5000图对照，没有根据5000图继续换方案。

原工程41项测试、实际500图GT回放（三类mask/box AP均为1）、两图真实接口核对及6012图恢复检查通过，22108份预测及checkpoint文件保持不变。GT回放是评测器自检，不是模型成绩。用户决定采用v4后，又完成 **47项相关测试与两图默认CLI真实核对**，结果与已评测候选逐实例精确一致；采用环节没有重新训练或重跑5000图。

### 3.5 环境、运行与复现资料

已验证环境：macOS ARM、Python 3.12.16、PyTorch 2.8.0、torchvision 0.23.0、Transformers 4.57.1、NumPy 2.5.3、timm 1.0.22、Pillow 12.3.0；本轮真实实验使用本机CPU。GroundingDINO缩放800/1333，HQ-SAM长边1024。设备与耗时是本轮记录，不是其他机器的性能承诺。

在`module3-dev`准备对应依赖、固定版本预训练权重和本地数据后执行：

```bash
PYTHONPATH=src:scripts python scripts/module3_selected.py /path/to/image.jpg

# 显式调用父版本作对照
PYTHONPATH=src:scripts python scripts/module3_selected.py \
  --config configs/module3_selected_v3.json \
  --output artifacts/module3_selected_v3/comparison /path/to/image.jpg
```

默认配置为`configs/module3_selected_v4.json`，默认输出为`artifacts/module3_selected_v4/predictions/`；支持一张或多张图像。统一Python入口为`quality_adoption_release.load_current_release`与`CurrentPredictor`，旧v1/v2/v3仍可显式加载。仓库保存小型评分头、清单、代码和实验汇总；原始图片、大模型权重及逐图推理缓存需按文档在本地准备。

### 3.6 下一步与资料导航

继续“预训练大模型＋服饰适配、三大类优先”。优先处理整件连衣裙错类、真实上下装搭配与缺少整件候选：同一5000图中218件没有正确达标候选，其中185件已有整件达标轮廓却类别错误。上述是可重叠的逐GT诊断，不等于一对一AP漏检数；不把自动拆分筛查当成人工确认。

**13类二级识别、语言引导局部定位、FashionAI属性识别和证据问答尚未交付；鞋包帽处于数据及工程准备阶段。**

| 入口 | 内容 |
| :--- | :--- |
| [当前主线](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module3-dev/docs/module3_mainline.md) | v4默认入口、历史版本与工程说明 |
| [当前配置](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module3-dev/configs/module3_selected_v4.json) | 已评测权重与用户采用依据 |
| [统一进度](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module3-dev/docs/module3_status.md) | 连续开发历史、当前完成状态与下一步 |
| [架构与逻辑图](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module3-dev/docs/module3_architecture.md) | 中文主线图与实验结构 |
| [v4采用报告](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module3-dev/artifacts/module3_quality_adoption_v4/report.md) | 用户决定、三项增幅、47项测试与真实入口核对 |
| [6012图完整实验](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module3-dev/artifacts/module3_dress_quality_v2/report.md) | 六组开发表、5000图指标、失败案例与运行收据 |
| [上一轮D1实验](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module3-dev/artifacts/module3_dress_repair_v1/report.md) | v3连衣裙线性评分与D2对照 |
| [本次上传清单](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module3-dev/docs/module3_upload_inventory_20261129.json) | 代码、数据清单、指标、图表与本地保留项 |

</details>


</details>

## 评测指标与实际结果

下列展开内容保留 2026-11-04 的模块 1/2 指标与历史实验口径；模块 2 后续开发说明见其分支，模块 3 当前 v4 结果见上方模块入口。不同版本与数据集分别报告。

<details>
<summary><strong>展开：历史六指标、基线、数据规模与运行收据</strong></summary>

本节下方保留截至 **2026-11-04** 的内容生成与检索指标口径和 **2026-10-19—11-04 双周报**记录。模块三最新v4结果单独见上方3.1节（2026-11-29同步）。目标值回答“希望做到什么”，实验结果回答“这一版、这一组样本实际表现如何”，工程检查回答“代码和历史结果是否能按既定口径复核”。

### 评测目标

| 模块 | 指标 | 目标 | 当前状态 |
| :--- | :--- | :--- | :--- |
| 内容生成 | 文案相关度 | **≥80%** | 正式验收待完成，未公开最终通过率 |
| 内容生成 | 文案通顺度 | **≥85%** | 正式验收待完成，未公开最终通过率 |
| 商品检索 | P@10 | **≥60%，硬目标** | 首次盲测总体下界超过 60%，图片分组未过；第二次总体未过 |
| 商品检索 | R@10 | **尽量 ≥85%，偏好目标** | 两次盲测所列候选总体下界超过 85%；图片分组仍需分别看 |
| 商品检索 | mAP / NDCG@10 / MRR / Hit@1 | 与完整基线比较，同时观察变化 | 当前配置未为这四项指定统一绝对通过线 |

模块 2 当前目标来自[目标配置](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module2-dev/configs/module2_current_target.json)。历史 70% 召回协议保留用于旧结果回放，当前偏好目标为 85%。评估还需与 `global`（整图基线）、`region_title`（区域与标题基线）比较，分别报告总体、文本和图片结果。

### 六项检索指标

| 指标 | 通俗解释 | 计算或读法 |
| :--- | :--- | :--- |
| **P@10，前十准确率** | 前 10 个推荐里，有多少是相关商品？ | 前 10 名相关数 ÷ **固定 10**；6 件相关就是 60% |
| **R@10，前十召回率** | 商品库里所有相关商品，有多少进入前 10？ | 前 10 名相关数 ÷ **完整图库相关商品数**；不能只拿候选池当分母 |
| **mAP，平均精度均值** | 相关商品整体有没有排在前面？ | 在完整排序中计算各查询的 AP，再求平均；仓库字段名为 `ap` |
| **NDCG@10，前十排序质量** | 前 10 个结果的顺序好不好？ | 靠前的相关商品权重更高，并相对理想排序归一化 |
| **MRR，首个相关结果排名** | 用户通常要看几项才遇到第一个相关商品？ | 首个相关商品排名的倒数，再对查询求平均；首个在第 2 名时为 0.5 |
| **Hit@1，首位命中率** | 第一件推荐是不是相关商品？ | 第一名相关的查询数 ÷ 查询总数 |

这些指标在下表统一乘以 100，以百分比展示；它们关注的角度不同。例如，图库中有 8 件相关商品，前 10 名命中 6 件，则 P@10=60%、R@10=75%。若图库有 20 件相关商品，前 10 名最多只能召回其中 10 件，单条查询的 R@10 上限就是 50%。因此应结合图库规模、相关商品数量和查询构成理解结果。

### 两轮独立 AI 盲测

两轮测试均先冻结 AI 评价标签，再运行候选方法。以下范围是**未知 AI 标签补全下的计算上下界**：某些关系暂时无法确定是否相关，代码在保留这些未知项的情况下计算可能范围。例如 `63.83–71.00` 表示可能的计算范围，而非均值加减误差。各指标分别求界，不能把一行的所有上界当作同一次标签补全的联合成绩。

**第一次：300 件商品、60 条查询。** 候选方法为 `business_cross20_text_described20_image`。

| 分组 / 方法 | P@10 | R@10 | mAP | NDCG@10 | MRR | Hit@1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 总体 · 候选 | 63.83–71.00 | 89.06–94.71 | 77.86–87.11 | 80.70–89.40 | 85.00–89.96 | 81.67–86.67 |
| 总体 · 整图基线 `global` | 54.17–59.67 | 72.30–82.42 | 66.50–76.50 | 68.59–78.65 | 79.51–86.09 | 71.67–80.00 |
| 总体 · 区域标题基线 `region_title` | 57.50–63.67 | 76.52–85.71 | 70.77–80.51 | 72.41–81.94 | 82.17–88.12 | 76.67–83.33 |
| 文本 · 候选 | 84.33–90.00 | 94.33–97.25 | 95.32–98.44 | 95.90–98.10 | 100.00 | 100.00 |
| 图片 · 候选 | 43.33–52.00 | 82.73–91.99 | 60.41–75.78 | 65.50–80.70 | 70.00–79.92 | 63.33–73.33 |

这一轮总体 P/R 的下界达到当前目标，但图片 P@10 即使取上界也不足 60%。总体平均值不能代替图片检索分组的结论。

**第二次：96 件商品、24 条查询。** 所列候选方法为 `grounded_whole_zoom_union`，表示整图与放大上下文联合的候选流程。

| 分组 / 方法 | P@10 | R@10 | mAP | NDCG@10 | MRR | Hit@1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 总体 · 候选 | 49.58–54.17 | 89.80–94.86 | 73.14–77.11 | 75.05–77.07 | 75.60–78.03 | 70.83–75.00 |
| 总体 · 整图基线 `global` | 49.17–54.17 | 88.08–94.91 | 67.63–71.05 | 71.45–75.53 | 70.14–73.06 | 58.33–62.50 |
| 总体 · 区域标题基线 `region_title` | 49.58–54.58 | 88.94–95.77 | 70.73–74.03 | 73.76–77.44 | 75.00–76.04 | 66.67 |
| 文本 · 候选 | 59.17–65.83 | 91.32–91.44 | 84.71–90.16 | 86.73–89.98 | 88.69–92.86 | 83.33–91.67 |
| 图片 · 候选 | 40.00–42.50 | 87.78–100.00 | 61.57–64.05 | 63.36–64.17 | 62.50–63.19 | 58.33 |

这一轮总体 R@10 下界达到 85% 偏好目标，但总体 P@10 上界仍低于 60%。图片 P@10 仍是主要短板；文本区间跨越 60%，也不能据此判为确定通过。

两个测试的商品库、查询和候选版本不同，不能将两张表当成同一测试集上的连续版本增益。区间来自 AI 标签计算，不是置信区间或人工验收准确率；当前人工标签数为 **0**，正式验收指标为 **null**。两轮测试集均已使用（`consumed`），后续不能再次称为新的独立盲测。完整分模态基线与代码映射见[六指标明细](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module2-dev/docs/weekly_metrics.md)。

<details>
<summary><strong>展开：双图融合与角色扩池开发实验（六指标）</strong></summary>

A/tune 为调参开发组，B/regression 为回归开发组，C/fresh 为已曝光的新开发组；三组均不是新的独立盲测。A/B 各 16 查询（8 文本 + 8 图片），C 为 8 图片查询；图库各 315 件，C 与 A 共用图库。开发关系合计 12,600 条，不按方法数重复累加。

| 方法 / 开发组 | P@10 | R@10 | mAP | NDCG@10 | MRR | Hit@1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 双图融合 · A/tune | 82.50–91.88 | 39.88–56.89 | 75.90–87.46 | 85.65–95.57 | 100.00 | 100.00 |
| 双图融合 · B/regression | 71.88–86.88 | 37.94–61.36 | 70.73–89.72 | 75.92–93.32 | 87.50–96.88 | 81.25–93.75 |
| 双图融合 · C/fresh | 55.00–78.75 | 39.55–56.25 | 47.31–67.84 | 57.44–82.14 | 79.17–100.00 | 62.50–100.00 |
| 角色扩池 · A/tune | 81.88–90.62 | 38.98–55.61 | 74.43–85.83 | 84.98–93.19 | 96.88 | 93.75 |
| 角色扩池 · B/regression | 70.62–84.38 | 36.93–60.50 | 68.87–90.32 | 74.33–94.09 | 86.46–100.00 | 81.25–100.00 |
| 角色扩池 · C/fresh | 43.75–67.50 | 30.04–47.21 | 42.37–60.75 | 50.20–71.12 | 84.38–87.50 | 75.00 |

双图融合对应 `business_joint_attention_fusion`，角色扩池对应 `expanded_pool_role_sort`。角色扩池在 fresh 的 P/R/mAP/NDCG 相对原始候选与排序对照严格退步，因此不采用。区间有重叠时，应查看同一批未知标签下的配对比较，不能仅用区间端点相减认定提升。OOF（各折验证预测拼接）用于开发诊断，默认方法未升级。

</details>

### 工程验证、证据规模与推理耗时

| 项目 | 已记录数值 | 统计口径 |
| :--- | :--- | :--- |
| 精选 Python 文件 | 102 个 | 模块 2 首次代码发布的功能、依赖与测试文件 |
| 单元 / 集成测试 | 101 项 / 13 项通过 | 首次发布验证记录，非本次文档修改重新运行的测试 |
| 完整排序回放 | 11 组、1,756 份一致 | 两轮盲测 180+96，双图 280，角色 320，主售修复 880 |
| 两轮盲测标签关系 | 18,000 / 2,304 条 | 未知项分别 59 / 16 条，保留 `null` |
| 授权回放证据 | 32,904 条去重 AI 关系，约 252 KB 压缩数据 | 不包含原始大型图库或模型；相同关系和排序不重复累计 |
| 2026-11-01 文本 / 图片编码 | 2.422 / 4.288 秒 | Apple M4 Pro 48 GiB、MPS 历史单次编码记录 |
| 2026-11-01 单对精排 | 1.544 秒 | 完整 Qwen 精排的一次配对评分，不含模型加载 |
| 2026-11-04 文本 / 图片编码 | 2.799 / 4.550 秒 | 第二次 Mac MPS 单次运行检查 |
| 2026-11-04 单对精排 | 1.592 秒 | 第二次单对评分记录，不含模型加载 |

以上秒数是单次模型调用记录，不是端到端 Top-10 查询时延、平均吞吐量或 P50/P95（50%/95% 请求可在该时间内完成）。完整查询还可能包含索引加载、多视图编码、候选精排和结果导出。两次单次计时也不足以证明性能变快或变慢。

模块 2 的 `query_and_search_seconds_excluding_model_and_index_load` 记录查询编码和检索耗时，排除模型/索引加载；`index_load_seconds_including_hash_verification` 单独记录索引加载与摘要校验。模块 1 将模型加载写入 `loading.json`，生成和重试耗时写入逐商品记录。

数据来源：[运行收据](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module2-dev/evidence/runtime_receipts.json)、[证据来源与计数](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module2-dev/evidence/provenance.json)、[首次发布验证记录](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module2-dev/release/verification.json)。历史回放重算已有排序的指标，不重新运行视觉模型；工程检查通过和业务质量通过分别报告。

</details>

## 环境与快速开始

先进入对应开发分支，再按其 README 准备环境和模型；各模块的 Python / Transformers 版本分别管理。

<details>
<summary><strong>展开：各模块环境、输入示例与运行命令</strong></summary>

### 4.1 各模块分别准备环境

| 项目 | 模块 1：内容生成 | 模块 2：商品检索 |
| :--- | :--- | :--- |
| 分支 | `shz-dev` | `module2-dev` |
| Python | 已验证 3.11 | 使用 3.12；工程声明 `>=3.12,<3.15` |
| PyTorch | `2.9.1+cu128` | `2.8.0`，torchvision `0.23.0` |
| Transformers / Accelerate | `5.3.0 / 1.15.0` | `4.57.1 / 1.12.0` |
| 其他主要依赖 | BitsAndBytes `0.50.2` | qwen-vl-utils `0.0.14`、NumPy `2.5.3`、Pillow `12.3.0` |
| 设备记录 | 已验证 RTX 4060 Laptop，8 GB 显存 | 支持 Apple MPS / CUDA；Mac 历史记录见上表 |
| 权重位置 | `models/Qwen3.5-4B/` | `.models/<模型仓库名称>/` |
| 外部组件 | 本地模型文件 | 真实检索入口需设置 Ollama；历史回放无需 Ollama 或 GPU |

两套依赖版本不同，请分别建立虚拟环境。设备记录是已验证环境，不是最低配置承诺。模型权重、原图、向量缓存和完整本地特征库不随仓库分发；运行真实模型时按对应分支说明准备。

### 4.2 模块 1：先检查输入，再生成一条

在仓库根目录运行以下命令。先准备本地 Qwen3.5-4B 权重和官方格式的商品 JSON，再用实际文件路径替换示例路径。生成环境的版本与安装步骤见[模块一使用说明](docs/copywriting_human_evaluation.md)。

```bash
# 检查输入
python scripts/test_copywriting_batch.py run --samples path/to/products.json --dry-run

# 生成一条文案
python scripts/test_copywriting_batch.py run --samples path/to/products.json --model-dir models/Qwen3.5-4B --run-dir outputs/copywriting_demo --quantization 4bit --compact-prompt --use-cache --max-tokens 384 --limit 1

# 导出浏览器可打开的文案展示页
python scripts/show_copywriting_results.py outputs/copywriting_demo --html outputs/copywriting_demo/results.html
```

批量生成时可提高 `--limit` 或省略此参数。每条 JSON 记录的 `result` 包含标题、详情和核心卖点，`validation` 保存自动诊断结果。

人工评测先用 **20 条开发样本**校准评分流程，再用**冻结的 30 条独立样本**做正式评测。3C 数码、服饰穿搭、家居日用各 10 条，按原始属性逐条打分。相关度要求至少 **24/30**，通顺度要求至少 **26/30**。当前状态为待正式验收。生成评测表、冻结样本和汇总评分的命令见[两维人工评测流程](docs/copywriting_human_evaluation.md)。

### 4.3 模块 2：无需模型，先复核历史结果

切换到 `module2-dev`，在分支根目录执行：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,retrieval]'

# 小型夹具验证代码；精简证据重算历史六指标
python -m pytest -q
python scripts/replay_weekly.py
python -m pytest -q integration_tests
```

这组命令只验证代码和历史回放证据。若要执行包含全部静态检查的 `python scripts/check_quality.py`，还需 Node.js；远端 CI 使用 Node 22。

### 4.4 模块 2：准备自己的图片，运行真实检索

在模块 2 环境中安装检索依赖、设置好 Ollama，并准备固定版本模型与商品目录：

```bash
python -m pip install -e '.[retrieval]'
python scripts/download_models_mac.py
export MULTIMODAL_DEVICE=mps
# CUDA 环境将上一行改为 export MULTIMODAL_DEVICE=cuda

# 先按 2.2 节格式准备 data/catalog/products.jsonl 和图片
python scripts/retrieve_regions.py build --dataset data/catalog/products.jsonl --index data/index_regions
python scripts/retrieve_regions.py search --index data/index_regions --text '双层壁挂调料架' --top-k 10 --output artifacts/query_text
python scripts/retrieve_regions.py search --index data/index_regions --image data/catalog/images/item_001.jpg --roi 0.1 0.1 0.9 0.9 --output artifacts/query_roi
```

真实运行不会静默退回 CPU。上述是基础区域检索入口；可选后排序查看 `scripts/retrieve_postrank.py --help`。常驻 HTTP 页面、历史业务学习和角色实验还需要原有完整特征库、冻结协议与相关数据，不能只靠公开回放包启动。详见[模块 2 运行说明](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module2-dev/README.md)与[复现文档](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module2-dev/docs/reproduction.md)。

### 4.5 模块 3：运行当前v4

切换到`module3-dev`，按该分支说明准备固定版本的GroundingDINO和原生HQ-SAM权重、数据与依赖；使用Python 3.12环境。本轮CPU实验配置与v4入口见上方3.5节。预训练权重与原图不随仓库分发，小型服饰评分头和汇总证据随开发分支保存。

```bash
PYTHONPATH=src:scripts python scripts/module3_selected.py /path/to/image.jpg
```

</details>

## 当前进展与后续重点

| 方向 | 已具备的能力 | 接下来需要解决的问题 |
| :--- | :--- | :--- |
| 内容生成 | 三类中文内容、品类适配、属性规则、局部修复、批量与续跑 | 完成独立样本质量评分，报告相关度/通顺度与分品类结果 |
| 多模态检索 | 文本/图片/ROI、区域解释、独立模型精排、历史评测回放 | 提高图片查询 P@10，在新的独立数据上检验当前业务目标 |
| 主体与业务学习 | 检测/分割适配、双图匹配、主售/道具对照 | 改进结构保留和语义核验；对有退步的方法继续保留原策略 |
| 服饰语义理解 | 默认 expanded_2、语义记忆库与双提示核验、原5000/1000图回归、正式与补充双出口 | 优先整件连衣裙错类与候选补检；后续接入13类识别、鞋包帽及属性问答 |
| 性能与交付 | Mac MPS/CUDA 路径、单次真实推理记录、单元/集成验证 | 用明确的硬件、样本和冷热启动条件补充端到端时延与吞吐统计 |


## 开发与许可

复现时保留分支、配置、模型 revision、数据范围与设备信息；新实验另存运行目录。跨模块改动可在集成分支验证，再核对对应模块的结果与回归记录。

项目代码采用 [MIT License](LICENSE)。使用外部模型或数据时，请同时查阅其各自许可。

---

[内容生成](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/shz-dev) · [商品检索](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/module2-dev) · [服饰理解](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/module3-dev) · [合并实验](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/experiment/module1-module2-merge) · [增量集成](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/integrate/module1-update) · [MIT License](LICENSE)
