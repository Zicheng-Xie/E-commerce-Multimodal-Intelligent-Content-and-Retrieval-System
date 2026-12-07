<div align="center">

<sub><b>MULTIMODAL E-COMMERCE / 03 / EXPANDED REGION VERIFICATION</b></sub>

# Fine-grained Fashion Understanding

**从服饰图像到实例轮廓、类别、可信补报与可追溯收据**

<samp>GroundingDINO · HQ-SAM · FG-CLIP2 · Conditional LoRA · Qwen3.5-9B</samp>

[最新回归](#当前主线与最新回归--2026-12-07) · [运行入口](#运行与复现) · [工程交付](#本次同步范围)

</div>

---

## 当前主线与最新回归 · 2026-12-07

默认采用 **`expanded_2`**：GroundingDINO Tiny → 原生 HQ-SAM HQ-only → 分类别评分、双视觉核验、单向去重、条件 LoRA → 0.50 难例核验 → FG-CLIP2 完整语义、服饰记忆库与 9B 双提示区域核验。保护原生及旧双核验预测，可信区域追加为连衣裙，并输出正式实例、补充候选与原因收据。

固定 **α=4、β=5、τ=0、`allow_new=true`、每图新旧补报合计最多 2 件**。保留用户明确采用记录；本次同步不训练、不调参、不回滚默认算法。

| 已知回归集 | 连衣裙 AP | AP50 | AP75 | 相对 HARD 0.50 的变化（百分点） | 上下装六项 | 补报目标记账精度 |
| :--- | ---: | ---: | ---: | :--- | :--- | ---: |
| 原 5,000 图 | **46.8361%** | **64.9437%** | **54.5082%** | **+0.2529 / +0.5191 / +0.1978** | 精确一致 | 43.01% |
| 原 1,000 图 | **45.9117%** | **66.4256%** | **51.2525%** | **−0.3064 / −0.2606 / −0.5490** | 精确一致 | 43.64% |

两批均为已曝光的**已知回归**，使用项目内实例 AP 协议，不是独立未见验收。5,000 图比父链多覆盖 17 个目标，但失去 3 个旧正确目标；1,000 图多覆盖 5 个，连衣裙三项 AP 仍下降。两批均未通过原 80% 自动条件，保留原判定。补报记账精度衡量新增覆盖的不同 GT；未获记账还可能包含重复覆盖，不能直接等同标准 AP 的误报数。

本轮复用哈希校验的检测、HQ-SAM 和语义特征，缺失的双提示核验真实执行：5,000／1,000 图分别新增 **4,770／1,000 次**核验请求，累计请求耗时 **429.93／94.96 分钟**。模型驻留最大 7.37 GiB；Ollama RSS 观测最大 20.57／19.65 GiB，不是整机峰值。官方 test 未使用。

[完整逐类对照与诊断](artifacts/module3_semantic_expanded_regression_v1/report.md) · [结构化指标](artifacts/module3_semantic_expanded_regression_v1/summary.json) · [当前主线](docs/module3_mainline.md) · [采用配置](configs/module3_selected_semantic_tiers.json)

## 当前推理链路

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

## 运行与复现

准备固定版本权重、依赖与所需证据文件后，在 `module3-dev` 根目录执行：

```bash
PYTHONPATH=src:scripts python scripts/module3_selected.py /path/to/image.jpg
```

不传 `--config` 时优先读取 `configs/module3_selected_semantic_tiers.json`。正式结果和低置信补充候选分开保存，路径与收据按 CLI 的配置及 `--output` 参数核对。当前链路还需要 FG-CLIP2、两路视觉特征及 Ollama 的 `qwen3.5:9b-q8_0`；旧 v4 仍可显式使用 `--config configs/module3_selected_v4.json`。

[完整环境与版本历史](docs/module3_mainline.md) · [expanded_2 采用与工程验证](docs/module3_semantic_expanded_adoption.md) · [中文工程架构](docs/module3_architecture.md)

## 本次同步范围

同步模块三代码、配置、测试、轻量学习头、实验 JSON / CSV、协议、汇报与复现材料。原始数据图片、完整预训练权重及未纳入清单的逐图掩码和特征缓存仍留在本地；clone 后需按文档准备这些依赖，清单引用不表示大文件已上传。

本次重新执行最新回归相关四个测试文件：**34 项通过**。原采用阶段 **241 项测试、4,596 张缓存回放、3 张真实默认入口检查与恢复核验**属于原工程记录，分别保留。没有重新运行大规模模型实验。

[本次上传清单](docs/module3_upload_inventory_20261207.json) · [统一进度](docs/module3_status.md) · [最新完整报告](artifacts/module3_semantic_expanded_regression_v1/report.md)

## 历史 v4 与早期实验

<details>
<summary><strong>展开：原 2026-11-29 v4 架构、参数与评测（历史版本）</strong></summary>

下方是原 v4 快照，其中“当前”“默认”均指当时版本；最新主线及回归以上方 `expanded_2` 为准。

<div align="center">
<sub><b>MULTIMODAL E-COMMERCE &nbsp; / &nbsp; 03 / FASHION UNDERSTANDING</b></sub>

# Fine-grained Fashion Understanding

**从服饰原图，到每件衣服的轮廓、类别与评分**

<samp>GroundingDINO Tiny · HQ-SAM ViT-B · Class-specific Scoring · v4</samp>

<p><a href="#quickstart">单图推理</a> · <a href="#evaluation">结果</a> · <a href="#architecture">架构</a> · <a href="#experiments">实验</a> · <a href="#roadmap">下一步</a></p>
</div>

---


对**上装、下装和连衣裙**做实例分割。冻结检测与分割骨干，使用分类别轻量评分头调整候选排序；输出每个实例的原图框、mask、类别、分数与来源收据。

<table>
<tr><th>AP · v4</th><th>AP50 · v4</th><th>已知回归集</th></tr>
<tr><td align="center"><b>46.9318%</b></td><td align="center"><b>69.2380%</b></td><td align="center"><b>5,000 图 / 8,192 实例</b></td></tr>
</table>

项目内 AP 协议，数据已用于开发分析；完整评测范围与采用依据见下文。当前版本更新：**2026-11-29**。

```mermaid
%%{init: {"theme":"base","themeVariables":{"fontFamily":"sans-serif","lineColor":"#64748b"}}}%%
flowchart LR
 A["服饰原图"] --> B["GroundingDINO<br/>候选框 + 类别"] --> C["HQ-SAM HQ-only<br/>原框实例分割"] --> D["分类别评分头<br/>MLP16 / 质量分档"] --> E["框 · mask · 类别 · 分数"]
 style B fill:#eff6ff,stroke:#60a5fa,color:#1e3a8a
 style C fill:#f5f3ff,stroke:#a78bfa,color:#4c1d95
 style D fill:#f5f3ff,stroke:#a78bfa,color:#4c1d95
 style E fill:#ecfdf5,stroke:#34d399,color:#065f46
```

<a id="quickstart"></a>
## 对自己的图片做推理

切换到 `module3-dev`，按[当前主线文档](docs/module3_mainline.md)准备对应依赖和固定预训练权重，在项目根目录执行：

```bash
PYTHONPATH=src:scripts python scripts/module3_selected.py /path/to/image.jpg
```

默认读取 `configs/module3_selected_v4.json`，结果写入 `artifacts/module3_selected_v4/predictions/`。可传入一张或多张图片；检查逐实例结果与来源收据。小型评分头、配置和汇总随仓库保存，原始图片、大模型权重和推理缓存按文档在本地准备。

<details>
<summary><strong>展开：已验证环境、分辨率、Python 接口与 v3 对照命令</strong></summary>

## 运行与复现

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

</details>

<a id="evaluation"></a>
## 评测快照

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


![当前v4主线与采用依据](https://raw.githubusercontent.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/module3-dev/artifacts/module3_quality_adoption_v4/figures/module3_quality_mainline.png)

*仓库中的 v4 主线与采用依据图；完整数字见 [v4 报告](artifacts/module3_quality_adoption_v4/report.md)。*

<a id="architecture"></a>
## 模型与参数

| 组件 | 当前设置 | 职责 |
| :--- | :--- | :--- |
| 检测 | GroundingDINO Tiny；800 / 1333 | 固定服饰提示生成候选 |
| 候选过滤 | 阈值 0.25；同类 NMS 0.5；最多 20 实例 | 保持当前候选与类别策略 |
| 分割 | 原生 HQ-SAM ViT-B；长边 1024；每批 4 框 | 原框、HQ-only、单 mask |
| 上下装评分 | 36 维特征 → MLP16 | 分类别学习评分 |
| 连衣裙评分 | 质量分档线性头；seed 42 | `G0_quality`，原框方案 |
| 融合 | 检测 / 学习评分各 0.5 | 调整分数与排序 |

<details>
<summary><strong>展开：完整系统架构、实例数据流与质量目标</strong></summary>

## 系统架构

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

## 推理流水线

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

</details>

<a id="experiments"></a>
<details>
<summary><strong>展开：6 组开发对照、6,012 图真实推理与测试记录</strong></summary>

## 实验与采用记录

原512张train、500张开发图、5000张已知回归图，共 **6012张**，均重新运行GroundingDINO；有候选时真实执行HQ-SAM图像编码及mask解码，空检测如实保留。两进程、各两线程；同一轮内共享编码，没有用旧实验预测替代未运行图片。完整队列约 **5.47小时**，包含训练、评测和检查，早期接线另有逐图收据。

完成原框/扩框5%/扩框10%与二元/质量分档目标的六组开发对照。扩框5%在140件开发连衣裙中43件最佳IoU提高、71件降低；扩框10%为29件提高、85件降低，平均IoU/Dice均下降，因此不采用扩框。仅冻结`G0_quality`进入原5000图对照，没有根据5000图继续换方案。

原工程41项测试、实际500图GT回放（三类mask/box AP均为1）、两图真实接口核对及6012图恢复检查通过，22108份预测及checkpoint文件保持不变。GT回放是评测器自检，不是模型成绩。用户决定采用v4后，又完成 **47项相关测试与两图默认CLI真实核对**，结果与已评测候选逐实例精确一致；采用环节没有重新训练或重跑5000图。

</details>

<a id="roadmap"></a>
## Roadmap 与证据导航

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


---

[项目首页](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/main) · [内容生成](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/shz-dev) · [商品检索](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/module2-dev) · [合并实验](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/experiment/module1-module2-merge) · [增量集成](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/integrate/module1-update) · [MIT License](LICENSE)

</details>
