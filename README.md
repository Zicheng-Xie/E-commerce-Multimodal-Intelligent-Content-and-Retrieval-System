<div align="center">

<sub><b>MULTIMODAL E-COMMERCE / 03 / FASHION VISION</b></sub>

# Fine-grained Fashion Understanding

**看见服饰轮廓，核验候选质量，让每次改进都能追溯。**

<samp>GroundingDINO · HQ-SAM · FG-CLIP2 · Quality Heads · LoRA</samp>

[能力与成果](#results) · [技术架构](#architecture) · [快速开始](#quickstart) · [参数与模型](#stack) · [验证与限制](#validation) · [文档](#documentation)

</div>

![模块三技术主线：C、U2、B1与上装独立评分](assets/module3/overview.svg)

当前默认是 **B1＋上装专用质量评分**：先完整执行已采用的 C、U2 与 B1 父链，再只更新上装分数。下装、连衣裙及补充候选保留 B1 输出；旧入口与冻结配置可独立回退。最新入口为 `scripts/module3_predict.py`，读取 `configs/module3_selected_classwise.json`。

| 实例理解 | 类别独立优化 | 工程可追溯 |
| :--- | :--- | :--- |
| 上装 / 下装 / 连衣裙；框、mask 与评分 | 上装重新评分；下装边界窄带；连衣裙质量与候选修复 | 冻结配置、正式 / 补充双出口、逐图收据与历史回退 |

<a id="results"></a>
## 结果快照 · 2026-12-15

| 已知回归集 | 类别 | mask AP | AP50 | AP75 |
| :--- | :--- | ---: | ---: | ---: |
| 原 5,000 图 | 上装 | 60.1466% | 82.1678% | 66.7449% |
| 原 5,000 图 | 下装 | 52.1193% | 78.2103% | 55.4918% |
| 原 5,000 图 | 连衣裙 | 56.9837% | 80.1352% | 65.5150% |
| 原 1,000 图 | 上装 | 62.6373% | 82.6464% | 70.3718% |
| 原 1,000 图 | 下装 | 49.6128% | 76.7608% | 51.2822% |
| 原 1,000 图 | 连衣裙 | 56.2497% | 81.5387% | 61.3386% |

同一固定配置应用于两批已知回归；数值直接取自[当前采用配置](configs/module3_selected_classwise.json)。相对父版本的变化与取舍见验证部分，完整六行对照见[按类别结果](docs/module3_upper_lower_classwise_results.md)。

<a id="latest-experiment"></a>
## 最新实验状态 · 2026-12-16

本地又完成了一轮**下装独立补检**的开发阶段验证。固定候选在 500 张开发图上将下装 AP／AP50／AP75 提高 **2.2164／2.8203／2.3293** 个百分点，新增预测 71 条，其中 14 条命中、57 条误报，补报精度为 **19.72%**。这组结果仍属于开发集证据，尚未替换当前默认主线。

5,000 图正式回归已按同一冻结规则启动，当前收据显示完成 **1,640／5,000** 张。为保护本地存储余量，任务在 28 GB 余量阈值处暂停，因而本轮没有宣称正式回归通过。紧凑收据、规则、开发结果和暂停原因已上传，逐图捕获、特征缓存和运行日志继续保留本地。

[补检研究说明](docs/module3_lower_prompt_study.md) · [冻结规则](artifacts/module3_lower_prompt_v1/selected.json) · [开发集摘要](artifacts/module3_lower_prompt_v1/development_added_precision.json) · [当前进度](artifacts/module3_lower_prompt_v1/progress.json)

<a id="architecture"></a>
## 从图像到实例结果

```mermaid
%%{init: {"theme":"base","themeVariables":{"fontFamily":"sans-serif","lineColor":"#64748b","primaryTextColor":"#172554"},"flowchart":{"curve":"basis","rankSpacing":38}}}%%
flowchart TB
 I["输入服饰图像"] --> C["C · 连衣裙质量与修复<br/>GroundingDINO · HQ-SAM · 语义核验 · LoRA"]
 C --> U["U2 · 上下装质量评分<br/>冻结权重与混合比例"]
 U --> B["B1 · 下装原框修复<br/>仅替换轮廓窄带"]
 B --> H["上装专用质量评分<br/>IoU / P50 / P75 → 联合质量"]
 H --> O["正式实例<br/>类别 · 框 · mask · 分数"]
 B --> P["保护下装 / 连衣裙<br/>完整预测字段保持"] --> O
 C --> S["补充候选 + 来源收据"]
 GT["标注只用于训练与离线评测"] -.-> E["已知回归 / 类别保护检查"]
 O --> E
 classDef blue fill:#eff6ff,stroke:#60a5fa,color:#1e3a8a;
 classDef violet fill:#f5f3ff,stroke:#a78bfa,color:#4c1d95;
 classDef green fill:#ecfdf5,stroke:#34d399,color:#065f46;
 class I,U blue;
 class C,B,H violet;
 class O,P,S green;
```

| 阶段 | 技术机制 | 改动范围 |
| :--- | :--- | :--- |
| **C · 连衣裙** | 完整语义、服饰记忆库、9B 双提示核验、质量头和候选 LoRA 修复 | 原框 G0 / R1 / R2 候选质量选择；正式与补充结果分流 |
| **U2 · 质量评分** | 分类别 MLP32；IoU 与两档质量目标 | 冻结父链的上下装评分 |
| **B1 · 下装** | 原生 HQ-SAM 原框单次 mask 提示修复 | 只替换原轮廓窄带；其他实例字段保持 |
| **U-A · 上装** | 使用 U2 上装头三个输出，联合质量与 B1 分数混合 | 只写回原位置的上装分数；下装、连衣裙和补充候选保护 |

**设计原则：**评分改进只解释排序收益；掩码修复单独报告 IoU、Dice 与边界 F1。完整 C 的成绩来自质量评分与候选修复共同作用，不把全部增益归因于 LoRA。

<a id="quickstart"></a>
## 对自己的图片推理

```bash
PYTHONPATH=src:scripts PYTORCH_ENABLE_MPS_FALLBACK=1 \
  .venv-mac/bin/python scripts/module3_predict.py /path/to/image.jpg \
  --output artifacts/module3_user_run
```

在 `module3-dev` 根目录执行，`--output` 为必填参数，请为新实验使用独立目录。正式预测、补充预测与 JSON 收据分别保存；默认入口拒绝覆盖已有结果。需先按[主线说明](docs/module3_mainline.md)准备依赖、固定权重、学习头和本地证据文件；clone 后的源码与报告不等于完整模型环境已就绪。

<details>
<summary><strong>展开：按版本回退与运行入口</strong></summary>

| 入口 | 对应版本 | 作用 |
| :--- | :--- | :--- |
| `scripts/module3_predict.py` | **当前：B1＋上装专用评分** | 推荐从这里开始；`--output` 必填 |
| `scripts/module3_infer.py` | B1 下装边界带修复 | 回退上装专用评分 |
| `scripts/module3_main.py` | C＋U2 | 回退 B1 下装修复 |
| `scripts/module3_current.py` | C 组质量与候选修复 | 回退 U2 评分 |
| `scripts/module3_selected.py` | 历史语义扩候选及更早版本 | 历史复现，保留原配置 |

回退时保持原配置和输出路径隔离，避免覆盖历史收据。精确用法见各脚本 `--help`。

</details>

<a id="stack"></a>
## 模型、参数与资源

| 层 | 当前配置 / 参数 | 含义 |
| :--- | :--- | :--- |
| 基础检测与分割 | GroundingDINO Tiny · 原生 HQ-SAM ViT-B / HQ-only | 固定预训练骨干，服饰三大类优先 |
| C 组候选适配 | rank 8 LoRA；质量头；seed 42；准入 0.50 | 原框候选修复与质量选择；补报总上限两件 |
| C 组训练记录 | 868 图 / 873 目标；5 轮 / 550 次更新；47,104 可训练参数 | 该轮 LoRA 实际规模，非全模型训练 |
| U2 父链评分 | 上装混合 0.75，下装 0.50 | 保留冻结父链，后续 U-A 仅再次更新上装 |
| B1 边界带 | 图像短边 0.5%，至少 2 像素 | 仅下装轮廓附近替换 |
| U-A 联合质量 | IoU / P50 / P75 权重 **0.50 / 0.25 / 0.25** | 与 B1 上装分数各占 0.50 |
| 推理环境 | Python 3.12 · PyTorch · Transformers · macOS MPS / CPU 路径 · Ollama | 固定外部权重与依赖另行准备；设备记录按实验分别阅读 |
| 存储保护 | 25 GB 可用余量底线；拒绝覆盖历史输出 | 不保存大型图像编码缓存 |

<a id="validation"></a>
## 验证、收益与仍待解决的问题

两批均为已曝光的**已知同图回归**，使用项目实例 AP 评测器；不是独立未见确认，也不是完整官方 COCO 协议。新确认集在既定商品组隔离条件下尚未获得足量样本，官方 test 未使用。

相对 B1，上装 AP／AP50／AP75 在 5,000 图增加 **0.3672／0.1446／0.3820** 个百分点，在 1,000 图增加 **0.2680／0.1637／0.3272** 个百分点；后者 AP 增幅低于计划的 0.30 个百分点目标。下装和连衣裙完整字段与曲线保持 B1。

B1 的下装三项 AP 提高，但边界 F1 在两批分别下降 **0.3785／0.4770** 个百分点，原联合条件未通过；采用依据与这一取舍分别保留。C 链连衣裙补报记账精度为 **63.86%／55.88%**，仍低于原 80% 条件。下装新评分候选因种子复验 AP50 下降等原因没有接入。

已记录的最新工程验证：**29 项相关测试、3 张真实图像逐实例保护核查、1 次真实默认 CLI**。上装分数与特征回放最大绝对误差 **2.09×10⁻⁷**。本次同步重新运行的测试见[上传清单](docs/module3_upload_inventory_20261215.json)，不将历史测试数量相加为本轮验收。

<details>
<summary><strong>展开：没有接入的下装候选与后续方向</strong></summary>

下装评分候选在 seed 42 开发结果三项提高，但 seed 7 的 AP50 下降；另一条 B1 mask 标签路线也出现 AP50 下降。窄带像素候选的 AP 与边界 F1 下降，因此各自停在验证门槛。正反结果均保存在[按类别实验结果](docs/module3_upper_lower_classwise_results.md)。

下一步优先处理无达标候选、错类、轮廓不足与评分不匹配，分别核验；确认集继续按既定商品组隔离，不放宽规则填补样本。13 类二级识别、鞋包帽和属性问答仍属后续工作。

</details>

<a id="documentation"></a>
## 代码与证据导航

| 我想了解 | 入口 |
| :--- | :--- |
| 当前默认与回退 | [主线说明](docs/module3_mainline.md) · [默认配置](configs/module3_selected_classwise.json) · [推理 CLI](scripts/module3_predict.py) |
| 六行最新成绩和未采用实验 | [类别独立优化](docs/module3_upper_lower_classwise_results.md) · [结构化结果](artifacts/module3_classwise_quality_v1/results.json) |
| 下装修复的收益与边界 F1 取舍 | [B1 采用](docs/module3_lower_boundary_adoption.md) · [两批完整回归](artifacts/module3_lower_selective_refinement_v1/required_confirmation/results.md) |
| 连衣裙质量与 LoRA | [C 组采用](docs/module3_joint_quality_adoption.md) · [完整实验](artifacts/module3_dress_joint_quality_v1/report.md) |
| 技术演进与下一步 | [架构](docs/module3_architecture.md) · [统一进度](docs/module3_status.md) · [原规划与结果入口](docs/module3_upper_lower_next_plan.md) |
| 下载后有哪些材料 | [本次上传清单](docs/module3_upload_inventory_20261215.json) |

同步范围为模块三代码、配置、测试、紧凑 JSON / CSV 报告、学习头和可视化。原始数据、完整预训练权重、逐图掩码与特征、逐样本教师 / 复核载荷和大规模回放保留本地；清单引用文件不表示这些文件已上传。旧协议、冻结配置与实验身份保持原字节，历史“未上传”指当时记录；本次同步日期为 **2026-12-16**。

---

[项目首页](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/main) · [模块 1](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/shz-dev) · [模块 2](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/module2-dev) · [MIT License](LICENSE)
