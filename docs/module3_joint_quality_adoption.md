# 模块三主线采用：C组质量评分与LoRA候选修复

2026-12-13，用户明确要求“并入开发主线”。本地当前主线采用原实验选定的C组、种子42、阈值0.50，直接引用已完成复验和原5,000／1,000图回归的质量头与LoRA权重。采用决定单独保存，原实验中的“未自动采用”和旧版本配置保持原记录。

## 实测结果与边界

| 已知回归集 | 连衣裙AP | AP50 | AP75 | 补报记账精度 |
|---|---:|---:|---:|---:|
| 原5,000图 | 56.9837% | 80.1352% | 65.5150% | 63.86% |
| 原1,000图 | 56.2497% | 81.5387% | 61.3386% | 55.88% |

两批连衣裙三项均超过开跑前冻结的同图逐指标历史最高参照；该参照是逐项历史最大值，不代表一个拼接出来的模型。上下装六项指标与受保护数组精确一致，原Hard 0.50父链已正确补回目标继续覆盖。补报精度仍低于80%，采用不改变这一事实。两批图均已曝光，属于已知回归；未使用官方test，尚未上传GitHub。

C组在原2,048张train内训练，质量头使用原1,024张校准图；LoRA实际覆盖868张训练图、873个目标，5轮、550次更新、47,104个可训练参数。种子7独立训练复验已通过。骨干、检测文本及官方数据划分保持；这次采用不启动新训练。

完整C方案的增益包含重新评分与候选修复的共同作用。A/B只完成校准与开发对照，未在两批完整回归上单独运行，因此本次结果不用于声称全部收益来自LoRA。

## 当前推理逻辑

```mermaid
flowchart LR
    I[输入原图] --> CLI[统一默认入口 module3_current]
    CLI --> V[校验C方案与冻结权重]
    V --> P[既有检测分割与难例核验父链]
    P --> U[保护上装和下装的全部实例字段]
    P --> E[FG-CLIP2语义与服饰记忆库]
    E --> Q[原区域9B双提示核验]
    P --> M[候选原掩码G0]
    P --> L[原框提示修复 R1与R2]
    L --> H[HQ-SAM解码器 rank8 LoRA]
    M --> F[2596维区域特征]
    H --> F
    F --> S[质量头 预测IoU与两档合格概率]
    S --> A[连衣裙质量评分与候选选择]
    Q --> A
    A --> D[准入0.50 去重 补报总上限两件]
    U --> O[正式三大类结果]
    D --> O
    D --> X[补充候选及决策收据]
```

C方案复用原Hard 0.50父链、语义记忆库及原区域双提示核验，替换候选质量与连衣裙评分处理；不把旧expanded_2结果再叠加一遍。上装、下装受保护，既有连衣裙用IoU质量分与原分数各占一半重新计分。新候选在原框、G0/R1/R2分支中按预测轮廓质量选择，p50达到0.50并通过核验、掩码去重和两件总名额限制后正式补报；其余候选单独输出。原区域核验没有被冒充为对新修复掩码的再次视觉核验。

## 工程结构

```mermaid
flowchart TB
    CLI[scripts/module3_current.py] --> RELEASE[module3_joint_release 加载当前采用记录]
    RELEASE --> BIND[configs/module3_selected_joint_quality.json]
    RELEASE --> RUN[已冻结 JointQualityPredictor]
    RUN --> P[父链 HardVerifierPredictor]
    RUN --> SEM[语义编码器与服饰记忆库]
    RUN --> CAP[JointCapture 原生HQ-SAM与LoRA]
    RUN --> T[本地视觉模型双提示核验]
    RUN --> POST[dress_joint_runtime.apply_quality]
    POST --> F[正式预测 NPZ]
    POST --> SIDE[补充候选 NPZ]
    POST --> RECEIPT[JSON 来源与模型调用收据]
    STUDY[原实验与两批回归记录] --> BIND
    QA[module3_joint_adoption 回放验证] --> POST
    QA --> REPORT[采用报告与回放收据]
    GT[官方标注 仅训练及独立评测] --> EVAL[指标与保护检查]
    F --> EVAL
```

## 新的默认入口与旧版复现

在项目根目录运行：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_current.py /path/to/image.jpg
```

输入多张图片可顺序批量处理；通过`--output`指定输出目录。默认标记为`configs/module3_selected_joint_quality.json`，结果位于`artifacts/module3_joint_quality_adoption_v1/predictions/`，包含正式预测、`supplemental/`补充候选和来源收据。已有结果不被静默覆盖。

历史入口`module3_selected.py`被旧实验哈希绑定，因此保持原字节。它继续复现旧版；当前使用上面的统一入口。显式选择旧expanded_2：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_current.py \
  --config configs/module3_selected_semantic_tiers.json /path/to/image.jpg
```

新入口只接收图像和显式配置，不按图像所属评测集切换版本。旧版配置、A/B结果、两套已训练适配器以及完整历史实验均保留。

## 接入检查

6,000张缓存回放已完成：正式输出、排序、逐实例决策、完整AP曲线和上下装保护均与原C组记录一致；回放新增大模型调用为0，不当作重新推理。109项采用与历史入口相关测试通过。

三张固定图片的真实默认入口与原实验图像入口核查全部通过，覆盖新补报、修复候选及无新候选场景。另与原5,000图评测缓存逐实例核对：类别、掩码、框和顺序精确一致，分数最大误差2.3841858e-7，小于预设1e-6；原实验入口与新入口的实际推理结果也一致。双提示视觉核验在第二次等价检查中复用了首次真实产生的提示缓存，模型调用与复用分别计数。采用不宣称消除了误报，也不把本轮已知回归当作未见业务测试。

[采用标记](../configs/module3_selected_joint_quality.json) · [用户决定](../artifacts/module3_joint_quality_adoption_v1/user_decision.json) · [6000图回放](../artifacts/module3_joint_quality_adoption_v1/replay.json) · [原完整实验](../artifacts/module3_dress_joint_quality_v1/report.md)

[最终采用收据](../artifacts/module3_joint_quality_adoption_v1/adoption.json) · [真实入口检查](../artifacts/module3_joint_quality_adoption_v1/smoke.json) · [与原评测缓存核对](../artifacts/module3_joint_quality_adoption_v1/real_vs_evaluated_cache.json)
