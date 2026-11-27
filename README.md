# 模块三开发主线

module3-dev · 同步日期 2026-11-27

## 当前采用版本


当前已按用户最新要求直接采用 **H1_AP50：GroundingDINO＋HQ-only＋上装/下装独立MLP16评分头**。默认配置为`configs/module3_selected_v2.json`，原`scripts/module3_selected.py`已切换默认版本；真实推理与原评分候选精确一致，30项相关回归通过。用户明确跳过保留1000图确认，现已完成历史5000图应用与评测，没有重新训练或选型。[主线入口与运行说明](module3_mainline.md) · [5000图完整结论](../artifacts/module3_ap50_formal_v1/conclusions.md)。

5000图复用已经核验的检测框、类别与短语分数，真实重算HQ-only mask，再使用固定种子42的两个评分头和0.5混合比例。四进程各两线程，逐图保存和恢复；原B0融合mask没有被改标为HQ-only。历史5000图属于已知诊断集，本次采用不代表独立确认通过；保留1000图及test仍未运行。

|相同5000图、8192个GT|总体AP|总体AP50|上装AP50|下装AP50|
|---|---:|---:|---:|---:|
|旧Mask R-CNN|36.73%|61.99%|68.03%|72.41%|
|历史预训练B0融合|38.04%|59.89%|57.75%|68.73%|
|HQ-only原评分（H1）|39.25%|60.61%|59.03%|69.55%|
|当前主线H1_AP50|**45.25%**|**67.13%**|**73.81%**|**74.33%**|

评分头相对同图H1使上装AP50提高14.7734个百分点、下装提高4.7785个百分点，总体AP提高6.0035个百分点；两类AP/AP75也提高，连衣裙三项相对H1精确不变。完整新链路相对历史B0的九项均提高，但不追溯修改原500图8升1降结论。当前下装AP75为47.24%，仍低于同图旧模型48.31%，保留这一限制。整体mask IoU/Dice/bbox IoU为0.71976/0.77389/0.76754，框覆盖未改变，排序不能找回漏检。

5000份预测、原尺寸和模式核验通过，14249个候选的框、类别与短语输出保留，3475个连衣裙分数不变。禁止重新推理、提特征、评分与训练后的恢复检查通过，5012份文件哈希不变；原500图实验4125份文件、历史5000图结果指纹与Word报告均保持不变。首次批处理墙钟84.07分钟，恢复核验14.09秒，二者不混用。


## 中文架构图

```mermaid
flowchart LR
    IMG[原图像素] --> DINO[GroundingDINO Tiny]
    TXT[固定英文服饰提示词] --> DINO
    DINO --> BOX[类别分数与原图坐标框]
    BOX --> CLEAN[阈值0.25 同类NMS0.5 最多20框]
    IMG --> SAM[官方原生HQ-SAM ViT-B]
    CLEAN --> SAM
    SAM --> MASK[逐实例原图尺寸mask]
    MASK --> FEAT[36维图像与预测特征]
    IMG --> FEAT
    CLEAN --> FEAT
    FEAT --> U[上装MLP16 固定种子42]
    FEAT --> L[下装MLP16 固定种子42]
    U --> MIX[原检测分数与学习概率各占0.5]
    L --> MIX
    CLEAN --> D[连衣裙保留检测分数]
    MASK --> OUT[三大类 框 mask 分数 收据]
    MIX --> OUT
    D --> OUT
    OUT --> EVAL[独立评测器]
    GT[官方validation真值 仅评测侧读取] --> EVAL
    EVAL --> REP[总体 逐类 分组指标与失败案例]
```

## 入口与汇报

默认推理 scripts/module3_selected.py，默认配置 configs/module3_selected_v2.json。

[统一进度](docs/module3_status.md) · [运行说明](docs/module3_mainline.md) · [5000图结论](artifacts/module3_ap50_formal_v1/conclusions.md)

[Word汇报](docs/reports/模块三阶段汇报.docx) · [PDF汇报](docs/reports/261127_模块三阶段汇报.pdf)

## 上传范围

代码、配置、小型评分头、评测表、案例和报告已同步。原始图像、完整官方划分、官方大权重及大批逐图缓存保留本地，详见[清单](docs/module3_upload_inventory.json)。本分支不是完整数据备份，复现实验需恢复相应本地资产。历史报告的“未上传”指当时状态。未运行保留1000图或test。
