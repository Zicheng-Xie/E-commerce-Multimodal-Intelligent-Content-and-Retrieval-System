# 下装边界带与收益选择器

> 最新：原5,000／1,000图均已完成，B1随后按用户明确决定接入本地默认。原联合条件未通过及边界F1退步的记录保留。[当前采用、指标与架构](module3_lower_boundary_adoption.md)。下文早期“未启动／未采用”均描述当时阶段。

## 用户追加的原规模评测（2026-12-15）

B1已按用户要求启动原5,000图，随后处理原1,000图。新增1,000图在商品组严格隔离下不足，暂未启动；已请求确认新图片评测口径。该追加运行不改变下文原阶段的失败判定，默认仍为U2。[运行决策与恢复说明](../artifacts/module3_lower_selective_refinement_v1/required_confirmation/README.md)


2026-12-15完成独立B0／B1／B2实验，承接上一轮原框修复的正反结果。联合条件未通过，当前默认仍是U2；本轮未采用、未上传GitHub。

## 本轮实测与结论

原2,048张train、1,024张校准、500张开发图均已完成，总计3,572图。新HQ-SAM编码2,462次、解码2,794次，旧96图同协议真实结果复用。种子42／7在选定阈值0.70下的校准和开发完整曲线一致，但没有获得合格升级方案。

| 原500图下装 | U2 | B1边界带 | B2收益选择 |
|---|---:|---:|---:|
| AP | 52.8276% | 53.7695% | 52.8276% |
| AP50 | 78.2676% | 78.2676% | 78.2676% |
| AP75 | 55.8624% | 57.3724% | 55.8624% |
| 边界F1 | 58.3723% | 58.2969% | 58.3628% |
| 实际修改候选 | 0 | 400 | 4 |

两条方案在全部评测中，上装与连衣裙完整指标曲线精确一致。B1有AP收益但边界F1略降，且校准AP50下降；B2修改的4件中2件有几何退步，开发AP三项不变。没有通过原条件，故未启动原5,000／1,000图和新增1,000图；U2及其原九项成绩保留。

175项相关测试、Black／flake8检查通过。3,572图同协议恢复检查没有新增模型调用，已完成候选文件哈希不变，训练标准化只拟合train。A/B的14,310个原文件哈希核对不变。

[完整数值报告](../artifacts/module3_lower_selective_refinement_v1/report.md) · [接受与回退案例](../artifacts/module3_lower_selective_refinement_v1/cases/index.md) · [验证收据](../artifacts/module3_lower_selective_refinement_v1/verification.json)

## 固定方法

| 方案 | 下装处理 | 上装与连衣裙 |
|---|---|---|
| B0 | 保留U2原mask | 全部字段保留 |
| B1 | 原框HQ-SAM修复后，只修改原轮廓窄带 | 全部字段保留 |
| B2 | B1加收益选择器，未通过则回退B0 | 全部字段保留 |

边界带宽度固定为图像短边0.5%、至少2像素。类别、框、实例数量、顺序及全部U2分数保持，不新增检测，不重新做跨类别去重。新mask不反馈到C版连衣裙核验链路。

```mermaid
flowchart LR
    I[输入原图] --> U[完整已采用U2]
    U --> P[保护上装和连衣裙]
    U --> R0[下装原掩码与原框]
    R0 --> HQ[原生HQ-SAM单次修复 不加载裙装LoRA]
    HQ --> BAND[仅修改原轮廓附近窄带]
    R0 --> G[原区域特征及掩码变化证据]
    BAND --> G
    G --> CHOOSE[线性收益选择器]
    CHOOSE -->|接受| NEW[使用窄带修复mask]
    CHOOSE -->|放弃| OLD[保留原mask]
    NEW --> O[正式三大类输出 全部分数保持]
    OLD --> O
    P --> O
```

收益选择器输入2,596维冻结原区域特征与10维掩码变化证据。只用原2,048张train的候选训练带L2正则的线性逻辑回归；对退步修改加3倍损失权重。GT只在实际候选生成后用于离线标签与评测，预测API只接受图像。

B2需要先生成修复候选，再判断是否接受，因此选择器主要保护准确率，并不省去本轮HQ推理成本。上游检测、分割、语义和U2分数允许复用已验证缓存；新增下装HQ修复真实执行。旧96图相同协议下的真实修复结果可复用并单独记账。

## 先导结果与继续依据

已有96图缓存中，B1在32张定向开发图的下装AP从44.5808%升至45.2810%，AP75从34.9235%升至37.4512%，AP50不变；上装、连衣裙完整曲线精确一致，但下装边界F1仍下降0.2570个百分点，不能据此采用。

先前一项GT辅助筛查只选择“单候选IoU增加至少0.005且边界F1不下降”者，32图AP没有提高。它不覆盖总体折中的所有选择规则，不能当作AP上限。原未通过记录保留；继续训练的依据为B1确有AP收益且64张train中存在16个共同改善候选。最终主线条件仍要求下装三项AP及几何指标不退步。

## 数据、选择与验收

依次处理原2,048张train、1,024张校准图、500张开发图。只在校准集从0.50／0.70／0.85／0.95选一个阈值；至少5次实际修改，修改中几何退步比例不超过10%，同时满足指标条件，才视为校准通过。开发集冻结唯一候选；种子7使用同一阈值复验。

校准与开发联合无合格方案时停止扩容，保留U2。通过后才跑原5,000／1,000图固定版本回归；两批再通过，才准备新增1,000图，排除历史曝光、商品组重合、相同图像与视觉近重复，真实运行完整主链。剩余图片不足时记录缺口，不放松隔离来凑数。旧各批已曝光，不称未见独立验证。

验收按每批分别执行：上装和连衣裙完整输出及六项曲线精确一致；下装AP／AP50／AP75均不下降且至少一项提高；IoU、Dice、边界F1均不下降，且存在实际修改。禁止把全部回退当作有效提升，也不拼接不同配置或批次的最高指标。

## 执行与资源

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_lower_selective.py pilot
PYTHONPATH=src:scripts PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-mac/bin/python scripts/module3_lower_selective_pipeline.py run
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_lower_selective_report.py
```

只有冻结合格候选后，才可显式调用`scripts/module3_lower_selective_predict.py`；它不是默认主线入口。新增1,000图也有独立门槛，前序不通过时拒绝启动。

本机MPS／CPU两线程，无CUDA、不租服务器。只保存压缩mask与小型ROI特征，写入保留25GB底线、低于28GB提前暂停。每张图可校验后恢复，官方test隔离。

进度与实测结果：[实验报告](../artifacts/module3_lower_selective_refinement_v1/report.md) · [实时进度](../artifacts/module3_lower_selective_refinement_v1/progress.json) · [基础协议](../artifacts/module3_lower_selective_refinement_v1/protocol.json) · [执行身份](../artifacts/module3_lower_selective_refinement_v1/execution.json)
