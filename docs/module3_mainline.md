# 模块三当前主线：HQ-only＋服饰评分与连衣裙适配

> 同步日期：2026-12-07。本次模块三工程与紧凑实验材料同步至 `module3-dev`，`main` 更新项目说明。后文“未上传”若出现在旧阶段记录中，表示该阶段当时状态。

当前 `expanded_2` 原 5,000／1,000 图已知回归已完成，默认配置和算法不变；上下装六项精确一致，连衣裙实际指标与补报取舍见[完整同图报告](../artifacts/module3_semantic_expanded_regression_v1/report.md)。本轮真实补齐缺失双提示区域核验，检测、掩码及语义特征复用情况单列。

## 当前默认　V3 扩候选 `expanded_2`（2026-12-04，接入完成）

用户明确采用 `expanded_2`，在原 0.50 难例核验父链后接入完整 FG-CLIP2 图文语义、免训练服饰记忆库和 9B 双提示区域核验。固定 α=4、β=5、τ=0、`allow_new=true`、每图新旧正式补报合计最多两件。原生实例、上装下装输出及旧双核验补报完整保留；已有难例补报可降为补充，新区域通过核验后追加为连衣裙。

该方案在 1,024／3,072／500 张同图对照中连衣裙三项 AP 均提高，上下装六项精确一致，原正确补回目标保留。新增回收精度未达到原 80% 线，采用依据单列为用户接受，自动判定不改。默认标记 `configs/module3_selected_semantic_tiers.json` 已激活，默认入口沿用 `scripts/module3_selected.py`；4,596 张缓存回放、241 项相关测试及三张真实默认入口核查通过。恢复检查保持 3 份启动、6 份教师提示和全部成功输出哈希不变，新增模型调用为 0。该完整方案的原 5,000／1,000 图已知回归现已完成，实际涨跌见本页顶部最新报告。[采用说明与完整数据](module3_semantic_expanded_adoption.md)

```mermaid
flowchart LR
    A[输入图像] --> B[GroundingDINO 与原生 HQ-SAM HQ-only]
    B --> C[服饰评分 双核验 去重 条件 LoRA]
    C --> D[父链 0.50 难例核验]
    D --> P[保护原生及旧双核验预测]
    D --> E[已有上装下装区域]
    E --> F[FG-CLIP2 完整语义与免训练服饰记忆库]
    F --> G[9B 双提示区域核验]
    G --> H[复核已有补报 追加可信新区域]
    H --> I[掩码去重与新旧补报合计两件]
    P --> J[正式三大类输出]
    I --> J
    H --> K[补充候选与原因收据]
    I --> K
```

## 历史自动选型　V3 只筛选已有补报（2026-12-04）

原自动选型使用 `free_a4_b5_t0_cap2`、`allow_new=false`，完成原 5,000／1,000 张回归。已有补报筛选在 5,000 图提高回收精度，但误降 3 件原正确连衣裙，AP 下降 0.0446 个百分点；1,000 图三项略升，两批上下装六项精确一致。联合门槛未通过，新确认按协议未启动。这份回归属于只筛选已有补报的完整方案，不是本次采用 `expanded_2` 的成绩；旧记录继续保留。[原指标与取舍](../artifacts/module3_semantic_tiers_v3/conclusions.md) · [三件误降审计](../artifacts/module3_semantic_tiers_v3/formal_regression_audit.md) · [原实验中文架构](module3_semantic_tiers_v3.md)

## 历史阶段定稿与补报分级结果（2026-12-02）

当时以 0.50 难例加权核验器作为冻结主线，新增补报分级、面积过滤、独立上下装重叠检查及双出口文件保存。0.55 分级候选通过开发对照，但在两批完整回归中同时移出了正确补报，连衣裙三项 AP 略降，因此当时沿用 0.50 配置。上下装预测与六项指标始终精确一致。[原阶段报告与九项对照](../artifacts/module3_supplement_tiers_v1/conclusions.md)

工程逻辑与中文流程图、显式诊断入口和输出说明见[补报分级与主线收尾](module3_supplement_tiers.md)。本轮 7,524 张缓存回放、5 张真实图像逐实例核查及 331 项相关测试均已完成。

## 父版本　难例加权核验与连衣裙补报（2026-12-02）

按用户决定，采用冻结的 `weighted_hard_append`。在原双核验、单向包含去重和条件 LoRA 之后，对可疑上装和下装区域复用两路视觉特征、核验分数和同图服饰关系。轻量核验器以 0.50 为追加线，每图新旧补报合计最多两件，既有实例的框、掩码、分数和顺序完整保留。

这个父版本在原 5,000 张和新 1,000 张的连衣裙 AP／AP50／AP75 分别提高 1.96／2.75／1.66 和 1.37／2.61／1.31 个百分点。上下装在两批的六项指标均精确一致。两批补报总精度分别为 63.58% 和 57.58%，仍低于 80% 自动验收线。 [父链配置](../configs/module3_selected_hard_verifier.json) · [父链同图对照与运行收据](../artifacts/module3_dress_hard_verifier_v1/followup_report.md)

```mermaid
flowchart LR
    A[输入图像] --> B[GroundingDINO 检测与原生 HQ-SAM 掩码]
    B --> C[服饰评分、双核验与单向去重]
    C --> D[命中的原生连衣裙执行同框条件 LoRA]
    C --> E[复用两路视觉特征与核验分数]
    D --> F[提取同图服饰关系并核验可疑区域]
    E --> F
    F -->|概率达到 0.50| G[检查重复掩码及剩余名额]
    D --> H[保留既有结果]
    G --> H
    H --> I[三大类实例结果与补报收据]
```

## 父版本　双核验与宽松条件裙摆 LoRA（2026-12-01）

按用户决定，在冻结的双核验和单向去重版本上启用宽松条件 LoRA。只有原生连衣裙的 HQ-SAM 质量分和裙摆稳定度同时低于 0.95 时，才沿用检测框复算掩码。类别、评分与已有补报沿用双核验版。

原 32 张同框试验图中，宽松条件命中 1 件难例，普通件零触发。难例裙摆 F1 和整件 IoU 平均提高 0.65 和 0.24 个百分点，两组 AP75 持平。原自动验收未通过，采用依据为用户确认。质量收益以该小样本试验为限。

[条件 LoRA 配置](../configs/module3_selected_conditional_lora.json) · [同框试验报告与原判定](../artifacts/module3_dress_conditional_lora_v1/report.md)

```mermaid
flowchart LR
    A["图像"] --> B["GroundingDINO 检测与原生 HQ-SAM"]
    B --> C["原有评分、双核验和单向包含去重"]
    C --> D{"原生连衣裙且两项分数均低于 0.95"}
    D -->|满足| E["复用原框进行 LoRA 解码"]
    D -->|其余| F["保留已有掩码"]
    E --> G["三大类分割结果"]
    F --> G
```

## 父版本　双核验加单向包含去重（2026-12-01）

用户此前明确采用冻结的 `containment` 方案。500 张开发图上，双核验与采用方案的九项指标、逐类曲线及新增候选明细精确一致，正确补回均为 9／10。

该父版本在 5000 图回归中上下装六项精确一致、连衣裙三项均略升，新增纠正精度达 85.11%。在 1000 图确认中九项指标全部守线，新增纠正精度为 75.00%，低于既定 80% 线。封存的自动判定仍为 `confirmation_gate_failed`。

[父版本配置](../configs/module3_selected_guard.json) · [原架构与复现入口](module3_dress_guard.md) · [父版本 5000／1000 图报告](../artifacts/module3_dress_guard_v1/report.md)

## 前一轮 5000 图双核验回归（2026-11-30）

在 v4 原输出之后，只追加 OpenCLIP 与 FG-CLIP2 共同认可的连衣裙候选，并将新标签关联到原区域。上装、下装的框、掩码、分数和次序完全保留。5000 图真实回归补回 40 件错类连衣裙，三项连衣裙 AP 分别提高 1.60、2.17、2.03 个百分点，上下装六项精确一致。当轮新增精度为 78.43%，低于冻结的 80% 线，当时默认保留 v4。

[实现与结果](module3_dress_protected.md) · [回归报告](../artifacts/module3_dress_protected_dual_v3/report.md)

### 实验输出流程

```mermaid
flowchart LR
    A["输入图像"] --> B["GroundingDINO 检测"]
    B --> C["原生 HQ-SAM 掩码"]
    C --> V["v4 原预测"]
    V --> E["原预测全部保留"]
    V --> P["核验可疑上装或下装区域"]
    P --> O["OpenCLIP 与 FG-CLIP2"]
    O --> D["共同认可后追加连衣裙"]
    E --> F["实验输出"]
    D --> F
    F --> G["独立评测与升级检查"]
```

## 历史连衣裙整件错类专项

固定 512 张训练图和 500 张开发图完成了原提示、两组区分性提示及定向二分类对照。候选提升了连衣裙三项指标，同时出现上下装退步，当时未通过开发门槛。该阶段的 HQ-SAM 边缘样本审计发现合格训练样本最多 30 个，未达到 32 个的预设数量。

[实测结论与复现](module3_dress_class.md) · [完整实验报告](../artifacts/module3_dress_class_v1/report.md)

<!-- quality-user-adoption-v4:begin -->
## 遗留 v4：采用连衣裙质量分档评分

此前用户接受连衣裙 AP、AP50、AP75 共同小幅提高，当时采用 G0_quality 为 v4。上装、下装六项 AP 指标精确不变，总体 AP 为 46.9318%。原“各提高 1 个百分点＋轮廓改善＋种子复验”自动条件仍记录为未通过。

|连衣裙指标|父版本v3|遗留 v4|变化（百分点）|
|---|---:|---:|---:|
|AP|42.7330%|43.0416%|+0.3086|
|AP50|59.5483%|59.5770%|+0.0287|
|AP75|50.1432%|50.5147%|+0.3716|

v4 配置采用已评测的原框 HQ-only 与种子 42 质量评分头。两图真实 CLI 核对完全一致，47 项测试通过。v1／v2／v3 仍可显式加载。

[采用记录与验证](../artifacts/module3_quality_adoption_v4/report.md) · [v4 配置](../configs/module3_selected_v4.json) · [历史完整实验](../artifacts/module3_dress_quality_v2/report.md)
<!-- quality-user-adoption-v4:end -->

<!-- dress-quality-v2:begin -->
## 历史实验自动判定（随后由用户明确采用）

以下保留原自动判定，最新默认版本见本页顶部。

六组开发对照没有候选通过全部条件。原框质量分档G0_quality完成同一5000图诊断，连衣裙三项小幅提高，但均不足1个百分点；种子7开发复验未全部同向，真实轮廓IoU/Dice不变，因此保留当前v3，不发布v4。上装、下装AP/AP50/AP75精确不变。

|连衣裙指标|父版本v3（当时默认）|G0_quality（现已采用）|变化（百分点）|
|---|---:|---:|---:|
|AP|42.7330%|43.0416%|+0.3086|
|AP50|59.5483%|59.5770%|+0.0287|
|AP75|50.1432%|50.5147%|+0.3716|

原512／500／5000张真实推理、逐类与分组评测、错误诊断及恢复检查全部完成。具体下一步见[统一进度](module3_status.md#下一步)。

[完整报告](../artifacts/module3_dress_quality_v2/report.md) · [实现与中文图](module3_dress_quality.md)
<!-- dress-quality-v2:end -->

<!-- module3-dress-pending:begin -->
## 历史D1专项接入结果

开发集与完整5000图均通过既定条件，种子7方向一致，默认采用H1_AP50_DRESS_D1_linear；历史H1_AP50保留。

本轮真实运行512／500／5000张，未读取原保留1000图或test。新功能已接入统一实验入口，未通过门槛的分支保持可选，不替换默认推理。

[实测报告](../artifacts/module3_dress_repair_v1/report.md) · [鞋包帽准备](module3_accessory_preparation.md)
<!-- module3-dress-pending:end -->

## 默认推理

在项目根目录运行，输入一张或多张图片：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_selected.py /path/to/image.jpg
```

默认优先读取 `configs/module3_selected_semantic_tiers.json`，选择 `expanded_2`；正式结果默认输出到 `artifacts/module3_semantic_expanded_adoption_v1/predictions/`，补充候选位于其中的 `supplemental/`，可通过 `--output` 指定其他目录。收据记录采用依据、各补报决策、正式与补充结果、配置和预测哈希，推理只接收图像。工程验证状态见[采用说明](module3_semantic_expanded_adoption.md#接入验证与后续边界)。

显式调用 0.50 难例核验父链：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_selected.py \
  --config configs/module3_selected_hard_verifier.json \
  --output artifacts/module3_selected_hard_verifier/predictions /path/to/image.jpg
```

显式调用条件 LoRA 父版本：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_selected.py \
  --config configs/module3_selected_conditional_lora.json /path/to/image.jpg
```

显式调用双核验父版本：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_selected.py \
  --config configs/module3_selected_guard.json /path/to/image.jpg
```

显式调用 v4 复现实验基线：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_selected.py \
  --config configs/module3_selected_v4.json \
  --output artifacts/module3_selected_v4/comparison /path/to/image.jpg
```

父版本v3可显式调用作对照：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_selected.py \
  --config configs/module3_selected_v3.json \
  --output artifacts/module3_selected_v3/comparison /path/to/image.jpg
```

本次采用方案的程序化入口为 `module3_semantic_release.CurrentSemanticPredictor`，复用原 V3 图像推理实现并校验采用证据。0.50 难例核验父链使用 `module3_hard_runtime.HardVerifierPredictor`，条件 LoRA 父版本使用 `module3_conditional_runtime.ConditionalGuardPredictor`，双核验版本使用 `dress_guard_release.CurrentGuardPredictor`。使用 `quality_adoption_release.load_current_release` 和其中的 `CurrentPredictor` 可显式加载 v1／v2／v3／v4。

原H1仍可显式调用，防止历史证据被改写：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_selected.py \
  --config configs/module3_selected_v1.json \
  --output artifacts/module3_selected_v1/predictions /path/to/image.jpg
```

## 上一轮5000图更新（复用检测的历史应用）

使用不变的`data/module3_grounded_official_v1/formal.jsonl`。原5000图只存有B0融合mask，因此本轮复用经过哈希核验的检测框、类别和短语分数，真实重算HQ-only mask，再应用两个冻结评分头；不把B0的旧mask标成HQ-only。推理组件接收图像和已有检测输出，GT只由评测侧读取。

四个独立进程各负责1250张、每进程CPU两线程，权重与算法不变。每张预测原子保存，收据绑定新主线配置、输入与旧检测哈希；重新运行会检查并复用已完成结果。原始检测分数随预测保留，可以在完全相同的HQ-only mask上独立比较H1原评分和当前评分头。历史B0与旧模型的5000图指标另列参考。

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_ap50_formal.py run
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_ap50_formal.py verify
```

输出目录为`artifacts/module3_ap50_formal_v1/`，包含逐图预测、运行状态、同图指标、分组结果、诊断和固定案例。`report`只刷新报告；`run`才执行或恢复处理。已经开始的运行保持源代码与配置冻结。

5000/5000图及8192个GT的评测已经完成：

|同一5000图|历史B0|同图H1原评分|父版本H1_AP50|
|---|---:|---:|---:|
|总体AP|38.04%|39.25%|**45.25%**|
|总体AP50|59.89%|60.61%|**67.13%**|
|上装AP50|57.75%|59.03%|**73.81%**|
|下装AP50|68.73%|69.55%|**74.33%**|

当前上装/下装AP50均超过同图旧Mask R-CNN的68.03%/72.41%；下装AP75仍为47.24%，低于旧模型48.31%。连衣裙三项相对同图H1不变，评分头只改变上装/下装排序。

首次四进程执行84.07分钟，恢复核验14.09秒；5000份预测通过完整性与历史缓存核对，禁止重新推理和训练后的恢复检查通过，5012份文件哈希不变。500图开发成绩与上述5000图成绩独立记录。[完整结论](../artifacts/module3_ap50_formal_v1/conclusions.md) · [运行状态](../artifacts/module3_ap50_formal_v1/state.json) · [完整报告](../artifacts/module3_ap50_formal_v1/report.md)。

## 父版本H1_AP50采用依据与边界

该父版本采用依据为用户明确合并，不是自动筛选或独立确认通过。原500图协议的`automatic_adoption=false`和历史H1配置保留为当时记录，新采用决定单独存于v2配置。该轮保留1000图未运行、test未使用，应用5000图时没有重新训练；本轮连衣裙轻量头训练另行记录。GitHub同步状态另见交接记录。

默认入口的真实输出已与已评测评分候选精确一致，30项相关回归通过。本次代码与历史源文件分开，避免破坏原有实验哈希和旧报告。

[统一进度](module3_status.md) · [当前架构](module3_architecture.md) · [前序评分实验](module3_ap50.md)
