# 模块三当前主线：HQ-only＋服饰评分与连衣裙适配

<!-- quality-user-adoption-v4:begin -->
## 当前默认v4：采用连衣裙质量分档评分

根据用户最新决定，接受连衣裙AP、AP50、AP75共同小幅提高，正式采用G0_quality为本地默认v4。上装、下装六项AP指标精确不变，总体AP为46.9318%。原“各提高1个百分点＋轮廓改善＋种子复验”自动条件仍记录为未通过，本次依据是用户明确采用，不改写原门槛或结果。

|连衣裙指标|父版本v3|当前默认v4|变化（百分点）|
|---|---:|---:|---:|
|AP|42.7330%|43.0416%|+0.3086|
|AP50|59.5483%|59.5770%|+0.0287|
|AP75|50.1432%|50.5147%|+0.3716|

默认入口仍为`scripts/module3_selected.py`，配置已切到`configs/module3_selected_v4.json`。沿用已评测的原框HQ-only与种子42质量评分头，不扩大框、不启用类别纠正，不改变mask。此次采用未重新训练或重跑5000图；两图真实CLI核对完全一致，47项测试通过。v1／v2／v3仍可显式加载。保留1000图、test及GitHub上传未使用。

[采用记录与验证](../artifacts/module3_quality_adoption_v4/report.md) · [当前配置](../configs/module3_selected_v4.json) · [历史完整实验](../artifacts/module3_dress_quality_v2/report.md)
<!-- quality-user-adoption-v4:end -->

<!-- dress-quality-v2:begin -->
## 历史实验自动判定（随后由用户明确采用）

以下保留原自动判定；最新默认版本以本页顶部v4采用记录为准。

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

更新：2026-11-28。原512／500／5000图真实推理已完成；用户接受质量分档带来的三项共同小幅提高，默认采用v4。保留1000图与test未运行。

当前默认读取`configs/module3_selected_v4.json`，执行GroundingDINO＋原生HQ-only＋上装/下装MLP16＋连衣裙十阈值质量分档线性评分。三类均以原检测分数与学习评分各占一半；D2类别纠正未启用，全部框、mask、类别和实例集合保持不变。

## 默认推理

在项目根目录运行，输入一张或多张图片：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_selected.py /path/to/image.jpg
```

默认输出到`artifacts/module3_selected_v4/predictions/`，收据记录当前采用版本、配置和预测哈希。推理只接收图像，不读取标注。

父版本v3可显式调用作对照：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_selected.py \
  --config configs/module3_selected_v3.json \
  --output artifacts/module3_selected_v3/comparison /path/to/image.jpg
```

程序化入口为`quality_adoption_release.load_current_release`和`CurrentPredictor`，统一支持v1／v2／v3／v4。作为发布证据的旧实验目录保持冻结，后续实验使用新目录。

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
