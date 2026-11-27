# 模块三当前主线：HQ-only＋上装/下装评分

更新：2026-11-27。用户明确要求将已完成的评分方法直接合并主线、应用到原5000图，不再进入保留1000图确认。

当前默认版本为`H1_AP50`，配置为`configs/module3_selected_v2.json`。GroundingDINO检测服饰，原生HQ-SAM使用HQ-only输出；上装、下装分别用已训练的MLP16评分，最终分数为原检测分数与学习概率各占一半。两头均固定使用种子42，连衣裙继续使用原分数。候选集合、类别、框、mask和实例顺序保持H1行为，不追加NMS或截断。

## 默认推理

在项目根目录运行，输入一张或多张图片：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_selected.py /path/to/image.jpg
```

默认输出到`artifacts/module3_selected_v2/predictions/`，收据记录当前采用版本、配置和预测哈希。推理只接收图像，不读取标注。

原H1仍可显式调用，防止历史证据被改写：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_selected.py \
  --config configs/module3_selected_v1.json \
  --output artifacts/module3_selected_v1/predictions /path/to/image.jpg
```

## 原5000图更新

使用不变的`data/module3_grounded_official_v1/formal.jsonl`。原5000图只存有B0融合mask，因此本轮复用经过哈希核验的检测框、类别和短语分数，真实重算HQ-only mask，再应用两个冻结评分头；不把B0的旧mask标成HQ-only。推理组件接收图像和已有检测输出，GT只由评测侧读取。

四个独立进程各负责1250张、每进程CPU两线程，权重与算法不变。每张预测原子保存，收据绑定新主线配置、输入与旧检测哈希；重新运行会检查并复用已完成结果。原始检测分数随预测保留，可以在完全相同的HQ-only mask上独立比较H1原评分和当前评分头。历史B0与旧模型的5000图指标另列参考。

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_ap50_formal.py run
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_ap50_formal.py verify
```

输出目录为`artifacts/module3_ap50_formal_v1/`，包含逐图预测、运行状态、同图指标、分组结果、诊断和固定案例。`report`只刷新报告；`run`才执行或恢复处理。已经开始的运行保持源代码与配置冻结。

5000/5000图及8192个GT的评测已经完成：

|同一5000图|历史B0|同图H1原评分|当前主线|
|---|---:|---:|---:|
|总体AP|38.04%|39.25%|**45.25%**|
|总体AP50|59.89%|60.61%|**67.13%**|
|上装AP50|57.75%|59.03%|**73.81%**|
|下装AP50|68.73%|69.55%|**74.33%**|

当前上装/下装AP50均超过同图旧Mask R-CNN的68.03%/72.41%；下装AP75仍为47.24%，低于旧模型48.31%。连衣裙三项相对同图H1不变，评分头只改变上装/下装排序。

首次四进程执行84.07分钟，恢复核验14.09秒；5000份预测通过完整性与历史缓存核对，禁止重新推理和训练后的恢复检查通过，5012份文件哈希不变。500图开发成绩与上述5000图成绩独立记录。[完整结论](../artifacts/module3_ap50_formal_v1/conclusions.md) · [运行状态](../artifacts/module3_ap50_formal_v1/state.json) · [完整报告](../artifacts/module3_ap50_formal_v1/report.md)。

## 采用依据与边界

当前采用依据为用户明确合并，不是自动筛选或独立确认通过。原500图协议的`automatic_adoption=false`和历史H1配置保留为当时记录，新采用决定单独存于v2配置。保留1000图未运行，test未使用，不重新训练，也未上传GitHub。

默认入口的真实输出已与已评测评分候选精确一致，30项相关回归通过。本次代码与历史源文件分开，避免破坏原有实验哈希和旧报告。

[统一进度](module3_status.md) · [当前架构](module3_architecture.md) · [前序评分实验](module3_ap50.md)
