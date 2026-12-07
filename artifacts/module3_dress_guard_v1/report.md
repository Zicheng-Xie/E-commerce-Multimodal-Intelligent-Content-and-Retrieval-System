# 模块三连衣裙九项保护实验

开发选定候选为 containment。当前默认版本为 dress_guard_v1（containment）。

按用户明确决定启用候选。独立确认新增精度为 75.00%，验收线为 80.00%。本次采用记录为人工决定，原自动验收结论仍为独立确认精度未通过。

[默认推理采用记录](../../configs/module3_selected_guard.json)

原 512 张官方 train 用于类别核验，原 500 张开发图用于选型。5000 张已知回归和保留 1000 张独立确认按阶段分别记录。

整件核验五折使用 69 个整件正例、980 个负例。折外校准池有 25 个可补回正例。至少接受 8 个候选时的最高折外精度为 70.00%，低于 85%。

[训练收据](training.json)

## 原 500 张开发图

| 方案 | 上装 AP／AP50／AP75 | 下装 AP／AP50／AP75 | 连衣裙 AP／AP50／AP75 | 找回／新增 |
|---|---:|---:|---:|---:|
|v4|47.0718%／69.2035%／51.2980%|48.0589%／75.2449%／49.2954%|38.2491%／51.7823%／43.3331%|0／0|
|dual|47.0718%／69.2035%／51.2980%|48.0589%／75.2449%／49.2954%|40.3340%／55.0718%／46.3716%|9／10|
|containment|47.0718%／69.2035%／51.2980%|48.0589%／75.2449%／49.2954%|40.3340%／55.0718%／46.3716%|9／10|
|prompt_dress|47.0718%／69.2035%／51.2980%|48.0589%／75.2449%／49.2954%|22.9572%／32.5731%／25.9177%|10／84|
|prompt_one_piece_dress|47.0718%／69.2035%／51.2980%|48.0589%／75.2449%／49.2954%|25.4064%／36.0814%／28.3773%|11／66|
|prompt_long_one_piece_dress|47.0718%／69.2035%／51.2980%|48.0589%／75.2449%／49.2954%|25.8006%／36.6690%／28.7579%|11／64|

[未四舍五入的指标](evaluation/development/metrics.json) · [逐项门槛](evaluation/development/gates.json) · [补报明细](evaluation/development/additions.json)

- containment 通过全部条件。
- prompt_dress 未通过 dress_ap_gain_vs_v4、dress_ap50_gain_vs_v4、dress_ap75_vs_v4、新增纠正精度、dress_ap_vs_dual、dress_ap50_vs_dual、dress_ap75_vs_dual、distinct_whole_prompt。
- prompt_one_piece_dress 未通过 dress_ap_gain_vs_v4、dress_ap50_gain_vs_v4、dress_ap75_vs_v4、新增纠正精度、dress_ap_vs_dual、dress_ap50_vs_dual、dress_ap75_vs_dual、distinct_whole_prompt。
- prompt_long_one_piece_dress 未通过 dress_ap_gain_vs_v4、dress_ap50_gain_vs_v4、dress_ap75_vs_v4、新增纠正精度、dress_ap_vs_dual、dress_ap50_vs_dual、dress_ap75_vs_dual、distinct_whole_prompt。

## 原 5000 张真实回归

| 方案 | 上装 AP／AP50／AP75 | 下装 AP／AP50／AP75 | 连衣裙 AP／AP50／AP75 | 找回／新增 |
|---|---:|---:|---:|---:|
|v4|52.1509%／73.8081%／57.3702%|45.6028%／74.3288%／47.2381%|43.0416%／59.5770%／50.5147%|0／0|
|dual|52.1509%／73.8081%／57.3702%|45.6028%／74.3288%／47.2381%|44.6397%／61.7513%／52.5465%|40／51|
|candidate|52.1509%／73.8081%／57.3702%|45.6028%／74.3288%／47.2381%|44.6408%／61.7536%／52.5478%|40／47|

[未四舍五入的指标](evaluation/formal/metrics.json) · [逐项门槛](evaluation/formal/gates.json) · [补报明细](evaluation/formal/additions.json)

- containment 通过全部条件。

实际完成 5000 张图，GroundingDINO 原提示调用 5000 次。[运行收据](evaluation/formal/run_receipt.json)

新增纠正精度由双核验的 78.43% 提高至候选的 85.11%，验收线为 80%。

与双核验相比拦截的候选包括 局部碎片或其他未匹配 2 个、重复补报 2 个。 [同图对照图册](evaluation/formal/cases/index.html)

## 1000 张独立确认

| 方案 | 上装 AP／AP50／AP75 | 下装 AP／AP50／AP75 | 连衣裙 AP／AP50／AP75 | 找回／新增 |
|---|---:|---:|---:|---:|
|v4|52.7905%／71.8403%／59.8341%|48.3073%／76.9748%／50.7800%|43.5634%／59.2051%／52.1106%|0／0|
|dual|52.7905%／71.8403%／59.8341%|48.3073%／76.9748%／50.7800%|45.5615%／61.5266%／54.3515%|9／14|
|candidate|52.7905%／71.8403%／59.8341%|48.3073%／76.9748%／50.7800%|45.5616%／61.5271%／54.3515%|9／12|

[未四舍五入的指标](evaluation/confirmation/metrics.json) · [逐项门槛](evaluation/confirmation/gates.json) · [补报明细](evaluation/confirmation/additions.json)

- containment 未通过 新增纠正精度。

实际完成 1000 张图，GroundingDINO 原提示调用 1000 次。[运行收据](evaluation/confirmation/run_receipt.json)

新增纠正精度由双核验的 64.29% 提高至候选的 75.00%，验收线为 80%。

与双核验相比拦截的候选包括 局部碎片或其他未匹配 2 个。 [同图对照图册](evaluation/confirmation/cases/index.html)

[独立提示和 LoRA 分支状态](evaluation/development/branches.json)

## 裙摆 LoRA

训练 32 件，96 个更新步。边缘难例和普通对照各 16 件。

| 开发对照 | 裙摆 F1 | 整件 IoU | AP75 |
|---|---:|---:|---:|
|边缘难例|70.5195% → 71.1110%|86.2646% → 86.0570%|91.1510% → 91.1510%|
|普通连衣裙|96.1405% → 95.7629%|90.0787% → 90.1640%|88.6740% → 88.6740%|

[边缘小样本结果](../module3_dress_guard_edges_v1/result.json) · [训练与案例](../module3_dress_guard_edges_v1/report.md)
