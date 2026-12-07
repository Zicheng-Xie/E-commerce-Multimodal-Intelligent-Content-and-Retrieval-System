# 连衣裙补充检测与上下装保护

当前默认版本为 v4。

视觉头使用原 512 张官方 train。整件连衣裙正例 69、负例 934、按规则标记难负例 730。接受阈值按训练图分组作折外校准。

## development（500 图）

|方案|连衣裙 AP|AP50|AP75|上下装精确保持|恢复 / 新增|门槛|
|---|---:|---:|---:|---|---:|---|
|v4|38.2491%|51.7823%|43.3331%|是|—|—|
|dual_clip_local|40.3340%|55.0718%|46.3716%|是|9 / 10|通过|

[指标](evaluation/development/metrics.json) · [新增目标核验](evaluation/development/summary.json) · [逐实例记录](evaluation/development/additions.json) · [运行收据](evaluation/development/run_receipt.json)

## formal（5000 图）

|方案|连衣裙 AP|AP50|AP75|上下装精确保持|恢复 / 新增|门槛|
|---|---:|---:|---:|---|---:|---|
|v4|43.0416%|59.5770%|50.5147%|是|—|—|
|dual_clip_local|44.6397%|61.7513%|52.5465%|是|40 / 51|未通过|

[指标](evaluation/formal/metrics.json) · [新增目标核验](evaluation/formal/summary.json) · [逐实例记录](evaluation/formal/additions.json) · [运行收据](evaluation/formal/run_receipt.json)

开发冻结方案为 dual_clip_local。


最终状态：formal_gate_failed。

5000 图是已知回归集。独立确认使用冻结的 1000 图。官方 test 隔离。
