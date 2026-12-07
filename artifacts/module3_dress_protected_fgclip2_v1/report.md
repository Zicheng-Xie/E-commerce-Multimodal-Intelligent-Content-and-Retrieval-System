# 连衣裙补充检测与上下装保护

当前默认版本为 v4。

视觉头使用原 512 张官方 train。整件连衣裙正例 69、负例 934、按规则标记难负例 730。接受阈值按训练图分组作折外校准。

## development（500 图）

|方案|连衣裙 AP|AP50|AP75|上下装精确保持|恢复 / 新增|门槛|
|---|---:|---:|---:|---|---:|---|
|v4|38.2491%|51.7823%|43.3331%|是|—|—|
|isolated_long_control|42.3751%|57.2069%|50.6742%|是|—|诊断对照|
|binary85_control|40.5617%|55.7544%|46.6294%|是|10 / 39|诊断对照|
|binary95_control|39.5301%|54.2866%|45.3004%|是|6 / 23|诊断对照|
|local_overall_p80|42.1410%|57.6545%|48.8388%|是|14 / 19|未通过|
|local_consensus_overall_p80|39.5999%|54.0352%|45.4012%|是|6 / 8|未通过|
|conditional_overall_p80|38.2491%|51.7823%|43.3331%|是|0 / 0|未通过|

[指标](evaluation/development/metrics.json) · [新增目标核验](evaluation/development/summary.json) · [逐实例记录](evaluation/development/additions.json) · [运行收据](evaluation/development/run_receipt.json)

无开发候选满足全部条件，本轮结束于 500 图。


5000 图是已知回归集。独立确认使用冻结的 1000 图。官方 test 隔离。
