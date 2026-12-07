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
|local_fusion_w33_p80|40.6609%|55.4838%|46.7728%|是|10 / 15|未通过|
|local_fusion_w50_p80|40.6715%|55.5012%|46.7846%|是|10 / 14|未通过|
|local_consensus_fusion_w33_p80|39.5582%|53.8741%|45.2555%|是|6 / 9|未通过|
|local_consensus_fusion_w50_p80|39.5675%|53.8885%|45.2660%|是|6 / 8|未通过|
|conditional_fusion_w33_p80|35.0221%|47.5121%|39.6658%|是|0 / 10|未通过|
|conditional_fusion_w50_p80|35.4965%|48.1940%|40.1654%|是|0 / 7|未通过|

[指标](evaluation/development/metrics.json) · [新增目标核验](evaluation/development/summary.json) · [逐实例记录](evaluation/development/additions.json) · [运行收据](evaluation/development/run_receipt.json)

无开发候选满足全部条件，本轮结束于 500 图。


5000 图是已知回归集。独立确认使用冻结的 1000 图。官方 test 隔离。
