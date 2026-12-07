# 连衣裙整件错类纠正

当前默认版本为 v4。

## 本轮真实推理

- train：v4 512 张, one_piece 0 张, long_one_piece 0 张
- development：v4 500 张, one_piece 500 张, long_one_piece 500 张
- formal：v4 0 张, one_piece 0 张, long_one_piece 0 张

历史疑似拆分逐图复核 22 件，见 [复核记录](split_audit/visual_review.json)。

开发图裙长按可见裙摆与膝盖的关系复核，裁切、挂拍及无法判断的保留 unknown。
[裙长复核](length_audit/visual_review.json)

## development

|方案|连衣裙 AP|AP50|AP75|未解决整件错类|恢复错类 / 找回新候选|误改或新增不确定 / 重复|门槛|
|---|---:|---:|---:|---:|---:|---:|---|
|v4|38.2491%|51.7823%|43.3331%|28|0 / 0|0 / 0|—|
|one_piece|39.5545%|54.2952%|46.2080%|5|23 / 0|250 / 4|未通过|
|long_one_piece|42.3751%|57.2069%|50.6742%|5|23 / 0|248 / 3|未通过|
|v4_binary_85|40.1318%|55.0835%|46.2546%|18|10 / 0|56 / 1|未通过|
|v4_binary_95|39.4339%|53.9381%|45.3622%|22|6 / 0|32 / 0|未通过|
|v4_binary_85_seed7|40.9717%|56.0164%|47.5165%|16|12 / 0|55 / 1|未通过|
|v4_binary_95_seed7|39.5590%|53.8498%|45.4127%|21|7 / 0|33 / 0|未通过|

[逐类指标](evaluation/development/metrics.csv) · [门槛详情](evaluation/development/gates.json) · [实例变更](evaluation/development/changes.json) · [对照案例](evaluation/development/cases/index.html)

[按可见裙长分组的覆盖率](evaluation/development/visual_length_coverage.json)

开发阶段冻结候选：无达标方案，按协议结束开发对照，不进入 5000 图。

512 图训练候选：连衣裙正例 69、上下装负例 630，其中同图有连衣裙的上下装例 5。 [训练记录](training.json)

边缘适配决策见 [边缘样本核查](edge_audit/decision.json)。

5000 图为已知回归集。保留 1000 图及官方 test 维持隔离。
