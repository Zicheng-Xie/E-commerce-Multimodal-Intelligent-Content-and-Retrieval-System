# 模块三：免训练同框轮廓对照

承接：5000图基线 → 提示与打分对照 → 上装/下装退步归因 → 当前B0/HQ-only对照。

当前状态：`completed`；阶段：`finished`。默认B0保持。本轮不训练、不租GPU、不运行SAM 3、不使用保留1000图或test、不上传GitHub。

只改变`hq_token_only`，B0为SAM+HQ融合，H1为HQ-only。检测框、类别、检测分数、顺序及其他参数逐图一致；AP排序不使用原生SAM质量分。

## 106图快速对照

|类别|指标|B0|H1|变化（百分点）|
|---|---|---:|---:|---:|
|Upper garments|ap|31.59%|32.67%|+1.0836|
|Upper garments|ap50|45.54%|50.49%|+4.9536|
|Upper garments|ap75|31.37%|32.80%|+1.4327|
|Lower garments|ap|32.68%|33.40%|+0.7171|
|Lower garments|ap50|52.87%|52.87%|+0.0000|
|Lower garments|ap75|34.65%|36.45%|+1.8067|
|Dresses|ap|34.88%|34.99%|+0.1065|
|Dresses|ap50|52.50%|52.50%|+0.0000|
|Dresses|ap75|36.40%|37.95%|+1.5500|

阶段结果：`partial_gain`；总体AP变化+0.6357个百分点。

106图只用于接线与快速淘汰：至少一项提高才进入500图。500图待确认条件为九项原始数值均严格提高且总体AP增加至少1个百分点；相等不算提高。原始AP、AP50、AP75使用同一清单，不与历史5000图直接相减。

![各IoU阈值AP](quick/figures/ap_iou.png)

![AP50曲线](quick/figures/pr50.png)

![AP75曲线](quick/figures/pr75.png)

[固定改善/退步案例](quick/cases/cases.html) · [单项冠军记录](quick/metric_champions.json)

单项冠军仅为各指标对应方案的档案，不能拼接成一个完整模型的成绩。IoU/Dice、bbox IoU、分组和阶段错误见各候选的`*_evaluation`目录，完整box AP与mask曲线见`curves.json`。

H1记录计算成本：307.45秒；进程历史峰值RSS约5.34GiB。此为缓存/共享条件下的成本，不是独立冷启动延迟。

## 新增500图开发对照

|类别|指标|B0|H1|变化（百分点）|
|---|---|---:|---:|---:|
|Upper garments|ap|35.48%|36.65%|+1.1700|
|Upper garments|ap50|53.68%|55.75%|+2.0744|
|Upper garments|ap75|35.79%|39.23%|+3.4414|
|Lower garments|ap|41.05%|42.40%|+1.3536|
|Lower garments|ap50|68.41%|69.69%|+1.2784|
|Lower garments|ap75|40.80%|42.34%|+1.5377|
|Dresses|ap|34.21%|35.06%|+0.8534|
|Dresses|ap50|47.41%|47.55%|+0.1333|
|Dresses|ap75|40.24%|39.80%|-0.4403|

阶段结果：`partial_gain`；总体AP变化+1.1257个百分点。

106图只用于接线与快速淘汰：至少一项提高才进入500图。500图待确认条件为九项原始数值均严格提高且总体AP增加至少1个百分点；相等不算提高。原始AP、AP50、AP75使用同一清单，不与历史5000图直接相减。

![各IoU阈值AP](development/figures/ap_iou.png)

![AP50曲线](development/figures/pr50.png)

![AP75曲线](development/figures/pr75.png)

[固定改善/退步案例](development/cases/cases.html) · [单项冠军记录](development/metric_champions.json)

单项冠军仅为各指标对应方案的档案，不能拼接成一个完整模型的成绩。IoU/Dice、bbox IoU、分组和阶段错误见各候选的`*_evaluation`目录，完整box AP与mask曲线见`curves.json`。

B0记录计算成本：2743.90秒；进程历史峰值RSS约8.03GiB。此为缓存/共享条件下的成本，不是独立冷启动延迟。

H1记录计算成本：2744.47秒；进程历史峰值RSS约8.03GiB。此为缓存/共享条件下的成本，不是独立冷启动延迟。

200次配对按图bootstrap完成；九项中区间下界大于0的有4项。区间仅描述收益稳定性，不参与选参数；跨零不宣称收益稳定。[完整区间](development/bootstrap.json)。

## 成本与边界

106图复用既有检测，H1耗时只包含新分割与读取；500图共享DINO检测和图像编码，单独记录两种解码耗时。共享成本不能相加为两个冷启动模型的时延，也不能据此宣称模型本身提速。内存记录为进程历史峰值。

新增500图按固定哈希排序，排除106图、历史5000图及保留1000图的ID和图像SHA-256，整图标注保留。其为开发清单，不是独立验收；覆盖不足时停止准备，不按预测效果换图。

本轮若只有局部收益，保留记录且不替换B0；若达到九项共同提升，只登记待确认候选，1000图仍留给后续冻结确认。评分头训练及SAM 3本轮均暂缓。

冻结协议：`mask_mode_development_only`。
