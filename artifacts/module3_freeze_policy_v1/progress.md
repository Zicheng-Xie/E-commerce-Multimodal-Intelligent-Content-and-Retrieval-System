# 模块三：冻结策略修正与首轮开发训练（2026-11-23）

## 结果

冻结参数之外，训练时明确保持backbone处于eval模式，修正了BatchNorm运行统计量仍在更新的行为。RPN、ROI和预测头继续训练。旧行为保留为legacy对照；历史产物不覆盖。

|同四图、同初始化、CPU、256/384、100步|mask AP50|mask AP|RPN Recall@0.5|变化的BN缓冲区|
|---|---:|---:|---:|---:|
|legacy：只冻结梯度|62.62%|19.02%|66.67%|159|
|eval：冻结梯度和backbone运行统计|100.00%|73.76%|100.00%|0|

53个BatchNorm层共159个运行缓冲区（均值、方差、计数器）。修正组的预测头梯度非零，四图AP50在100步达到预定0.8门槛，因此没有继续到500步。两组checkpoint保存/恢复后下一步的损失、全部模型参数和缓冲区逐项完全一致。

这是对当前四图失败的重要实现修正证据，不证明BatchNorm是所有误差的唯一原因，也不是泛化验收。预测可视化仍可能存在误检与重复检测。

## 固定开发子集五轮训练

通过四图门槛后，从相同官方预训练权重重新初始化，新头重新初始化，没有用四图checkpoint启动开发训练。211张train、106张validation覆盖13类，每类至少20/10实例；原始官方归属不变。317组图片/标注SHA256均通过核验，test未读取。

|轮次|项目内mask AP|项目内AP50|
|---|---:|---:|
|1|4.48%|10.31%|
|2|4.70%|12.13%|
|3|5.31%|13.33%|
|4|6.10%|14.47%|
|5|6.57%|14.58%|

按AP→AP50→较早轮次规则选第5轮，best_checkpoint.json登记路径与SHA256。五轮训练共约244.6秒，逐轮验证共约71.2秒；不是完整数据训练耗时预测。开发训练中所有BN运行缓冲区保持不变，最优checkpoint下一步恢复一致性核验通过。

## 当前错误与限制

验证子集共173个真值实例。规则辅助诊断标记：错类54、边界偏移20、漏检4、重复11、匹配84；该标签不是人工标注，也不同于严格AP的一对一匹配结果。第5类AP50为0，类间差异大。后续优先检查类间混淆和置信度排序，并检查预测边界。

失败分析基于已保存NPZ，不改变预测或checkpoint选择。failure_analysis中按逐图AP50升序及稳定ID展示8张失败候选；best_visuals为固定前8图。不能把逐图均值当作整个子集AP。

本轮指标是项目内101点AP（不含COCO crowd/面积区间规则），不是官方COCO AP。验证样本很少，仅是开发结果，尚未完成完整validation验收、全量训练、正式test推理、属性或问答。

## 工程交付

- backbone_freezing.py统一训练模式，保留legacy/eval策略。
- module3_instances.py提供--freeze-policy，默认eval；旧checkpoint没有该字段时按legacy处理，恢复旧模型需显式传--freeze-policy legacy，策略不匹配拒绝续训。
- module3_freeze_experiment.py从configs/module3_segmentation.json读取training配置，执行A/B、学习门槛、逐轮评测、best选择；checkpoint绑定配置、策略、数据manifest与子集哈希，拒绝不一致的恢复。
- InstanceAccumulator按图计算重叠后释放mask，仅累积标签、分数和pairwise IoU；与原AP实现的等价性测试通过。泛用旧入口仍保留历史实现，后续正式大规模评测应使用此流式路径。
- 23项相关测试通过，包括冻结统计量、预测头反向传播、旧策略、AP等价和错误恢复拒绝。

复现（输出目录必须全新）：

```bash
.venv-mac/bin/python scripts/module3_freeze_experiment.py --output artifacts/module3_freeze_policy_new
```

需本地v2数据、官方权重和既有固定清单；依赖为当前torch 2.8.0 / torchvision 0.23.0环境。source目录保留本轮实现与配置快照，manifest.json封存所有产物哈希。checkpoint较大，仅本地保存，本轮没有同步GitHub。

## 后续推进

小样本学习检查已通过，可以将重心从四图排错转到13类开发效果。先维持固定子集，评估类间混淆、不同类别支持量和误检分数；再做有预算的分辨率/学习率对照。扩大到更多训练图或租CUDA服务器前，完成有代表性的吞吐与内存测量，并固定验证集、训练配置和评测协议。当前AP仍偏低，不宣称业务验收通过。
