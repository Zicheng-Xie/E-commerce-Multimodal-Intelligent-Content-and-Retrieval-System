# 模块三：上装AP50优先的轻量评分训练

本页保留评分训练实验的固定协议与当时结论。最新决定：用户已要求直接合并本方法并应用到历史5000图，默认版本已升级为`H1_AP50`，不再进入保留1000图确认；运行方法见[当前主线](module3_mainline.md)。原实验的未自动采用记录保持原样。

本轮保留已采用的HQ-only（H1），主目标是在相同500图上提高上装AP50，下装AP50为第二目标，不再要求九项共同上涨。旧5000图旧模型AP50仅作历史参照，不把它当作训练标签或本轮同图门槛。

## 固定实验

- 从官方v2 train按`SHA-256("module3-ap50-v1:"+image_id)`、再按ID选择512张，按图像文件SHA-256排除整个官方validation的同文件图像，train内部同文件图像保留源清单首次有效记录。另核验本轮512/500图之间无解码RGB完全重复，未做感知近重复检索。保留全图标注，上装397、下装342、连衣裙109个GT。官方split不变，不生成随机验证划分。
- GroundingDINO和HQ-SAM权重、HQ-only模式全部冻结。对train进行真实图像推理，之后才在训练侧用标注构造“预测类别相同且mask IoU≥0.5”的二分类目标。重复的好mask可同时为正例，本轮先解决质量排序，未训练去重复模块。
- 每个候选使用36个现成特征：检测分数、10个短语分数、原生SAM质量分、框/mask形状、区域颜色统计。原生质量分作为未经校准的输入，不当概率。未额外提取大模型嵌入或下载视觉模型。
- 上装、下装分别训练linear与MLP16两种小头，各使用种子42、7，固定100轮、batch128、AdamW；学习率linear为0.01、MLP为0.001，weight decay为0.0001。标准化统计量只在train计算。
- 新分数固定为原检测分数与学习概率各占0.5，不搜索混合权重；只改保留候选的分数，不改框、类别、mask、实例顺序，不重新NMS或截断。连衣裙完全不应用评分头。

## 选择与边界

验证复用已有500图H1预测，不重新运行验证大模型；验证缓存只存图像/预测特征，不存训练targets。各类只有同一头型在两个种子都提高AP50，才保留为该类候选；按两种子平均AP50、最弱种子AP50、简单头优先选择，统一导出种子42，不挑最好种子。

上装没有复验提升则本轮不产生满足主目标的候选，下装单独保存结果；某类不提高就保留该类原评分。其他AP/AP75继续报告，不要求一起提高。两个种子检查训练随机性，不等于独立数据集泛化；有上装候选时另做200次配对按图区间作为描述。

实验完成时，采用配置仍为H1，训练候选没有自动替换。随后用户明确采用该候选，新的采用决定写入`configs/module3_selected_v2.json`，原H1与本实验配置仍冻结。保留1000图与test未使用，不训练大模型、不租GPU、不运行SAM 3、不上传GitHub。

## 已完成结果

|同一500图上的指标|原H1|评分候选|增幅（百分点）|
|---|---:|---:|---:|
|上装AP50|55.75%|69.20%|+13.4502|
|下装AP50|69.69%|75.24%|+5.5518|
|总体AP|38.04%|43.40%|+5.3581|

两类均按预定规则选择MLP16、导出种子42；种子7的上装/下装AP50为69.16%/75.34%，也高于原H1。上装/下装AP和AP75一并提高，连衣裙三项精确不变。IoU、Dice、bbox IoU及框覆盖保持原值，本轮收益来自质量排序，尚未修复漏检或错类。

25项相关测试通过，500份候选几何与类别核验通过，2图独立批量CLI与评测候选精确一致。恢复运行中禁止大模型构造、特征重算、评分头拟合和梯度更新后仍成功，2036份已提交文件哈希不变。首次执行约47.74分钟，缓存恢复约25.36秒，不能混用两种耗时。

500图参与了选型，不代表独立验收通过。用户本次明确跳过保留1000图确认，直接将方法合并主线并刷新已知5000图；该采用依据与独立确认通过分开记录。原专项完整数值及当时后续建议见[历史收尾结论](../artifacts/module3_ap50_v1/conclusions.md)，当前进度见[5000图报告](../artifacts/module3_ap50_formal_v1/report.md)。

## 运行与恢复

从项目根目录运行：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_ap50.py prepare
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_ap50.py run
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_ap50.py report
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_ap50.py verify
```

独立配置为`configs/module3_ap50_v1.json`，输出为`artifacts/module3_ap50_v1/`。每张train预测及训练特征单独原子提交和校验哈希；已有预测不重复运行大模型，特征恢复与checkpoint检查绑定源码、数据、模式和训练身份。checkpoint保留模型、优化器、随机状态、训练标准化与损失。

首次准备运行`prepare`，后续恢复直接运行`run`；已冻结的清单和协议不重新准备。`report`生成自动指标表，完整收尾解释及数据口径以`conclusions.md`为准。

只有产生通过两种子检查的上装候选后，才能运行实验推理：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_ap50.py predict --images /path/to/image.jpg
```

该预测接口只接收图像，复用H1输出并改变选定类别分数；不读取GT。推理结果标为实验候选，不覆盖当前H1采用记录。

[当前状态](../artifacts/module3_ap50_v1/state.json) · [报告](../artifacts/module3_ap50_v1/report.md) · [统一进度](module3_status.md)
