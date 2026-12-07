# 模块三 连衣裙补充检测与上下装保护

以冻结的 v4 为基线。在原 v4 预测之后追加连衣裙候选，每张最多两件。同类掩码去重只决定新候选是否加入，新增候选不进入原来的全局 Top-K。原预测的框、掩码、类别、分数和次序按字节核对。复用同一区域的候选关联原实例索引，评测和下游接口都能识别这种关联。

本轮比较三个用于选型的方案，另留原 v4 与旧方案回放作为对照。

|方案|做法|
|---|---|
|局部核验|给已有上装或下装候选额外核验整件连衣裙|
|双信号局部核验|冻结视觉头和原二分类头均支持时才提出补充候选|
|条件补检|仅在上下分件冲突且缺少可信整件候选时，额外用长提示提出候选，再做视觉核验|

冻结 OpenCLIP ViT-B/32 读取掩码内衣物和带上下文的裁图。用原 512 张官方 train 的候选训练低容量线性头，训练目标分别是识别整件和识别能补回的整件。五折按图隔离，只在训练侧为 90% 和 80% 两档精度寻找接受阈值。旧二分类只作对照或第二信号。前景和上下文均采用等比裁图。原框、原生 HQ-only 掩码和 v4 评分继续使用。

500 图先复用上一轮有真实调用收据的三组预测，训练和开发侧对所需裁图执行真实视觉编码。保护门槛是上装和下装的六项指标精确一致，连衣裙 AP 和 AP50 分别增长至少 0.5 个百分点、AP75 不下降。新增预测需恢复至少 5 个原来无正确轮廓的目标，且增量精度达到 80%。重复、错类和无法确认的新增候选计入分母。首次通过的唯一冻结候选进入同图 5000 张真实回归。回归通过后才开启保留的 1000 图独立确认。官方 test 保持隔离。

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_protected.py run
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_protected.py status
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_protected.py resume
```

结果放在 [独立实验目录](../artifacts/module3_dress_protected_v1/)。原 5000 图用于已知回归。上一轮已记录细边缘训练样本不足，LoRA 延续条件试验安排。当前生产默认采用 v4。

## 开发集结果

仅用 OpenCLIP 裁图训练时，原 512 图的分组折外预测没有满足最低精度及样本数的阈值。后续用同一训练清单分别比较冻结 FG-CLIP2 和 OpenCLIP 加 v4 的 36 维原始候选特征。所有训练阈值均从 train 折外预测得到。500 图按相同门槛验收。

|方案|连衣裙 AP|AP50|AP75|恢复目标／新增候选|新增精度|
|---|---:|---:|---:|---:|---:|
|v4|38.25%|51.78%|43.33%|—|—|
|FG-CLIP2|42.14%|57.65%|48.84%|14／19|73.68%|
|OpenCLIP＋v4 特征，权重 0.50|40.67%|55.50%|46.78%|10／14|71.43%|
|两模型同意的局部补充|40.33%|55.07%|46.37%|9／10|90.00%|

四行的上装和下装 AP、AP50、AP75 均与 v4 精确一致。双核验方案只取两套冻结核验器各自去重和限额后的共同区域，保留原 v4 框、掩码、分数和实例顺序。两个核验器原阈值仍取自训练侧。它以完整开发评测通过门槛，作为唯一冻结候选进入原 5000 图真实回归。

双核验继续通过同一入口监控及恢复：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_protected_dual.py status
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_protected_dual.py resume
```

[OpenCLIP 首轮](../artifacts/module3_dress_protected_v1/report.md) ·
[FG-CLIP2](../artifacts/module3_dress_protected_fgclip2_v1/report.md) ·
[OpenCLIP 特征融合](../artifacts/module3_dress_protected_fusion_v2/report.md) ·
[双核验累计报告](../artifacts/module3_dress_protected_dual_v3/report.md)

## 5000 图真实回归

| 类别 | AP（v4 → 双核验） | AP50（v4 → 双核验） | AP75（v4 → 双核验） |
|---|---:|---:|---:|
| 上装 | 52.15% → 52.15% | 73.81% → 73.81% | 57.37% → 57.37% |
| 下装 | 45.60% → 45.60% | 74.33% → 74.33% | 47.24% → 47.24% |
| 连衣裙 | 43.04% → 44.64% | 59.58% → 61.75% | 50.51% → 52.55% |

上装和下装的原始预测、六项指标和逐阈值曲线均精确一致。连衣裙三项分别提高 1.60、2.17、2.03 个百分点，总体 AP 从 46.93% 提高到 47.46%。这些收益来自对已有整件轮廓的重新核验和带来源关联的补充标签。冻结胜出方案使用同一轮原框 HQ-only 掩码。

新增 51 个连衣裙候选，恢复 40 件原来判错类的整件连衣裙，另有 6 个匹配真实上下装、2 个重复、3 个其他或匹配不充分。新增精度为 78.43%，低于开跑前冻结的 80% 线。这是 5000 图唯一未通过的升级项。v4 继续作为默认，独立 1000 图与官方 test 均未运行。

错例图册覆盖全部 11 个未恢复的候选，并附 6 个成功案例。可见失误包括长上装、衣物只露出一部分的裁图，以及真实连衣裙上只圈到上半身的候选。后续优先用这几类错误定义训练侧难负例，并检验候选是否覆盖整件，再决定是否复验。图册的归类和数量使用固定匹配规则。

正式回归共调用 GroundingDINO 5000 次、原生 HQ-SAM 图像编码 4990 次和掩码解码 5368 批次。两套核验器各执行 4751 个图像批次、21548 个裁图。首末逐图收据相距约 223 分钟，三个进程累计逐图时间约 11.10 小时。已复查封存哈希和中断恢复，116 项回归测试通过。

[逐项门槛](../artifacts/module3_dress_protected_dual_v3/evaluation/formal/gates.json) ·
[17 个案例](../artifacts/module3_dress_protected_dual_v3/evaluation/formal/cases/index.html) ·
[交付收据](../artifacts/module3_dress_protected_dual_v3/delivery_receipt.json)
