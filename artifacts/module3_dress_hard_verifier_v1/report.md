# 连衣裙难例核验实验

2026 年 12 月 2 日｜本机实验

后续经用户确认，另行完成了原 5,000 张和新 1,000 张诊断对照。以下保留首次开发验收时的记录。 [补充实验报告](followup_report.md)

本轮完成了 2,048 张训练图、1,024 张阈值校准图和原 500 张开发图的对照。三种核验头、两种补报策略共六组，在开发图上都找回了同样的 8 件连衣裙。连衣裙三项 AP 均有提高，上装和下装六项精确一致。补报总精度为 70.83%，低于预定的 80%，因此保留「双核验＋单向去重＋宽松条件 LoRA」为当前默认。原 5,000 张回归与新 1,000 张确认均停在冻结清单阶段。

## 原 500 张图同图对照

| 类别 | 指标 | 当前默认 | 新核验器六组结果 | 变化（百分点） |
| --- | --- | ---: | ---: | ---: |
| 上装 | AP／AP50／AP75 | 47.07%／69.20%／51.30% | 47.07%／69.20%／51.30% | 0／0／0 |
| 下装 | AP／AP50／AP75 | 48.06%／75.24%／49.30% | 48.06%／75.24%／49.30% | 0／0／0 |
| 连衣裙 | AP | 39.99% | 42.44% | +2.44 |
| 连衣裙 | AP50 | 54.61% | 58.15% | +3.54 |
| 连衣裙 | AP75 | 45.15% | 48.50% | +3.35 |
| 连衣裙 | 正确补回／全部补报 | 9／10 | 17／24 | — |
| 连衣裙 | 补报总精度 | 90.00% | 70.83% | −19.17 |

14 条新补报中 8 条正确，新增精度为 57.14%。复核策略未撤回任何旧补报，原先补对的 9 件均保留。原生实例的类别、得分和顺序固定，两类的完整 AP 曲线精确一致。单独回放第 1 项补报调分时，连衣裙 AP／AP50／AP75 分别提高 0.17／0.28／0.36 个百分点，补报集合相同。这笔排序收益单独记录。 [开发评测及逐实例记录](development_evaluation.json)

## 样本、训练和选型

训练集保留原 512 张，按固定哈希新增 768 张连衣裙与其他服饰同图、512 张标注有上装和半裙且无连衣裙、256 张疑似长上衣场景。疑似长上衣以图中无连衣裙且上装框高度至少为图高 40% 筛选，这个条件也可能选中近景普通上装。另从官方 train 自然抽取 1,024 张校准图。训练与校准的商品配对 ID 和图像 SHA-256 无交集，各评测清单的图像哈希也互相隔离。新确认清单排除了 38 份历史清单及已知重复图。 [清单及哈希](subsets/manifest.json)

GroundingDINO、原生 HQ-SAM、OpenCLIP、FG-CLIP2 和现有 LoRA 全程冻结。对实际预测候选拟合三组带 L2 正则的线性头，分别使用原特征、加入上下装空间关系、再给旧规则误放行的明确难负例加两倍权重。用于拟合的明确候选共 3,789 条，其中 521 条匹配连衣裙。满足加权定义的难负例只有 5 条。 [训练记录](training.json)

追加线和撤回线均在校准集上枚举。限定净找回目标增加且原来补对的目标仍受覆盖时，校准网格中的最高补报精度为 72.73%。六组均无合格阈值。开发表采用各组在校准集上冻结的诊断方案，追加线为 0.50，复核策略的撤回线为 0.02。关系特征与难负例加权虽然改变了概率，六组最终在开发图上追加的是同一批实例。 [校准网格](thresholds.json) · [冻结判定](decision.json)

当前默认在开发图仍有 23 件连衣裙缺少类别正确且掩码 IoU 达 0.5 的候选。其中 19 件已有达标轮廓但类别错误、3 件有覆盖框但掩码未达标、1 件缺少覆盖框。当前优先解决核验误报，尤其是真实长上衣和上下装组合与连衣裙难以区分的问题。 [逐目标诊断](development_evaluation.json)

## 运行与复现

20 张图的真实入口与缓存回放逐实例精确一致。旧 512 张训练图复用核对过的检测结果。新增 1,536 张与全部 1,024 张校准图真实运行检测，有非空候选时执行 HQ-SAM。三进程采集训练和校准分别耗时 63.8 和 41.6 分钟，最高单进程 RSS 为 11.43 GB。开发集按协议重算 109 张图的 HQ-SAM 编码与所需解码，耗时约 2.5 分钟。 [真实入口对照](parity.json) · [训练采集](train.json) · [校准采集](calibration.json) · [开发采集](development.json)

在工程根目录使用已配置的本地权重和 Python 环境复核。采集命令会校验已有协议与逐图收据，只有缺失的记录才重新计算。

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_hard_capture.py run parity --workers 2
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_hard_capture.py run train --workers 3
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_hard_capture.py run calibration --workers 3
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_hard_capture.py run development --workers 3
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_hard_verifier.py train
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_hard_verifier.py development
```

306 项相关测试通过。复核了四批逐图收据、冻结选型的证据哈希和报告链接。官方 test 保持隔离。 [采集协议](capture_protocol.json) · [选型协议](study_protocol.json) · [当前默认配置](../../configs/module3_selected_conditional_lora.json)
