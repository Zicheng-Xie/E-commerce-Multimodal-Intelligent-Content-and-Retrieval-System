# 模块三三大类基线第二阶段

统一主线是 GroundingDINO → 官方原生HQ-SAM → 三大类基线 → 分阶段诊断 → 一轮单因素优化建议 → 13类二级识别。第二阶段保持第一阶段的模型、配置、5000张清单和预测不变，不追加训练或test。

## 执行顺序

后续控制器先等待现有5000图控制器完成并释放锁，核对完整评测收据后，才安装已测试的报告状态修正与GT辅助评测隔离检查。修正只涉及报告状态和评测入口保护，保留第一阶段完整源码快照，不改变AP算法和预测核心。

随后依次读取新旧模型的5000张缓存，重算AP并与原值逐项核对，生成逐目标诊断、逐类CSV与固定案例。接着在独立106张开发图上运行相同配置的完整链路和正确框辅助分割，最后运行回归并生成汇报候选。

执行状态见 [第二阶段控制器](../artifacts/module3_grounded_v1/phase2/pipeline.json)；完整指标未生成前，不把排队任务写成已经完成。

## 诊断口径

每个真值目标按固定顺序检查：

1. 所有候选框都未达到框IoU≥0.5：框未覆盖。
2. 有覆盖框，但没有同顶层类别的覆盖框：类别冲突。
3. 有同类覆盖框，但这些框对应的mask均未达到IoU≥0.5：轮廓未达匹配线。
4. 同类框和对应mask均达到要求：阶段覆盖通过。

这是逐GT独立覆盖，不是一对一AP。预测侧另按分数从高到低进行同类mask一对一匹配；若同类目标已经由高分预测匹配，后来的同类重叠才计重复。其余区分错类重叠和其他未匹配，不把全部额外预测称为背景误检。每个原因按图像ID取前6张，不挑选最好或最差的图片。

原始13类、遮挡、视角、缩放和来源继续保留在逐目标诊断中，但不宣称已经有二级预测。诊断源码、清单和预测身份绑定到输出协议，不能把不同版本的诊断混合复用。

## 开发集与GT辅助隔离

106张来自已有development清单，与正式5000张不重叠。完整链路只接收图片；GT辅助检查向HQ-SAM提供正确框，GT类别仅用于统计与结果标记，不作为预测类别；不调用检测结果代替真值。辅助结果保留独立用途标记，写diagnostic_summary.json，不提供正常AP入口需要的run_summary.json；评测入口进一步拒绝带GT辅助标记的输入。

106张成绩不替代5000张正式结果。GT框IoU、Dice与端到端AP是不同指标，不能把它们直接相减解释为检测损失。下一轮建议根据GT阶段缺口和预测错误分别形成，本轮不自动改变提示词、阈值或启动微调。

## 运行入口

诊断已有预测：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_top3_diagnostics.py cached --manifest data/module3_grounded_official_v1/formal.jsonl --predictions artifacts/module3_grounded_v1/grounded_formal --reference artifacts/module3_grounded_v1/grounded_evaluation/metrics.json --output artifacts/module3_grounded_v1/phase2/grounded_diagnostics
```

独立GT框诊断：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_top3_diagnostics.py oracle --manifest data/module3_grounded_official_v1/development.jsonl --output artifacts/module3_grounded_v1/phase2/development_gt_boxes
```

第二阶段完整运行使用`module3_top3_followup.py`。文档运行时与渲染器通过`--document-python`、`--doc-renderer`指定已由Codex文档工具定位的路径，实际启动参数保存在phase2/launch.json。控制器中断时使用相同参数恢复，已完成的图片会验证并复用；缓存诊断会重新核验预测和AP。

第二阶段安装报告修正以后，第一阶段当前工作区脚本与其冻结快照有所区别。不要再次用第一阶段控制器覆盖原输出；第一阶段复现应读取source_native或source_legacy，第二阶段恢复使用followup入口。

## 文档交付

第二阶段报告计划包含正式同图比较、找框／分类／轮廓统计、106图分离检查，以及下一轮的一项优先建议。Word在工作目录先生成候选并渲染，保持五号宋体／Arial、首行缩进两字符、单倍行距、不超过6页。逐页视觉检查后才替换正式Word；候选生成或渲染完成不等于已经发布。

[第一阶段运行说明](module3_grounded_baseline.md) · [当前主线进度](module3_status.md) · [当前架构](module3_architecture.md)。

[独立结果核验与正式发布](module3_delivery.md)提供只核验、只重建Word和发布已检查候选三项操作，文档失败时不重新推理。
