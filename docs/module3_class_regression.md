# 模块三：已知5000图的上装与下装退步归因

2026-11-27完成。承接5000图基线、106图提示词与聚合规则对照；本轮只读缓存，没有训练、新模型推理、SAM 3实测或保留1000图推理。

新旧原始mask AP及逐类AP/AP50与历史值精确一致。补齐了box/mask AP75、十个IoU阈值曲线、PR曲线、固定几何辅助类别/排序/去重复诊断，以及遮挡、视角、尺寸和多目标分组。

核心发现是上装高分额外预测及排序值得优先处理；下装框AP已提高，mask AP75却下降，需同时检查相同框下的轮廓输出。只纠类别或去重复不足以修复全部退步。原生SAM质量分未校准，本轮未把它与DINO分数相乘作为新默认。

[结论与下一轮两项对照](../artifacts/module3_class_regression_v1/conclusions.md) · [完整曲线与指标](../artifacts/module3_class_regression_v1/report.md)

## 复现

从项目根目录运行：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_class_regression.py
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_quality_audit.py
```

入口固定读取`data/module3_grounded_official_v1/formal.jsonl`和`artifacts/module3_grounded_v1/{legacy,grounded}_formal/`；输出为独立的`artifacts/module3_class_regression_v1/`，不会重写旧预测。源码、输入协议及历史指标哈希固定；变化时拒绝混用缓存。每张图单独原子保存重叠表，恢复时仍校验历史预测与输入身份。`--output`仅改变输出位置，不改变清单或模型；分数审计使用上述默认交付目录。

辅助诊断始终与原始模型成绩分开标记，GT不进入预测接口。它们分别运行、不可相加，不作为完整TIDE或严格理论上界。分组是整图包含属性值，保留所有目标，各组可重叠；不在组内调参。

37项相关测试通过；完整缓存恢复检查未重算mask IoU，三张曲线均已实际查看。新增500张开发清单、评分头训练及相同框HQ-only对照属于下一轮，当前尚未执行。
