# 模块三检测提示优化实验

本轮承接已完成的预训练分割基线和分阶段诊断：GroundingDINO → 官方原生HQ-SAM → 三大类检测提示对照 → 条件扩样 → 13类二级识别。历史5000图AP为38.04%、AP50为59.89%；522个目标没有覆盖框，504个有覆盖框但类别冲突。本轮检验提示是否能改善检测并带动最终分割，不改变HQ-SAM、阈值、缩放或候选清理。

## 实测结论（2026-11-27）

106图对照已经完成：B0 AP/AP50为33.05%/50.30%，B1为33.64%/51.29%，B2为14.47%/23.58%。B1的AP提高0.5948个百分点，没有达到预设1个百分点门槛；B2类别冲突由10增至54，三类AP均下降。两组均未通过，默认保留B0，未启动1000图推理，不改变原筛选规则。

5图真实兼容检查的框、分数和mask差异为0，93项相关回归通过。新增B1/B2累计预测约19.10分钟，另计5图检查、模型加载、评测和出图。固定四栏案例包括改善与退步，已检查代表案例。[完整结果与原因分析](../artifacts/module3_grounded_prompt_v1/analysis.md)。

## 配置和接口

配置为`configs/module3_grounded_prompt_v1.json`。B0保留原10词；B1在末尾追加blouse、tank top、trousers；B2使用短袖/长袖上装、外套和连衣裙等13个短语。所有词仍映射为上装、下装、连衣裙，二级预测为空。短语内部token取最大分数，短语之间取最高分；配置切换不修改历史模块的全局常量。

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_grounded_prompt.py prepare
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_grounded_prompt.py run
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_grounded_prompt.py report
```

默认输出为`artifacts/module3_grounded_prompt_v1/`；三个入口均接受`--config`和`--output`。`run`顺序执行5图一致性、106图开发对照、选择及条件扩样，重复运行会核验并复用已经提交的逐图预测。配置、源码、清单或模型身份变化会拒绝复用；运行锁防止重复启动。实际异常会中止并记录失败，不能当作空预测完成。

## 数据和选择规则

106张开发图沿用原清单。新增1000张从官方v2 validation有效记录中排除106图和历史5000图后，按`SHA-256("module3-grounded-prompt-v1:"+image_id)`、再按ID排序选取，保留全部标注，不换图。已冻结清单共有1640个目标：上装720、下装633、连衣裙287，覆盖全部13个原始类别，612张为多目标图。准备清单不等于已经运行1000图推理。

先对106图清单前5张做真实B0兼容检查：类别、触发词索引、实例顺序及二值mask一致，框和分数绝对误差不超过1e-6。通过后复用历史106图B0预测，并在本轮目录重新核验评测，原结果不覆盖。

B1、B2均在完整106图完成后，按未取整的指标筛选：AP至少提高1个百分点，AP50不下降，任一大类AP或AP50下降不超过2个百分点。通过者按AP、AP50降序选择，完全同分选B1。没有方案通过时停止扩样；唯一胜出方案与B0在同一新增1000图对照，使用相同条件判定是否确认。不能根据确认集结果继续改词或改测另一候选。

## 证据与恢复

`protocol.json`及`subsets/`固定实验依赖与清单，`source/`保存运行源码。`parity.json`保存兼容性检查；`development_decision.json`与条件生成的`confirmation_decision.json`保留逐项通过/失败原因。每个方案的预测包括无损mask、坐标、类别、检测分数、触发短语和HQ-SAM质量分数，以及含哈希的逐图收据。

各`*_evaluation/`目录包含总体和逐类指标、混淆统计、遮挡/视角/缩放/多目标分组、框IoU、阶段错误、CSV和校验封条。`comparison/<方案>/`保存原图、GT、B0、候选的四栏图；开发图沿用原案例ID并增加按ID选取的覆盖改善/退步案例，确认图每种错误按ID取前6张。

进度和结果以[本轮报告](../artifacts/module3_grounded_prompt_v1/progress.md)、[机器状态](../artifacts/module3_grounded_prompt_v1/summary.json)和[指标表](../artifacts/module3_grounded_prompt_v1/comparison.csv)为准。没有改善同样是完整实验结果，不改写成模型通过验收。当前不训练、不使用test、不租服务器、不上传GitHub。历史5000图已经参与诊断，不能作为未见的最终验证集。
