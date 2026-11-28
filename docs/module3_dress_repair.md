# 连衣裙专项：真实推理、开发对照与恢复

## 本轮使用的数据与模型

保持原512张train、500张开发图、5000张历史诊断图，合计6012张，不重新抽样。全部图片重新经过GroundingDINO；有候选框时执行官方原生HQ-SAM编码与HQ-only解码，无框时提交空预测并记录SAM调用为0，不伪造模型执行。两套大模型权重冻结，原上装、下装评分头保持不变，只新增连衣裙评分及类别纠正候选。

配置：`configs/module3_dress_repair_v1.json`；产物：`artifacts/module3_dress_repair_v1/`。原保留1000图和官方test不进入训练、推理或选型。本轮不上传GitHub、不租服务器、不改变旧结果。

## 运行入口

完整执行或在原控制器结束后恢复：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_repair.py resume
```

查看进度和刷新文档（不启动模型）：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_repair.py status
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_repair.py report
```

阶段入口：`prepare`冻结原始协议；`infer --split train|development|formal --workers 2`运行指定清单；`train`在训练、开发推理都齐全后拟合/恢复轻量头并完成开发选优；`evaluate --split development|formal`在候选冻结后生成完整指标与诊断；`diagnose`生成同一套评测与错误产物。只有完成相应完整清单才能标记该阶段完成。

已在运行时以`status`查看，不重复启动控制器。每个推理split和训练阶段有独占锁；图片成功保存NPZ、特征后才原子提交收据，程序异常保留待补清单，不能冒充空预测。缓存只允许复用本轮、同协议、同输入哈希的完成项。

## 推理、监督与评测的边界

- `dress_inference`只向公开预测器传图片路径，直接计数DINO前向、SAM编码和mask解码；图像/标注哈希在预测器外核查。
- 原生模型输出保留原始检测分数、10短语分数、HQ-only mask与质量分，36维特征不含标注。
- 训练侧根据官方train GT生成质量和类别标签；验证侧单独匹配GT并计算AP，绝不把验证标签写入区域特征。
- 同一张图共享一次真实上游前向，分别生成当前H1_AP50和候选结果。D1只改分数；D2可改指定类别，框、mask、候选数量不变。
- D2新类别使用对应评分头，从原始检测分数计算一次混合分数。`original_labels`及逐实例变更收据保留原分类与纠正理由，不改写原始13类GT或伪造二级预测。

## 固定的实验与升级条件

D1对照linear／MLP16连衣裙评分，D2对照0.8／0.9纠正阈值、0.2概率优势。固定种子42选型和导出，种子7只复验改善方向；两种子均100轮。标准化仅用train，分类头对训练类别做频率平衡。训练候选不足预定数量时关闭相应分支，不扩样或伪造checkpoint；无法训练新头时仍完成当前版本的全规模诊断。

开发500图上要求：连衣裙AP和AP50各增加至少1个百分点；总体AP增加；上下装AP50不下降；上下装AP/AP75各下降不超过0.5个百分点；连衣裙AP75不下降。通过者按连衣裙AP、AP50、总体AP排序，同分偏向D1。未通过则冻结最佳诊断候选，仍完成5000图，但不具备升级资格。

完整5000图只评测唯一冻结候选，不回头改词、换阈值或另选候选。默认升级还要求同样的5000图条件通过、种子7开发结果改善方向一致、真实单图/批量接入与回归检查通过。新发布采用schema v3；v1/v2配置仍可显式加载。历史5000图为已知诊断集，不冒称独立未见确认。

## 错误分析如何回答“被拆成两件了吗”

逐个连衣裙GT分别记录：整件轮廓达标但错类、没有正确候选但已有整件错类候选、疑似上下装拆分、缺少覆盖框、框覆盖但mask不准。同时检查真实上下装被误认为连衣裙的反向事件。

拆分自动规则为两部分各覆盖至少20%GT、各至少一半mask在目标内、上装中心在下装上方、并集IoU≥0.5，并标出是否对应其他有标注衣物。该规则产生候选，不能替代看图确认，也不用于直接拼接预测mask。按ID固定选案例，并把“自动筛查”和“视觉核查支持”分开记录。四种连衣裙细类报告错误分布，不报告尚未实现的13类AP。

## 产物与耗时口径

`inference_protocol.json`绑定模型身份与上游代码；`experiment_protocol.json`绑定训练、纠正及评测代码。两者分开冻结，防止报告开发迫使大模型重复跑。`fresh/`保存真实预测、特征及调用收据；`checkpoints/`保存模型、优化器、随机状态和配置；`decision.json`冻结开发选择；`evaluation/`分别保存500/5000图指标、逐目标事件、分组、混淆和固定案例。

开发候选的全部D2逐实例改类记录可通过`module3_dress_candidate_audit.py`重建，包含原类别、新类别、概率、GT侧事后诊断和checkpoint哈希，重新计算的指标必须与冻结结果精确一致。`module3_dress_rank_cases.py --split development|formal`生成全局排序案例页，分别展示达标候选提前、低质量候选后移及反向退步；这些事后工具不修改模型或选择决定。全局排序变化与单图AP不同，不能把评分收益写成轮廓修复。

完整流水线收尾后，重建带解释、分组CSV和当前默认架构的最终汇总：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_rank_cases.py --split formal
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_readout.py
```

`readout`要求完整5000图评测与采用判定已经存在，核验全部6012张的真实前向次数后才生成汇总；不会启动大模型或改变候选。基础`report`用于日常进度刷新，若刷新后需要完整解读，再执行上述最终汇总步骤。

每进程耗时相加不等于并行墙钟。训练小头的耗时不包含之前的模型推理；恢复校验耗时不冒充推理速度。完整恢复检查禁止模型构造和拟合，重新核对模型、图片、标注与所有完成文件哈希。收尾真实推理2张开发图检查候选包装器，再用其中1张检查已发布schema v3的公开包装器，与已评测候选精确对照；共3次重复QA前向，不增加6012张独立图片数。

[当前进度](module3_status.md) · [实验报告](../artifacts/module3_dress_repair_v1/report.md) · [中文架构](module3_architecture.md) · [鞋包帽准备](module3_accessory_preparation.md)
