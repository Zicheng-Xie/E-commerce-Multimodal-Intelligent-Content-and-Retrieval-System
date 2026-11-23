# 模块三当前进度与推进路线

更新：2026-11-24。当前维护分支为 `module3-dev`。本页是最新状态，旧实验 Markdown 继续保留当时的描述。

## 已完成与未完成

| 环节 | 当前状态 | 证据 |
| :--- | :--- | :--- |
| 数据发布 | 官方划分不变，v2 完成；训练可用 189,381 张 | [扫描报告](../data/module3_segmentation_official_v2/scan_report.json) |
| 模型工程 | 13 类 Mask R-CNN、CPU/MPS、训练恢复与独立推理 | [架构说明](module3_architecture.md) |
| 冻结修正 | backbone 梯度及 BN 运行统计冻结，头部继续训练 | [冻结对照](../artifacts/module3_freeze_policy_v1/progress.md) |
| 四图学习检查 | 100 步 AP50=100%，通过原定 0.8 门槛 | [实验摘要](../artifacts/module3_freeze_policy_v1/summary.json) |
| 开发子集 | 固定 211 张 train、106 张 validation，五轮训练完成 | [固定清单](../artifacts/module3_learning_v1/subsets.json) |
| 配置对照 | 延长训练、lr=.003、384/576 三组均完成 | [对照 CSV](../artifacts/module3_config_comparison_v2/comparison.csv) |
| 候选模型 | 种子 42，原配置延长训练第 9 轮，AP=9.05%、AP50=18.39% | [候选清单](../artifacts/module3_config_comparison_v2/selected_checkpoint.json) |
| 独立种子复验 | 种子 7 仅完成七轮验证，第八轮中断，未复验通过 | [恢复核验](../artifacts/module3_config_comparison_v2/confirmation_resume_verification.json) |
| 正式验收 | 全量训练、完整官方 validation、正式 test 推理尚未开展 | 本页与实验协议 |
| 后续功能 | 语言定位、属性抽取、证据问答尚未交付 | [总体架构](../README.md#系统架构) |

## 本轮核心结论

- 冻结策略修正解决了已观测的小样本训练/推理问题：相同四图 AP50 从 62.62% 到 100%。这不是泛化验收，也不是 BN 为所有错误唯一原因的证明。
- 原配置五轮基线为 AP=6.57%、AP50=14.58%；延长训练第九轮分别提高 2.49 / 3.80 个百分点。学习率提高或仅提高分辨率未胜过该候选。
- 候选仍存在明显弱类和误检：背心 AP50 为 0；一对一诊断错类106、漏检20、多余预测675。不能因总体 AP 提高而忽略类间差异。
- 种子 7 完整第七轮为 AP=6.45%、AP50=16.09%，尚未完成计划九轮，不能宣称稳定收益。缺少同种子基线，也不能据此做统计显著性结论。

## 预算与恢复状态

正式配置对照运行约1800.7秒，含最终保存；30分钟预算到期后未继续训练。恢复点保存了完成七轮后的模型、优化器、RNG、配置与第八轮的下一条索引59。实际加载核验通过，无额外反向传播。

初始配置对照 v1 因新续训参数未注册，在基线分析后终止，未开展配置训练；修复后正式运行 v2。该失败记录保留在 [run_status.json](../artifacts/module3_config_comparison_v1/run_status.json)，没有覆盖或冒充完整实验。

## 测试与输入核验

分支内26项核心测试通过，本地工作区加数据审计回归共30项通过。317组开发图片与标注哈希均核对通过；两个split的开发清单无字节完全相同图片。近重复图与同商品家族重叠未全面核验。

原始数据test不参与本轮训练、评测或调参。固定106张validation已经反复用于开发，不能把它称为未接触的独立验收集。

## 后续推进顺序

1. 在下一轮明确预算内恢复种子7至计划轮次，比较同训练轮次的结果。
2. 检查候选的混淆矩阵与弱类案例，优先处理背心、长袖上衣等类别；不通过改显示阈值重写AP。
3. 决定是否增加训练样本或做类别采样/局部解冻对照，每次固定一个变化因素。
4. 扩大规模前固定验证协议，测量有代表性的吞吐和内存，再决定是否需要CUDA服务器。
5. 模型与配置冻结后才进入完整官方validation报告与正式test推理；随后接入语言定位、属性和问答。

## 文档阅读顺序

- [README](../README.md)：导图、架构、开发逻辑与实测总览。
- [技术架构](module3_architecture.md)：冻结、GT隔离、评测与预算恢复。
- [配置对照报告](../artifacts/module3_config_comparison_v2/progress.md)：全部配置、逐类结果与失败案例。
- [阶段历史](module3_segmentation.md)：保留按日期记录的演进过程。
- [上传与复现边界](module3_git_handoff.md)：哪些文件在仓库，哪些仍需本地准备。
