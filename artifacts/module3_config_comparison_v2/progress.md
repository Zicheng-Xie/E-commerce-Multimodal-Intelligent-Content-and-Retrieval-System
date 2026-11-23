# 模块三训练配置对照（固定开发子集）

211张train、106张validation，沿用官方划分和固定清单。CPU，冻结backbone统计量；test未使用。所有成绩仅用于开发，不是完整validation或官方COCO验收。

|实验|状态|最佳轮次|mask AP|AP50|
|---|---|---:|---:|---:|
|baseline5|completed|5|6.57%|14.58%|
|long10|completed|9|9.05%|18.39%|
|lr003|completed|4|5.88%|11.95%|
|resolution384|completed|3|7.22%|16.79%|
|confirmation_seed7|incomplete|-|未完成|未完成|

最佳checkpoint按AP、AP50、较早轮次选择；候选还需AP比基线至少高1个百分点、AP50不下降。未完成实验不参与候选选择。延长训练组继承旧实验前5轮，比较时计算预算不同，不能把额外训练收益解释为等算力优势。

筛选候选：long10。总耗时1800.7秒，预算1800秒。预算检查按训练更新/验证图像边界进行，保存与最终汇总存在少量收尾开销。

## 基线混淆诊断

类别无关、置信度排序、mask IoU≥0.5的一对一匹配：错类104、漏检24、多余预测849。预测阈值沿用0.05；矩阵和Precision/Recall不替代类别相关AP，不与上一轮逐GT启发式错误计数混用。

|真值|预测|数量|
|---|---|---:|
|short sleeve top|sling|8|
|short sleeve top|short sleeve outwear|7|
|trousers|skirt|6|
|vest|sling|6|
|sling dress|skirt|5|
|long sleeve dress|short sleeve outwear|5|
|shorts|skirt|5|
|long sleeve outwear|short sleeve outwear|5|

## 候选逐类结果

|类别|基线AP50|候选AP50|候选mask AP|GT实例数|
|---|---:|---:|---:|---:|
|short sleeve top|14.47%|19.10%|8.79%|21|
|long sleeve top|0.46%|3.69%|2.02%|15|
|short sleeve outwear|14.04%|11.71%|2.48%|10|
|long sleeve outwear|5.91%|23.21%|8.45%|10|
|vest|0.00%|0.00%|0.00%|10|
|sling|15.45%|23.68%|9.82%|10|
|shorts|15.17%|21.37%|9.91%|13|
|trousers|51.28%|57.86%|28.28%|27|
|skirt|30.63%|32.94%|21.49%|17|
|short sleeve dress|10.40%|10.89%|9.80%|10|
|long sleeve dress|5.66%|4.21%|1.71%|10|
|vest dress|4.92%|4.48%|2.98%|10|
|sling dress|21.17%|25.88%|11.95%|10|

## 独立种子复验

尚未完成独立种子复验；若保存了中断checkpoint，配置、子集身份、优化器、随机状态及下一条训练索引均已保留。不得把部分轮次结果视为完整复验。

## 文件与复现

- protocol.json记录预算、输入身份与配置；source/保存执行时源码与配置快照。
- 各epoch目录保存checkpoint、损失、时间、进程RSS高水位、AP、confusion.json/csv/html与逐图NPZ。RSS为当前进程生命周期高水位，不是各轮独立峰值。
- baseline_diagnostics/weak_visuals及selected_weak_visuals按预先指定弱类和最小image_id选图，没有按预测好坏挑选。
- checkpoint/config/subset不匹配时拒绝续训；预算中断可用--resume和--resume-case在新目录恢复。
- 原始数据和大型checkpoint仅本地，未同步GitHub，未租服务器。

后续先检查候选的弱类变化与预算/种子复验，再决定是否扩大训练样本；本轮不直接开启全量训练。

## 本轮结论与中断状态

三个主对照均完整完成。种子42候选为long10第9轮：AP=9.05%、AP50=18.39%，相对原基线分别提高2.49和3.80个百分点。学习率0.003组最佳第4轮AP=5.88%、AP50=11.95%；384/576组最佳第3轮AP=7.22%、AP50=16.79%，未满足AP至少提高1个百分点的筛选条件。

种子7复验完整评测到第7轮（AP=6.45%、AP50=16.09%），第8轮训练到下一条索引59时预算到期。它尚未完成原定9轮，因此不能宣称收益稳定或复验通过。已实际加载resume.pt核验模型张量、优化器、RNG与游标，无额外反向传播；见confirmation_resume_verification.json。

候选的一对一诊断仍有106个错类、20个漏检和675个多余预测（基线104/24/849）。AP提升并未消除弱类问题，背心AP50仍为0，不能只凭总体指标推进业务验收。

30项相关测试通过。配置/身份不匹配拒绝恢复；新增边界覆盖验证中断和confirmation_seed7的恢复元数据。当前目录source/是运行启动时快照，final_source/是随后补齐恢复边界的最终实现；普通实验训练路径在本轮运行中没有切换。protocol.json中的源码哈希对应source/。

最初v1启动因新续训参数未注册而在基线分析后终止，没有执行配置训练；已修复并保留该目录的run_status.json。v2是本轮正式结果，不覆盖早期产物。

后续可在明确分配下一轮预算后恢复种子7（输出目录必须全新）：

```bash
.venv-mac/bin/python scripts/module3_config_comparison.py --resume artifacts/module3_config_comparison_v2/confirmation_seed7/resume.pt --resume-case confirmation_seed7 --output artifacts/module3_seed7_resume_v1
```

恢复是独立作用域的运行，不会重跑其他配置；依旧需要相同配置文件、子集和原始数据。恢复完成后先比较同训练轮次的结果，再决定是否扩大到更多训练样本。当前不新增服务器、全量训练或GitHub写入。
