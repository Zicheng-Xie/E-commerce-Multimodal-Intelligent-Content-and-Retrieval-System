<!-- Archive link paths adjusted for this directory; historical findings preserved. -->
# 模块三技术架构与运行逻辑

更新：2026-11-25。本文描述当前工程；实验成绩与未完成项见 [当前进度](../module3_status.md)，总体导图见 [README](../../README.md)。

## 数据与坐标契约

- 原始服饰标注经 v2 转换，保留全部 polygon、源 bbox、类别 ID 与 SHA-256。
- 内部 bbox 为 xywh，模型 target / prediction 为 xyxy；mask 栅格化与评测对齐原图尺寸。
- 异常图保留在原官方 split 中并标记不可训练，不静默裁正、删除部分 polygon 或移动到其他 split。
- 初始开发清单为 train 211 张、validation 106 张，每类至少 20 / 10 个实例。后续冻结扩样为 train 1000 张（包含原211张、每类至少50实例），validation仍为原106张；官方split保持不变。test不进入本轮训练或评测。

## 训练与评测时序

```mermaid
sequenceDiagram
    participant C as 实验控制器
    participant D as train 数据读取
    participant M as Mask R-CNN
    participant K as checkpoint
    participant V as validation 图像
    participant E as 独立评测器
    C->>M: 官方权重初始化并替换预测头
    C->>M: 冻结梯度与 backbone 运行统计
    loop 每个训练更新
        D->>M: 图像与实例 target
        M->>M: RPN 和 ROI 计算损失并反向传播
        M-->>C: 损失与头部梯度
    end
    C->>K: 模型、优化器、RNG、配置与游标
    V->>M: 仅图像像素
    M-->>E: mask、框、类别与置信度
    V->>E: 评测侧独立读取真值
    E->>E: 逐图重叠，释放 mask
    E-->>C: 类别相关 AP 和类别无关混淆诊断
    C->>C: 选择 checkpoint，保存报告
```

推理不使用 GT 框挑选预测。GT 仅用于训练、离线评测与事后诊断。

## 冻结策略

```mermaid
flowchart LR
    START["进入训练步骤"] --> TRAIN["模型 train 模式"]
    TRAIN --> POLICY{"freeze-policy"}
    POLICY -- "legacy" --> LEGACY["backbone 参数不求梯度，但 BN 仍更新"]
    POLICY -- "eval：当前策略" --> FROZEN["backbone.eval 保持 BN 运行统计不变"]
    FROZEN --> HEAD["RPN、ROI 与预测头继续训练"]
    LEGACY --> HEAD
    HEAD --> BACKWARD["计算损失、反向传播与优化器更新"]
```

仅冻结参数梯度不足以冻结 BN。修正对照中 53 个 BN 层的 159 个运行缓冲区由“更新”变为“不变”，四图 AP50 从 62.62% 提升到 100%。该结果支持修正的有效性，但不证明所有模型误差都源于 BN。

`module3_instances.py` 默认 `--freeze-policy eval`。历史 checkpoint 无策略字段时按 legacy 解释，恢复时须显式传 `--freeze-policy legacy`。`build()` 默认仍保留 legacy，供历史脚本复现；新实验控制器显式指定 eval，不能只看 factory 默认值推断当前实验策略。

## 评测分工

| 路径 | 口径 | 用途 |
| :--- | :--- | :--- |
| 项目内 AP | 按类别、置信度排序、一对一匹配、101 点插值 | 选 checkpoint 与比较配置 |
| 混淆矩阵 | 类别无关、置信度排序、mask IoU≥0.5、一对一匹配 | 识别错类、漏检和多余预测 |
| 固定弱类图 | 预先指定类别，选择最小 image_id | 可视化检查，不改变 AP |

矩阵行是真值、列是预测，索引 0 表示未匹配；不是人为添加的服饰类别。逐类 Precision / Recall 在保存预测的固定阈值下计算，不等同 AP。早期逐 GT 启发式诊断不是该一对一口径，计数不能直接混用。

`InstanceAccumulator` 每图计算 pairwise IoU，只保留标签、分数和紧凑重叠矩阵，不积累全验证集的原图尺寸 mask。通用历史入口仍可能使用原评测路径，正式扩容应复用预算实验中的流式路径。

## 配置与预算恢复

```mermaid
flowchart TD
    LOAD["读取配置、固定子集与权重哈希"] --> ID{"输入身份匹配？"}
    ID -- "否" --> ERROR["拒绝运行或恢复"]
    ID -- "是" --> INIT{"新实验还是恢复？"}
    INIT -- "新实验" --> NEW["指定种子，从官方权重初始化"]
    INIT -- "恢复" --> RESTORE["核对配置和子集，恢复模型、优化器与 RNG"]
    RESTORE --> CURSOR["恢复 epoch 和下一条训练索引"]
    NEW --> UPDATE["执行一个训练更新"]
    CURSOR --> PENDING{"有待完成的验证？"}
    PENDING -- "有" --> EVAL["重新完成整份验证评测"]
    PENDING -- "无" --> UPDATE
    UPDATE --> BUDGET{"剩余预算充足？"}
    BUDGET -- "否" --> SAVE["保存 resume.pt 并标记 incomplete"]
    BUDGET -- "是" --> EPOCH{"本轮训练结束？"}
    EPOCH -- "否" --> UPDATE
    EPOCH -- "是" --> EVAL
    EVAL --> DONE{"整份验证完成？"}
    DONE -- "否：预算到期" --> PARTIAL["保存待验证状态，不纳入完整比较"]
    DONE -- "是" --> REPORT["保存完整指标与 checkpoint"]
    REPORT --> NEXT{"达到计划轮数？"}
    NEXT -- "否" --> UPDATE
    NEXT -- "是" --> SELECT["AP、AP50、较早轮次选择最佳"]
```

续训要求配置和子集身份一致；更改学习率的对照从官方权重重新初始化，不伪装成原配置续训。若在验证期间中断，恢复后重新完成整份验证，再纳入比较。checkpoint 包含模型、优化器、CPU RNG、配置、身份、已完成 epoch、下一条索引、更新步数、历史完整指标与待验证标记。

原配置对照的候选筛选只接纳完成计划的实验：相对基线mask AP至少提高0.01，且AP50不下降。v2中的种子7复验当时预算中断，未加入候选选择；本轮单独恢复完成9轮，按下述固定轮次双种子门槛判断，不重新选择候选轮次。

## 运行与恢复

本地依赖见[项目配置](../../pyproject.toml)的retrieval/dev依赖组，设置 `PYTHONPATH=src:scripts`。以下命令还需要本地数据、权重和checkpoint；仓库不含大型文件。

冻结策略与学习检查（输出目录必须不存在）：

```bash
python scripts/module3_freeze_experiment.py --output artifacts/module3_freeze_policy_new
```

重新执行配置对照：

```bash
python scripts/module3_config_comparison.py --config configs/module3_config_comparison.json --output artifacts/module3_config_comparison_new
```

在另行分配预算后恢复种子 7：

```bash
python scripts/module3_config_comparison.py --resume artifacts/module3_config_comparison_v2/confirmation_seed7/resume.pt --resume-case confirmation_seed7 --output artifacts/module3_seed7_resume_new
```

历史恢复点：已完成7轮，第8轮下一条索引59，目标9轮。本轮已由此在 `artifacts/module3_seed7_confirmation_v1` 完成9轮，新增363次更新，总更新1899。上述命令用于复现恢复过程，不能写入已存在的输出目录。恢复作用域只包含该case，不会重跑另外三个配置；预算仍为30分钟上限，实测训练与验证约155.2秒。

固定轮次双种子报告入口（报告子目录必须不存在）：

```bash
python scripts/module3_seed_confirmation_report.py artifacts/module3_seed7_confirmation_v1
```

该入口固定比较种子42/7各自的第5轮和第9轮，不读取最佳轮次代替第9轮。四组保存预测会重新计算AP、逐类指标和混淆统计。只有两组都达到AP提高至少1个百分点且AP50不下降才输出 `ready_for_scale_design`；未完成验证输出 `incomplete`，否则为 `hold_scale`。通过只允许进入扩样方案设计，不自动扩容。本轮已生成的报告见[复验报告](../../artifacts/module3_seed7_confirmation_v1/paired_report/progress.md)。

生成汇总：

```bash
python scripts/module3_comparison_report.py artifacts/module3_config_comparison_v2
```

## 受控扩样与成本预检

`module3_expand_subset.py`保留旧211张并按稳定哈希完成类别覆盖与补足，冻结1000/106清单、分布、排除日志和证书。新配置通过 `subset_spec` 声明数量与最低实例覆盖，`subset_manifest`验证清单哈希及原发布身份，`regression_subsets`固定原验证记录。未声明时沿用211/106旧规则及身份；换清单不能继承旧训练checkpoint。

```bash
python scripts/module3_config_comparison.py --config configs/module3_scale1000.json --validate-only --output artifacts/unused_training_output
```

该预检核验全部输入文件，不初始化模型或创建训练目录。新规模配置已准备九轮、种子42、官方权重重新初始化；`confirmation_seed: null`关闭自动追加种子训练。配置当前仍设1800秒上限，若下一轮采用建议的60分钟预算，须另存3600秒新配置并记录新哈希。本轮没有运行扩样训练。

`module3_scale_benchmark.py`使用独立临时模型测量5次预热与50次训练更新、5张预热与50张推理以及完整106张流式验证。训练按面积和目标数分层，纳入最大面积与最多目标图片；成本按1000张各层占比加权估算，另加30%余量。基准权重标记benchmark_only，不参加候选选择、也不用于后续扩样初始化。[性能与资源报告](../../artifacts/module3_scale_preflight_v1/progress.md)

## 设备与复现限制

CPU 和 MPS 已支持。本机沙箱外 MPS 真实训练成功；历史四图小配置中 MPS 比 CPU 慢，不能外推到所有规模。本轮对照固定 CPU，不含 CUDA、服务器租用或 MPS 新实验。

`source/` 是执行时快照，与实验 protocol 源码哈希对应；`final_source/` 是随后补齐恢复边界的版本。正式恢复使用当前工程入口；不要把历史源码快照当作当前维护代码。

完整数据、原始图像、官方权重和 checkpoint 需本地准备，具体大小与哈希见 [上传清单](../module3_upload_inventory.json)。实验 manifest 中引用这些未上传文件是预期的复现边界，不代表 GitHub 上存在全部产物。

## 1000张训练的固定参照与中断恢复

新增60分钟配置 `configs/module3_scale1000_60min.json` 显式指定211张第9轮参照、参照checkpoint哈希、原验证清单和固定比较轮次9。参照轮次/清单不符、验证不完整时拒绝比较；最佳checkpoint不代替第9轮。通用报告入口自动转交固定轮次报告器，旧实验仍使用原报告路径。

原进程在第5轮训练后停止，从pending_validation状态恢复；恢复命令的 `--deadline-unix` 保留原绝对结束时间，不重新获得60分钟。最后在第9轮索引415、总更新8415处预算停止。模型/优化器/RNG、8轮完整历史和身份均在恢复checkpoint中；159个BN缓冲区保持不变。

[本轮报告](../../artifacts/module3_scale1000_resume_v1/progress.md)明确区分第8轮诊断结果与未完成的第9轮。下一轮补完需要另行预算；本轮没有自动追加。第5轮中断前完整损失日志未落盘，报告记为未记录。

## 第9轮独立补完与完整比较

此前原60分钟窗口在第9轮索引415停止；本轮使用另行授权的10分钟绝对时间窗口，复用同一配置身份，仅补完585次更新及验证。配置中的3600秒保持checkpoint身份一致，实际本轮上限由 `--deadline-unix` 限制为600秒，不将其误报为新增60分钟。

第9轮AP=14.88%、AP50=26.02%，固定对照211张第9轮9.05%/18.39%，通过预设门槛。最终epoch=9、step=9000、next_index=0、pending_validation=false。第9轮也是最佳开发checkpoint，下一阶段安排种子7而非自动扩大数据。

报告入口复算保存预测并检查完整106张验证；记录损失的更新数单独列出，跨进程时不将最后一段当作整轮平均值。最新收据与权重哈希见[完成报告](../../artifacts/module3_scale1000_completion_v1/progress.md)，旧中断报告继续保持历史描述。

## 1000张双种子与训练段日志契约

种子7配置独立使用自己的211张第9轮参照，checkpoint哈希锁定；官方初始化、九轮、1000/106清单及除seed外的模型超参数与种子42一致。报告种子由配置读取，不写死为42；种子7完成后路由到双种子汇总，不重复启动种子7。

每次更新后先关闭写入的JSONL损失记录，再提交checkpoint游标。checkpoint新增可选 `training_segments`，包含epoch、路径、起止step、索引与耗时；旧checkpoint无该字段时兼容读取，不伪造历史损失。预算恢复在新目录创建新段，读取时核对连续step、拒绝重复/错位记录；报告按已提交的段合并。保留被checkpoint引用的JSONL及原实验目录，才能保留完整损失证据。

`module3_scale_pair_report.py`核对两种子的输入哈希、原验证记录及除seed外的训练配置，固定第9轮分别对照各自211张第9轮。只有两组都完成并过门槛才通过；不能用最佳轮次、跨种子参照或平均值替代。四组混淆计数与逐类CSV分开保存，AP仍用类别相关匹配。

[双种子报告](../../artifacts/module3_scale1000_joint_v1/progress.md)已确认总体门槛通过，但短袖外套两组均退化到0，下一步优先弱类类别判别诊断，不自动扩大数据或进行新训练。

## 类别3分阶段追踪：GT只在输出后匹配

`segmentation_probe.py`提供 `probe_pixels(model, pixels)`，不接收标注。它重现当前安装版本torchvision的阈值、小框、分类别NMS和数量限制，保留每阶段proposal索引、logits、全部类别分数和回归框，并与标准RoIHeads和完整图像前向核对。`match_gt(probe, gt)`只用于推理后的诊断；类别覆盖IoU≥0.5不等同AP或一对一混淆计数。

```mermaid
flowchart LR
    IMAGE["仅图像"] --> RPN["RPN候选"] --> ROI["分类分数与各类回归框"]
    ROI --> SCORE["原分数筛选 score > 0.05"] --> SIZE["原小框过滤"] --> NMS["原分类别NMS"] --> CAP["原数量限制"] --> PRED["正式预测"]
    GT["GT标注"] --> AUDIT["事后坐标与候选覆盖匹配"]
    RPN -.-> AUDIT
    ROI -.-> AUDIT
    PRED --> AUDIT
    SCORE -. "类别3覆盖10到0" .-> FINDING["优先检查分类打分阶段"]
```

入口 `scripts/module3_class3_diagnosis.py`读取4个已有第9轮checkpoint，固定90张训练诊断图与原106张验证图，不创建优化器或训练步骤。四模型的追踪与784次标准前向比较、424次历史预测比较均通过；模型state_dict摘要及checkpoint文件哈希前后相同。原始60张类别3标注画廊与字段核对独立保存，语义不确定时保留未决，不自动改标。

新增诊断报告将训练原211张与新增789张分队列，并核对真实训练日志的遍历顺序。顺序是待验证假设：每轮固定清单中，1000张最后508次更新无类别3；不把该事实直接写成唯一根因。下一阶段只改变逐轮顺序，不改变每图次数和训练总更新数。[当前诊断报告](../../artifacts/module3_class3_diagnosis_v1/progress.md)


## 逐轮顺序对照与恢复身份（本轮已完成）

同1000/106清单、种子42、九轮9000次更新和原优化器配置保持一致。`frozen_manifest` 保留历史顺序；`epoch_hash_shuffle_v1` 按 `SHA256(module3-order-v1:{seed}:{epoch}:{image_id})` 排序，完全不消耗模型RNG。每轮每图恰好一次，不加权、不重复采样。

```mermaid
flowchart TD
    MAN["冻结的1000张train清单"] --> POLICY{"order_policy"}
    POLICY -->|frozen_manifest| OLD["原清单顺序"]
    POLICY -->|epoch_hash_shuffle_v1| HASH["种子、轮次、图像ID独立哈希排序"]
    OLD --> ORDER["保存完整ID排列、来源索引和排列哈希"]
    HASH --> ORDER
    ORDER --> TRAIN["按排列位置训练，每轮每图一次"]
    TRAIN --> CK["保存排列策略、轮次、哈希与下一排列位置"]
    CK --> CHECK{"恢复身份与排列一致？"}
    CHECK -->|否| STOP["拒绝恢复"]
    CHECK -->|是| NEXT["恢复模型、优化器和RNG，继续排列"]
    TRAIN --> EVAL["原106张validation独立评测"]
    EVAL --> GATE["固定第9轮：类别3 AP50非零且总体AP/AP50不下降"]
```

旧checkpoint缺失顺序字段时仅允许按原清单顺序解释。日志 `index` 为排列位置，`source_index` 为冻结清单的来源索引；两者不能混用。60项测试已覆盖逐轮覆盖、随机状态隔离、排列篡改拒绝及连续/中断恢复参数一致性。本轮固定第9轮门槛已通过，60项测试通过；单种子结果支持顺序因素，尚未证明跨种子稳定或唯一根因。


本轮9000条实际日志与九轮排列已逐条核验，334个backbone张量与参照相同，159个BN缓冲区不变；严格相同RPN区域的分类头打分与实际RPN预测分开保存。详见[机制报告](../../artifacts/module3_order_shuffle_v1/stage_diagnostics/progress.md)。

```mermaid
flowchart LR
    OLD["1000张双种子总体通过，但类别3均为0"] --> TRACE["四模型：分数筛选失效与固定顺序风险"]
    TRACE --> ORDER["种子42：仅逐轮打乱，九轮完成"]
    ORDER --> PASS["AP 18.74%、AP50 32.31%、类别3 AP50 9.05%"]
    PASS --> COST["保留多余预测增加与部分弱类退化"]
    COST --> SEED7["下一步：种子7同协议复验"]
    SEED7 --> GATE{"各自固定第9轮门槛均通过？"}
    GATE -->|是| SCALE["再制定扩样与GPU成本方案"]
    GATE -->|否| DIAG["保留失败，继续单因素诊断"]
```

复现入口（新输出目录；不自动运行）：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_config_comparison.py --config configs/module3_order_shuffle_seed42.json --output artifacts/module3_order_shuffle_new
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_scale_training_report.py artifacts/module3_order_shuffle_new
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_order_diagnosis.py artifacts/module3_order_shuffle_new
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_order_receipt.py artifacts/module3_order_shuffle_new
```

`minimum_ap_gain` 是通用入口遗留字段；本轮由 `comparison_policy=class3_recovery_no_overall_drop` 决定门槛，实际阈值与类别3条件另存于analysis/decision.json，不将旧的1个百分点增幅规则混入顺序对照。
