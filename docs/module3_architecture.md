# 模块三技术架构与运行逻辑

更新：2026-11-24。本文描述当前工程；实验成绩与未完成项见 [当前进度](module3_status.md)，总体导图见 [README](../README.md)。

## 数据与坐标契约

- 原始服饰标注经 v2 转换，保留全部 polygon、源 bbox、类别 ID 与 SHA-256。
- 内部 bbox 为 xywh，模型 target / prediction 为 xyxy；mask 栅格化与评测对齐原图尺寸。
- 异常图保留在原官方 split 中并标记不可训练，不静默裁正、删除部分 polygon 或移动到其他 split。
- 固定开发清单为 train 211 张、validation 106 张；每类分别至少 20 / 10 个实例。test 不进入训练或本轮评测。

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

候选筛选只接纳完成计划的实验：相对基线 mask AP 至少提高 0.01，且 AP50 不下降。种子 7 复验在本轮预算到期时停止，不加入候选选择。

## 运行与恢复

先安装 [依赖](../requirements-module3.txt)，设置 `PYTHONPATH=src:scripts`。以下命令还需要本地数据、权重和 checkpoint；仓库不含大型文件。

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

最新恢复点：已完成 7 轮，第 8 轮下一条索引 59，原目标 9 轮。恢复作用域只包含该 case，不会重跑另外三个配置。配置文件当前仍为约 30 分钟预算，命令不会因只剩两轮就自动改变预算上限。

生成汇总：

```bash
python scripts/module3_comparison_report.py artifacts/module3_config_comparison_v2
```

## 设备与复现限制

CPU 和 MPS 已支持。本机沙箱外 MPS 真实训练成功；历史四图小配置中 MPS 比 CPU 慢，不能外推到所有规模。本轮对照固定 CPU，不含 CUDA、服务器租用或 MPS 新实验。

`source/` 是执行时快照，与实验 protocol 源码哈希对应；`final_source/` 是随后补齐恢复边界的版本。正式恢复使用当前工程入口；不要把历史源码快照当作当前维护代码。

完整数据、原始图像、官方权重和 checkpoint 需本地准备，具体大小与哈希见 [上传清单](module3_upload_inventory.json)。实验 manifest 中引用这些未上传文件是预期的复现边界，不代表 GitHub 上存在全部产物。
