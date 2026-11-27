# 模块三 Git 同步与复现交接

当前本地5000图及106图诊断均已完成，新链路AP/AP50=38.04%/59.89%，旧方案为36.73%/61.99%，结果混合；最新交付与Word状态见[统一进度](module3_status.md)。本轮没有GitHub上传，以下提交号仍为历史快照。

更新：2026-11-25，目标分支 `module3-dev`。

## 当前预训练基线交接

本地已切换GroundingDINO＋HQ-SAM官方原生ViT-B，先做三大类；5000图清单、独立推理/评测、逐图恢复和运行报告已接入。本轮未执行GitHub上传，原来的提交号和下方同步说明都是历史快照。当前运行与结果见[统一进度](module3_status.md)，不可把正在运行说成已同步或已验收。

新增需交接的代码位于`src/multimodal_ecommerce/grounded_segmentation.py`、`scripts/module3_grounded*.py`、`configs/module3_grounded_v1.json`及`tests/test_module3_grounded.py`。官方原生HQ-SAM最小源码与许可证位于`vendor/hq_sam`，逐文件Git blob校验记录见`upstream.json`。使用公开模型固定revision；权重留在本地cache，由下载脚本获取并核对发布SHA256。

`data/module3_grounded_official_v1`为固定验证抽样，引用原图且不复制图片。`artifacts/module3_grounded_v1`包含新旧同图推理、指标、图例与收据；每个模型预测NPZ必须与自己的协议配套。转换适配失败的早期结果单独归档，不能合并进正式成绩。复现入口见[运行说明](module3_grounded_baseline.md)。

## 历史同步记录

> 本页描述上次已同步的提交 `1312071`。随后本地已完成1000张双种子九轮、类别3分阶段诊断，以及种子42逐轮顺序单因素九轮对照：AP/AP50=18.74%/32.31%，类别3 AP50=9.05%，60项核心测试通过；多余预测增加，下一步为种子7顺序复验。新增代码、完整实验与本页最新索引尚未上传，见[当前进度](module3_status.md)。下文“复验未完成”属于该提交时的快照。

## 本次同步内容

- 模块三当前工程代码、配置、测试和运行入口。
- 冻结策略修正、内存受控AP、类别无关混淆诊断与预算恢复。
- 数据发布manifest、类别映射、质量审计与异常记录。
- 历次小型实验的协议、指标、逐图预测NPZ、混淆JSON/CSV/HTML、可视化和代码快照。
- README及当前进度、技术架构、逻辑图和导图。与模块三无关的分支文件保持原状。

该提交时四图检查已通过，三个配置对照已完成；候选为延长训练第九轮，开发AP=9.05%、AP50=18.39%；当时种子7复验预算中断。正式结果与待办以 [当前进度](module3_status.md) 为准。

## 留在本地的大文件

原始图片、完整train/validation/test JSONL、官方权重与模型checkpoint没有加入普通Git提交。精确路径、大小、SHA-256及排除原因见 [上传清单](module3_upload_inventory.json)。

实验manifest和候选checkpoint清单会引用这些本地文件。它们是完整实验的身份记录，**不表示对应大文件已上传**。因此只clone分支可以阅读代码、测试、指标和图，但不能直接恢复所有训练。

数据官方归属不变，原始图像目录为 `Alibaba阿里算法实习/服饰分割`，正式统一发布为 `data/module3_segmentation_official_v2`。迁移到新机器时必须准备正确来源的数据、核对哈希，并处理本地路径；不能用空文件、随机权重或伪标签代替。

## 复现与历史快照

1. 使用Python3.12，安装 `requirements-module3.txt`。
2. 运行 `python -m pytest -c pytest-module3.ini` 验证核心工程。
3. 按原实验清单准备数据与官方权重，核对manifest和子集身份。
4. 需要续训时准备对应本地checkpoint，按 [恢复说明](module3_architecture.md#运行与恢复) 使用新输出目录。

工程入口以 `scripts/` 和 `src/` 为准。实验目录中的 `source/` 是执行时快照；`final_source/` 是随后补齐恢复边界的版本。旧快照和实验Markdown不随新进度改写，避免破坏历史哈希。

旧文档中的“未同步GitHub”“四图未通过”等语句描述对应日期的状态，本次同步后不应把它们当作最新结论。最初失败启动也保留 `run_status.json`，不混入完整实验对照。

本次只同步已有进度，没有额外启动训练、扩大数据或改变预算，也没有发布模型或完成正式验收。


## 最新本地交付边界

新增 `segmentation_order.py`、顺序配置、checkpoint排列身份、逐步来源索引，以及order_diagnosis/order_receipt入口。实验目录为 `artifacts/module3_order_shuffle_v1`，含完整九轮checkpoint、排列和损失日志、逐类指标、分阶段追踪、固定区域分数、失败图及环境收据。原始数据与官方权重仍通过原manifest引用，不复制或变更split。

本轮未执行GitHub同步；大文件能否上传、LFS或外部模型存储需在实际同步任务中单独处理，不能把本地checkpoint清单当成已上传文件。
