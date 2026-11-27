# 模块三预训练分割基线运行说明

当前主线严格采用 GroundingDINO → HQ-SAM，先交付上装、下装、连衣裙三大类。原始13类作为二级标签保留，尚未实现二级预测。不再追加旧模型训练；保留全部数据契约和历史证据。实际结果见[当前进度](module3_status.md)和[实验报告](../artifacts/module3_grounded_v1/progress.md)。

## 数据和模型

正式数据是官方validation中冻结的5000图，8192实例；上装3637、下装3157、连衣裙1398，3065张多目标图。按`sha256(module3-grounded-v1:+image_id)`排序，排除原106图开发集；不根据效果增删。30图检查来自旧开发集，与5000图不重叠。官方train、validation、test归属不变，本轮不训练、不使用test。

GroundingDINO Tiny使用公开预训练模型`IDEA-Research/grounding-dino-tiny`，revision固定为`a2bb814dd30d776dcf7e30523b00659f4f141c71`。HQ-SAM使用官方原生ViT-B，源码revision为`e696978d60352dc9a26b12631cd91781502c6546`，原始权重镜像`lkeab/hq-sam` revision为`09b02a333b37772133eff3997bdba997867374b7`。下载脚本校验发布权重SHA256，原生源码保留许可证并逐项校验Git blob。迁移后须重新核对数据、权重及绝对路径。

固定提示为：`shirt. jacket. coat. sweater. vest. camisole. pants. shorts. skirt. dress.`；按词跨度聚合分类分数，映射到三大类，不把自然语言解码结果随意映射为细分类。检测阈值与文本阈值均0.25，同类NMS为0.5，最多20实例，跨类冲突保留。预测框裁到原图边界后使用官方SAM坐标变换，单图特征计算一次，最多4框一批解码，输出单mask。`hq_token_only=False`；不把质量分数乘入检测分数。

环境为本机Apple Silicon、Python3.12、PyTorch2.8.0、torchvision0.23.0、Transformers4.57.1、timm1.0.22；固定CPU两线程、FP32，未切换MPS或租机。原生最小代码通过独立命名空间导入，不运行未使用的自动mask生成器，不为它添加OpenCV。依赖见[增量锁文件](../requirements-module3-grounded.lock)；精确运行环境保存于实验environment.json。

## 从现有环境运行

所有命令在项目根目录执行，使用`.venv-mac/bin/python`。已有环境仅新增`timm==1.0.22`，没有升级原有PyTorch或Transformers。新环境可使用项目`grounded`可选依赖；现有完整Mac环境见增量锁文件。

下载公开权重与最小原生源码，不替换为随机权重：

```bash
.venv-mac/bin/python scripts/module3_grounded_download.py
```

若需要重新生成冻结清单，应指定一个新的空输出目录；本轮已发布目录不得覆盖：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_grounded.py prepare --output data/module3_grounded_official_v1
```

单图检查与30图检查使用同一命令；删除`--limit 1`后会核对收据并补齐30图：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_grounded.py predict --backend grounded --manifest data/module3_grounded_official_v1/pilot.jsonl --output artifacts/module3_grounded_v1/grounded_pilot --limit 1
```

运行正式控制器；已有控制器运行时请先读取pipeline.json，不要再开重复任务。遇到锁冲突会直接拒绝第二个控制器：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_grounded_pipeline.py artifacts/module3_grounded_v1
```

控制器依次完成历史模型同5000图对照、新链路5000图预测、独立评测和报告更新；已完成预测不重复计算。若历史模型原进程中断且协议来自旧源码，控制器会明确失败，不在新身份下复用旧结果。`source_legacy`和`source_native`分别保留当时源码。

也可单独运行新链路预测与评测：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_grounded.py predict --backend grounded --manifest data/module3_grounded_official_v1/formal.jsonl --output artifacts/module3_grounded_v1/grounded_formal
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_grounded.py evaluate --manifest data/module3_grounded_official_v1/formal.jsonl --predictions artifacts/module3_grounded_v1/grounded_formal --output artifacts/module3_grounded_v1/grounded_evaluation
```

评测输出必须是新目录，不覆盖既有实验。模型只读图像像素和固定提示；GT由评测器单独读取。每图NPZ按位无损保存原图尺寸mask，JSON收据保存实例类别、框、分数、质量分数、来源哈希与耗时。恢复前核对模型、核心预测代码、配置、清单及逐图输入和预测哈希；身份变化或损坏直接失败。

旧模型对照保留其历史配置：256/384输入尺寸、检测分数阈值0.05、每图最多20实例、mask阈值0.5；原13类预测后映射为三大类。新链路使用DINO官方处理器默认缩放和HQ-SAM的1024边长处理，因此本次是两条实际方案在同图同指标上的比较，不是同输入分辨率、同分数阈值或同计算量的消融。

## 实际检查和边界

74项核心回归通过，覆盖顶层映射、同类多个实例不合并、固定清单、坐标范围、无损mask、空预测、候选清理、提示词类别、GT回放、错类/漏检、恢复与文件损坏。实际原生权重检查确认两个框的单框与批量输出mask完全一致，所有参数冻结且两模型均为eval模式，图像缓存正常释放。

30图原生小批结果AP为41.10%、AP50为55.52%；这是52个实例的接线检查，不是正式结果。GT框辅助诊断mean IoU为0.8162、Dice为0.8887；因输入真值框和类别，不能当成端到端指标。小批平均8.32秒/图、P95为9.90秒，进程峰值RSS约4.24GiB；含首次编码和检测，且与历史模型对照运行有部分重叠，仅作本机预算估计。5000图按此估计约11.6小时，实际耗时以正式收据为准。

最初HF转换HQ-SAM适配产生碎片化mask。单图/批量、缓存/非缓存对照均复现异常；改为官方原生源码和原始权重后恢复连贯轮廓。因此该转换适配已拒绝，结果归档在`converted_adapter_initial`中，不混入当前pilot或正式比较。原生源码未被修改，框坐标处理采用上游接口。

正式采用项目内AP，非完整COCO协议。IoU/Dice同类一对一匹配、IoU≥0.5，未匹配GT记0；框召回仅为GT同类覆盖。遮挡/视角/scale/zoom_in按图像含属性分组，各组可重叠。框召回、mask质量和分类混淆联合解释结果，不根据小批效果调整本轮阈值。

[总体架构与逻辑图](module3_architecture.md) · [实时实验报告](../artifacts/module3_grounded_v1/progress.md) · [30图案例](../artifacts/module3_grounded_v1/pilot_evaluation/cases.html)。test和训练均未使用，GitHub未上传；三大类业务验收线尚未指定。先汇报5000图正式比较，再制定二级分类或垂类适配实验。

正式5000图与106图诊断已完成，结果见[当前进度](module3_status.md)。Word由独立收尾入口生成、逐页检查后发布；是否已发布以phase2/publication.json为准，不能把候选生成当成交付完成。

[第二阶段诊断与恢复](module3_top3_diagnostics.md)：第一阶段结束后自动接续，先生成同口径比较，再完成分阶段分析和106图分离检查。
