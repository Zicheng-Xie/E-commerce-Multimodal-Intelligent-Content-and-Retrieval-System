# 模块三：免训练同框轮廓对照

本轮接续5000图退步归因，固定检测框、类别、检测分数和实例顺序，只比较当前SAM+HQ融合（B0）与HQ-only（H1）。使用现有GroundingDINO Tiny和官方原生HQ-SAM ViT-B权重，CPU两线程；不训练、不租GPU、不运行SAM 3、不使用保留1000图或test、不上传GitHub。

## 执行顺序和判定

1. 原106图清单前5张重跑B0，核对类别、顺序、二值mask完全相同，框和分数误差不超过1e-6；不一致则停止。
2. 在固定106图运行H1。九项主指标中至少一项提高才进入新增500图，否则交付负结果。
3. 500图对照要求三大类各自mask AP/AP50/AP75九项未四舍五入值全部严格提高，且总体AP增加至少1个百分点，才登记待确认候选。相等不算提高；默认B0仍保持，1000图留待后续确认。

新增500图按`SHA-256("module3-mask-mode-v1:"+image_id)`、再按ID排序，排除106图、历史5000图、保留1000图的ID及图像SHA-256，并按像素哈希去重。保留整图全部原始标注；覆盖为上装363、下装335、连衣裙140个GT，共838个。两组500图推理及200次配对区间已完成：8项提高、连衣裙AP75下降0.4403个百分点，未达到九项共同提高条件，默认B0保持。[实测结论](../artifacts/module3_mask_mode_v1/conclusions.md)。

## 入口和恢复

从项目根目录运行：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_mask_mode.py prepare
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_mask_mode.py run
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_mask_mode.py report
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_mask_mode.py verify
```

独立配置为`configs/module3_mask_mode_v1.json`，输出为`artifacts/module3_mask_mode_v1/`，支持`--config`、`--output`。原实现、权重及历史配置不改写；新适配器显式传入`hq_token_only`，避免被旧入口硬编码为False。预测函数只接收图像，GT由评测侧独立读取。

每组预测绑定实验协议和有效mask模式，模式或源码、配置、权重变化时拒绝缓存。每图先保存NPZ，再原子提交收据。500图共享一次检测和图像编码；一对预测只完成一边时，重算核对已提交结果，仅保存缺少的一边。完整缓存恢复不构造模型。

106图复用历史检测，候选耗时不含冷启动DINO前向；500图的共享检测、编码和各解码分开记录，不能把两组共享成本相加当作独立模型耗时。内存为进程历史峰值。

## 评测与交付

原项目评测器和独立曲线计算核对AP一致，分别输出三大类AP/AP50/AP75、IoU/Dice、box AP与bbox IoU、分组及阶段错误。两组检测数组和框指标必须一致。

新增500图完成后执行200次、种子42的按图配对bootstrap，报告九项差值95%区间及有效重复次数；区间不用于选参数，跨零不宣称收益稳定。案例按各类匹配GT的平均mask IoU改善或退步，分别取ID最小3张。每项冠军档案记录方案、原始数值、清单哈希和实验身份，不拼成完整模型成绩。

83项相关测试已通过，包括模式开关实际传入、空预测、坐标保持、严格九项门槛、test拒绝、像素隔离、完整缓存恢复与部分预测保护。真实全流水线恢复检查也通过：禁止构造模型仍成功，1111份预测文件哈希不变。两个阶段的6张曲线与4张代表案例均已实际查看。

[当前指标与图表](../artifacts/module3_mask_mode_v1/report.md) · [执行状态](../artifacts/module3_mask_mode_v1/state.json) · [冻结清单收据](../artifacts/module3_mask_mode_v1/subset_receipt.json) · [统一进度](module3_status.md)

## 当前采用HQ-only

用户已接受“500图8项提高、总体AP增加1.13个百分点，同时连衣裙AP75下降0.44个百分点”的取舍，当前采用H1。原实验仍记为未通过九项共同提高，B0配置和预测保留，不把采用决定写成原门槛已经通过。

当前配置为`configs/module3_selected_v1.json`，显式指定`effective_mask_mode=hq_only`。单图或多图入口：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_selected.py /path/to/image.jpg --output artifacts/module3_selected_v1/predictions
```

多个图像路径可以依次传入。该入口仅计算被采用的HQ-only输出，保留图像、配置、预测哈希和实际运行收据；不覆盖同名已有预测，不读取GT。历史`module3_grounded.py`仍是B0复现实验入口，不代表当前采用模式已由其默认参数切换。保留1000图不因本次采用而自动启用。

[采用记录](../artifacts/module3_mask_mode_v1/adoption.json) · [当前选择配置](../configs/module3_selected_v1.json)。
