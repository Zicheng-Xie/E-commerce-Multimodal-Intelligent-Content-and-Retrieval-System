# 模块三：服饰实例分割与细粒度理解

开发分支：`module3-dev` · 更新日期：**2026-11-24**

模块三已完成 v2 数据发布、13 类 Mask R-CNN 工程、冻结策略修正、开发子集训练和三组配置对照。**四图学习检查已通过；当前开发候选为第 9 轮 checkpoint，mask AP=9.05%、AP50=18.39%。** 种子 7 复验在预算到期时中断，尚不能宣称收益稳定或正式验收通过。

[当前完整进度](docs/module3_status.md) · [技术架构与恢复逻辑](docs/module3_architecture.md) · [阶段历史](docs/module3_segmentation.md) · [上传与复现边界](docs/module3_git_handoff.md)

## 进度导图

```mermaid
mindmap
  root((模块三))
    已完成
      官方划分与 v2 数据发布
      13 类实例分割工程
      冻结 backbone 与 BN 统计
      四图学习检查通过
      三组本机配置对照
      AP 评测与混淆诊断
    当前开发结果
      211 张训练图
      106 张验证图
      候选为延长训练第 9 轮
      AP50 为 18.39 percent
    待完成
      种子 7 第 8 轮起恢复
      弱类与错类改进
      完整验证与全量训练
      语言定位与属性问答
```

## 系统架构

实线为已实现的工程路径，虚线为后续能力。开发评测使用独立真值；模型推理只输入图像。

```mermaid
flowchart TB
    subgraph DATA["数据与身份层"]
        RAW["官方图片与标注"] --> AUDIT["配对、坐标、类别与质量检查"]
        AUDIT --> RELEASE["v2 JSONL、异常清单与 SHA-256 manifest"]
        RELEASE --> TRAIN["官方 train 中的有效图片"]
        RELEASE --> VAL["官方 validation"]
        TRAIN --> SUBTRAIN["固定开发清单：211 张"]
        VAL --> SUBVAL["固定开发清单：106 张"]
    end
    subgraph MODEL["训练与推理层"]
        WEIGHTS["官方 COCO 预训练初始化"] --> INIT["替换为 13 类服饰加背景预测头"]
        INIT --> MODELNET["Mask R-CNN ResNet50-FPN"]
        SUBTRAIN --> FIT["训练：图像和实例真值"]
        POLICY["冻结 backbone 梯度与 BN 运行统计"] --> FIT
        DEVICE["显式 CPU 或 MPS；本轮固定 CPU"] --> FIT
        FIT --> MODELNET
        CONFIG["统一实验配置与预算"] --> FIT
        MODELNET --> CKPT["模型、优化器、RNG、配置、身份与训练游标"]
        CKPT --> INFER["独立图像推理"]
        SUBVAL --> PIXELS["仅图像像素"] --> INFER
        INFER --> PRED["mask、xyxy 框、类别与置信度"]
    end
    subgraph EVAL["评测与诊断层"]
        SUBVAL --> GT["评测侧独立读取真值"]
        GT --> OVERLAP["逐图计算重叠并释放 mask"]
        PRED --> OVERLAP
        OVERLAP --> AP["类别相关匹配与项目内 AP"]
        OVERLAP --> CONF["类别无关匹配与混淆矩阵"]
        AP --> SELECT["AP、AP50、较早轮次选择 checkpoint"]
        CONF --> EVIDENCE["逐类 P/R、错类与漏检、固定弱类可视化"]
        SELECT --> REPORT["实验对照与候选报告"]
        EVIDENCE --> REPORT
    end
    PRED -. "后续" .-> LOCAL["语言引导局部定位"]
    LOCAL -.-> ATTR["属性识别与区域证据"]
    ATTR -.-> QA["结构化事实与证据约束问答"]
```

工程要点：

- 数据 bbox 使用 **xywh**，模型边界转换为 **xyxy**；评测 mask 对齐原图尺寸。
- 仅设置 `requires_grad=False` 不会冻结 BatchNorm 运行统计。新 `eval` 策略在训练时保持 backbone 为评估模式，RPN / ROI / 预测头继续训练；`legacy` 保留用于历史对照。
- AP 按类别匹配；混淆矩阵按置信度排序、类别无关的一对一 mask IoU≥0.5 匹配。两种结果不能互相替代。
- 项目内 AP 使用 101 点插值与 IoU 0.50～0.95，未实现 COCO crowd / 面积区间规则，**不是官方 COCO AP**。

## 推进与预算逻辑

```mermaid
flowchart TD
    A["冻结官方划分、数据清单与配置"] --> B["GT 回放、坐标和恢复检查"]
    B --> C["四图冻结策略对照"]
    C --> G{"四图 AP50 达到 0.8？"}
    G -- "否" --> DEBUG["保持四图，诊断实现与训练配置"] --> C
    G -- "是：已通过" --> DEV["211 / 106 开发子集五轮训练：已完成"]
    DEV --> COMPARE["轮数、学习率、分辨率对照：已完成"]
    COMPARE --> CHOOSE["AP 至少增 1 个百分点且 AP50 不下降"]
    CHOOSE --> BEST["种子 42 候选：延长训练第 9 轮"]
    BEST --> SEED["种子 7 从官方权重重新初始化复验"]
    SEED --> BUDGET{"30 分钟预算内完成？"}
    BUDGET -- "否：当前状态" --> SAVE["保存状态与游标，标记复验未完成"]
    SAVE --> RESUME["下一轮预算内校验配置与身份后恢复"]
    RESUME --> SEED
    BUDGET -- "是" --> REVIEW["比较同训练轮次与弱类变化"]
    REVIEW --> SCALE["再决定扩充样本、正式训练和完整验证"]
    SCALE -. "模型冻结后" .-> TEST["官方 test 无标注推理：尚未开展"]
```

四图 80% 只检查模型能否学会四张训练图，不是业务指标。106 张 validation 子集已用于调参，所有成绩持续标记为开发结果。

## 最新实测

### 冻结策略修正

同四图、种子 42、CPU、256/384 输入、100 步；只改变 backbone 的运行模式。

| 策略 | 四图 mask AP | 四图 AP50 | RPN Recall@0.5 |
| :--- | ---: | ---: | ---: |
| 只冻结参数梯度，BN 仍更新 | 19.02% | 62.62% | 66.67% |
| 冻结梯度并保持 backbone 为 eval | **73.76%** | **100%** | **100%** |

修正组 BN 缓冲区不变、预测头梯度正常，恢复训练一致性检查通过。[查看冻结对照报告](artifacts/module3_freeze_policy_v1/progress.md)

### 固定开发子集配置对照

| 实验 | 完成状态 | 最佳轮次 | mask AP | AP50 |
| :--- | :--- | ---: | ---: | ---: |
| 原基线：256/384、lr=0.001、5 轮 | 完成 | 5 | 6.57% | 14.58% |
| 同配置延长至 10 轮 | 完成 | **9** | **9.05%** | **18.39%** |
| 仅将学习率改为 0.003，5 轮 | 完成 | 4 | 5.88% | 11.95% |
| 仅将分辨率改为 384/576，5 轮 | 完成 | 3 | 7.22% | 16.79% |
| 种子 7 复验，计划 9 轮 | **预算中断** | — | 未完成 | 未完成 |

候选 AP / AP50 比基线分别提高 **2.49 / 3.80 个百分点**。延长训练消耗更多更新步骤，不能解释为等算力优势。种子 7 完整评测至第 7 轮（AP=6.45%、AP50=16.09%），第 8 轮下一条训练索引 **59** 处保存恢复点；没有用部分结果宣称复验通过。

总实验预算约 30 分钟，实测约 1800.7 秒含最后保存。候选仍有错类和多余预测，背心类 AP50 为 0，尚未达到正式验收。[查看完整配置对照](artifacts/module3_config_comparison_v2/progress.md)

## 数据与测试

| 官方划分 | 图片数 | 状态 |
| :--- | ---: | :--- |
| train | 191,961 | v2 中 189,381 张有效图片可训练 |
| validation | 32,153 | 完整验收尚未进行；106 张固定子集用于开发 |
| test | 62,629 | 无本地真值；未开展正式推理 |

不重新切分。2,580 张训练图含异常对象，保留原始标注和官方归属，默认整图排除训练。固定 train / validation 清单中无字节完全相同图片，尚未核验全部近重复或商品家族重叠。[数据扫描报告](data/module3_segmentation_official_v2/scan_report.json)

分支内 **26 项模块三核心测试**通过；本地完整工作区另含数据审计回归，共 **30 项**通过。覆盖 BN 冻结、头部反向传播、AP、混淆匹配、坐标、设备、预算中断与恢复身份检查。

## 工程入口

| 入口 | 功能 |
| :--- | :--- |
| `scripts/publish_module3_official.py` | v2 数据发布与质量审计 |
| `scripts/module3_instances.py` | 实例训练、恢复、预测、CPU/MPS 和冻结策略 |
| `scripts/module3_freeze_experiment.py` | 冻结 A/B、四图门槛与五轮开发训练 |
| `scripts/module3_config_comparison.py` | 统一配置、30 分钟预算、三组对照与复验恢复 |
| `scripts/module3_comparison_report.py` | 对照表、逐类结果与候选摘要 |
| `scripts/module3_freeze_report.py` | 保存预测的失败诊断 |
| `scripts/module3_diagnose.py` / `module3_device_check.py` | 历史候选框诊断与 CPU/MPS 对照 |
| `src/multimodal_ecommerce/backbone_freezing.py` | 统一冻结模式 |
| `src/multimodal_ecommerce/instance_accumulator.py` | 内存受控的项目内 AP |
| `src/multimodal_ecommerce/instance_confusion.py` | 一对一诊断匹配与混淆统计 |

Python 3.12 环境：

```bash
python -m pip install -r requirements-module3.txt
python -m pytest -c pytest-module3.ini
export PYTHONPATH="$PWD/src:$PWD/scripts"
python scripts/module3_instances.py --help
python scripts/module3_config_comparison.py --help
```

训练与恢复还需要本地原始数据、完整 v2 JSONL 和官方权重。[运行与恢复说明](docs/module3_architecture.md#运行与恢复)

## 复现边界与下一步

本分支同步工程代码、配置、测试、manifest / 审计、实验指标、混淆矩阵、预测 NPZ 和可视化。原始图片、完整 split JSONL、大型权重和 checkpoint 保留本地；**clone 仓库不等于取得全部训练大文件**。精确清单见 [上传清单](docs/module3_upload_inventory.json)。

实验 `source/` 与 `final_source/` 是不可变历史快照；其中旧 Markdown 的“未同步 GitHub”描述的是当时状态，不代表本次同步失败。当前状态以本 README 和[当前进度](docs/module3_status.md)为准。

下一步先补完种子 7 复验，比较同训练轮次和弱类结果，再决定扩大数据量。当前没有开展全量训练、完整官方验证或 test 正式推理；语言定位、属性和证据问答仍为后续能力。
