# 分级 V2 条件复核实验

2026 年 12 月 3 日完成原 1,024 张自然校准图、3,072 张定向难例图和 500 张开发图的完整对照。四组规则没有同时通过自然校准、难例正确补报保留及开发集条件，当前采用方案继续由 0.50 难例核验主线提供。

## 本轮实现

当前主链已选中的新增难例补报，是唯一进入实验的候选。难例分数达到 0.90 且至少一路原视觉核验支持时直接保留，其余执行条件复核。原生结果、原双核验补报、掩码、框与排序分继续沿用现有预测。补报名额确定后执行分流，移出结果保存在补充列表。

```mermaid
flowchart TB
    A[当前 0.50 主链的图像预测] --> B[原生与原双核验结果]
    A --> C[已选中的新增难例补报]
    C --> D{分数达到 0.90 且至少一路核验支持}
    D -->|满足| E[正式保留]
    D -->|其余| F[复用原 V0 证据]
    F --> G[两路冻结视觉模型]
    G --> H[水平翻转 V1 与 30% 上下文 V2]
    H --> I[冻结核验头计算三视图分数]
    I --> J[中位数与固定分歧惩罚]
    J --> K{达到固定复核门槛}
    K -->|通过| E
    K -->|较低| L[补充候选与原因]
    B --> M[正式三类输出]
    E --> M
    M --> N[独立评测]
    GT[标注仅供评测] --> N
```

V0 为已有完整掩码前景与 15% 上下文。V1 对这两张裁图水平翻转。V2 保留完整前景，将上下文比例改为 30%。输出掩码和原始坐标沿用当前预测。新视图使用冻结的 OpenCLIP、FG-CLIP2 与原有核验头计算，不进行权重训练。

复核分为三视图分数中位数，减去分歧范围的 0 或 0.25 倍后裁到 0—1。正式准入线为 0.35 或 0.50，构成四组固定对照。自然校准图与定向难例图分别报告精度。

## 工程与复现

```mermaid
flowchart LR
    CLI[独立 V2 实验入口] --> CAP[缓存核对与可恢复视图采集]
    CAP --> VIEW[多视图编码器]
    VIEW --> SCORE[冻结评分器]
    SCORE --> RULE[纯分流函数]
    RULE --> EVAL[当前主线、V1、四组 V2 同图评测]
    EVAL --> DECISION[校准与开发冻结决定]
    DECISION --> REPORT[指标 CSV、报告、案例与收据]
    PRED[显式图像推理入口] --> SCORE
    SCORE --> FORMAL[正式输出与补充输出]
```

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_supplement_tiers_v2.py run
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_supplement_tiers_v2.py report
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_supplement_tiers_v2_predict.py \
  --config configs/module3_supplement_tiers_v2_diagnostic.json /path/to/image.jpg
```

`prepare` 固定配置、数据、源码与权重身份，`pilot` 核对前 20 个复核目标的 V0，`collect` 可恢复采集指定批次，`calibrate` 与 `development` 生成筛选结果。`regression` 要求开发候选达标，`confirmation` 要求两批历史回归达标。复核失败保留当前决定并记录异常，正式验收要求补齐失败项。

本轮无开发优胜方案，流程止于开发集。原 5,000／1,000 张回归和新 2,000／341 张确认数据保持本轮未运行状态。完整结果见[实验报告](../artifacts/module3_supplement_tiers_v2/report.md)及[结论与指标取舍](../artifacts/module3_supplement_tiers_v2/conclusions.md)。

显式图像入口的展示诊断配置使用中位数、0.35 门槛，保留实验标记。3 张真实图片经默认父链及新视图复核后，正式和补充输出与缓存实验逐数组一致。385 项相关测试和恢复检查通过，真实入口样例单独记入运行收据。中文案例覆盖正确补报救回、误报降级、误降正确补报和残余误报。[案例页](../artifacts/module3_supplement_tiers_v2/cases/index.html)

## 参考依据

多视图对照借鉴 MTA 的观察方式，在项目中使用固定裁图与冻结核验头。[CVPR 2024 论文](https://arxiv.org/abs/2405.02266) · [官方仓库](https://github.com/MaxZanella/MTA)

评测同时检查正式补报精度、正确目标保留与多个 IoU 阈值的 AP，采用校准后冻结验证的流程。[ECCV 2024 检测校准](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03148.pdf) · [Learn then Test](https://doi.org/10.1214/24-AOAS1998) · [NeurIPS 2024 选择性分类评测](https://proceedings.neurips.cc/paper_files/paper/2024/file/047c84ec50bd8ea29349b996fc64af4b-Paper-Conference.pdf)
