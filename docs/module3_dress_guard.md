# 模块三连衣裙九项保护

用户此前明确采用冻结的 `containment` 方案，在双核验后执行单向掩码包含去重。5000 张真实回归通过全部条件。1000 张独立确认守住九项指标，新增纠正精度 75% 低于 80% 升级线，原自动判定仍为 `confirmation_gate_failed`。本页记录该父版本的采用及评测，当前主线在它之上接入宽松条件裙摆 LoRA。[父版本配置](../configs/module3_selected_guard.json) · [封存自动判定](../artifacts/module3_dress_guard_v1/result.json) · [当前主线](module3_mainline.md)

基线沿用冻结的 v4 GroundingDINO、原生 HQ-only 和分类别评分。现有双核验在输出末尾追加带来源索引的连衣裙。单向掩码包含率达到 80% 时，拦截落在原连衣裙上的补报。实验另用原 512 张训练图拟合整件核验器，按新增候选能否补回唯一目标计算折外阈值。

```mermaid
flowchart LR
    A["原图"] --> B["GroundingDINO 和 HQ-SAM"]
    B --> C["v4 原结果"]
    C --> I["v4 原结果完整保留"]
    C --> D["双核验补报"]
    D --> E["单向掩码包含去重"]
    E --> G["保留通过的连衣裙补报"]
    I --> J["双核验版输出"]
    G --> J
```

## 原 500 张开发图对照

| 类别 | 双核验 AP／AP50／AP75 | 单向包含去重 AP／AP50／AP75 |
|---|---:|---:|
| 上装 | 47.07181%／69.20354%／51.29796% | 47.07181%／69.20354%／51.29796% |
| 下装 | 48.05893%／75.24495%／49.29545% | 48.05893%／75.24495%／49.29545% |
| 连衣裙 | 40.33400%／55.07179%／46.37161% | 40.33400%／55.07179%／46.37161% |

两种方案未四舍五入的九项指标、逐类 AP 曲线和增量候选明细均精确相同。该批图上的去重规则未触发，两种方案均新增 10 个候选，正确补回 9 件，纠正精度 90%。[开发集指标](../artifacts/module3_dress_guard_v1/evaluation/development/metrics.json) · [逐实例补报](../artifacts/module3_dress_guard_v1/evaluation/development/additions.json)

## 运行

从根目录运行，已有逐图收据会复核后复用。

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_guard_prompt.py run
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_guard.py local
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_guard.py run
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_guard.py status
```

独立提示和边缘试验各有自己的目录和运行收据。主入口先比较原 500 张图，再只对冻结胜出版本运行 5000 张真实回归。回归通过后的 1000 张独立确认使用同一候选。复现本页方案时显式指定双核验配置，需要 v4 对照时指定 v4 配置。

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_selected.py \
  --config configs/module3_selected_guard.json /path/to/image.jpg
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_selected.py \
  --config configs/module3_selected_v4.json /path/to/image.jpg
```

[实验报告](../artifacts/module3_dress_guard_v1/report.md) · [隔离提示目录](../artifacts/module3_dress_guard_prompts_v1/) · [小样本裙摆目录](../artifacts/module3_dress_guard_edges_v1/)
