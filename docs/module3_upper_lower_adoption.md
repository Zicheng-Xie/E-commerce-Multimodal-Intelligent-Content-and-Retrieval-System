# 模块三 U2 接入本地主线

2026-12-15，根据用户对“两批六项均提高、连衣裙不变”的采用意向，将冻结的U2接入本地默认主线。直接沿用种子42的两个已评测评分头，上装混合比例0.75、下装0.50；没有重新训练、调整阈值或追加分割分支。

## 当前入口与回退

```bash
# 当前默认：完整C链路之后，使用U2更新上下装分数
PYTHONPATH=src:scripts PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-mac/bin/python scripts/module3_main.py /path/to/image.jpg

# 显式回退C：原入口、源码、模型和采用标记保持原样
PYTHONPATH=src:scripts PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-mac/bin/python scripts/module3_main.py /path/to/image.jpg --config configs/module3_selected_joint_quality.json
```

当前默认标记为`configs/module3_selected_mainline.json`，API为`CurrentUpperLowerPredictor.predict(image_path)`。原`scripts/module3_current.py`仍固定复现C版；它处于旧版本哈希链中，不通过重写历史文件来切换默认行为。新入口的显式历史配置继续转交旧入口。

输出包括正式预测、补充候选及JSON收据，mask采用无损位压缩。已有输出拒绝覆盖；所有新写入继续检查25GB可用空间下限。

## 当前实测指标

| 数据集 | 类别 | AP | AP50 | AP75 |
|---|---|---:|---:|---:|
| 原5,000图 | 上装 | 59.7794% | 82.0232% | 66.3629% |
| 原5,000图 | 下装 | 51.1773% | 78.0980% | 54.5263% |
| 原5,000图 | 连衣裙 | 56.9837% | 80.1352% | 65.5150% |
| 原1,000图 | 上装 | 62.3693% | 82.4827% | 70.0446% |
| 原1,000图 | 下装 | 48.6357% | 75.8159% | 50.3527% |
| 原1,000图 | 连衣裙 | 56.2497% | 81.5387% | 61.3386% |

总体AP分别为55.9801%和55.7516%。与同图C版相比，上下装六项均提高；连衣裙三项及完整指标曲线精确一致。原生与补报的类别、框、mask、实例数和顺序保持，只有上装、下装的分数更新。数据集没有参与预测分支选择。

## 中文逻辑结构

```mermaid
flowchart LR
    I[输入原图] --> V[校验U2与父版本C的配置和权重]
    V --> C[运行完整C链路]
    C --> D[冻结全部连衣裙结果及补报]
    C --> F[读取上装和下装的原区域特征]
    F --> U[两类独立MLP32质量评分头]
    U --> S[上装混合0.75 下装混合0.50]
    S --> P[仅替换上下装分数]
    D --> O[三大类正式结果]
    P --> O
    C --> X[原补充候选及完整决策收据]
```

## 工程结构

```mermaid
flowchart TB
    MAIN[scripts/module3_main.py] --> RELEASE[module3_upper_lower_release.py]
    RELEASE --> MARKER[configs/module3_selected_mainline.json]
    RELEASE --> WRAP[冻结的 UpperLowerPredictor]
    WRAP --> PARENT[CurrentJointPredictor 完整C链路]
    WRAP --> FEATURE[观察真实C的G0区域特征]
    FEATURE --> HEAD[两个U2质量头与固定混合参数]
    PARENT --> PROTECT[保护连衣裙及所有非分数字段]
    HEAD --> OUT[正式与补充NPZ JSON收据]
    PROTECT --> OUT
    CCONFIG[原C标记及历史入口] --> PARENT
    REPLAY[两批6000图精确回放] --> CHECK[版本接入检查]
    REAL[真实默认入口检查] --> CHECK
    GT[官方标注 仅训练与离线评测] --> METRIC[完整曲线与保护审计]
    OUT --> METRIC
```

## 验证与结果边界

原实验已经完成20图真实入口检查、种子7复验及153项相关测试。本次接入另外核对6,000图完整回归曲线与冻结U2实验精确一致，三张图片使用不传`--config`的新默认入口真实执行，正式与补充输出和实验版精确一致；160项相关测试通过，Black与flake8检查通过。本次接入的最终结果见[接入检查收据](../artifacts/module3_upper_lower_adoption_v1/verification.json)。

6,000图是已核验真实模型预测与特征的缓存回放，本次接入没有将回放写成6,000次新大模型推理。真实默认入口单列模型调用。两批均为已曝光回归集，不作为新的独立未见验证；官方test保持隔离。U2改善的是排序，没有新增检测覆盖或改善掩码轮廓。

本次只接入本地主线，未上传GitHub。A/B/C历史产物、原实验报告和原验收收据保留，实验阶段的“尚未采用”字段反映当时状态，本次采用另立记录。

交付：[采用决定](../artifacts/module3_upper_lower_adoption_v1/user_decision.json) · [当前默认配置](../configs/module3_selected_mainline.json) · [6,000图回放](../artifacts/module3_upper_lower_adoption_v1/replay.json) · [真实默认入口](../artifacts/module3_upper_lower_adoption_v1/smoke.json) · [原U2完整报告](../artifacts/module3_upper_lower_v1/report.md)
