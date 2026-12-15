# B1下装边界带修复：本地默认主线采用

按用户“并入开发主线”的明确指令，将原5,000／1,000图已评测的B1接入本地默认。采用依据是两批下装AP、AP50、AP75均提升，上装与连衣裙完整曲线精确一致；边界F1略降，原联合验收条件依然记为未通过。

本次不采用B2收益选择器，不重新训练、不更换数据，不放宽新增确认集隔离，不上传GitHub。

## 当前全部指标

单位为百分比；两批都是已知同图回归，不称独立未见确认。

| 数据集 | 类别 | AP | AP50 | AP75 |
|---|---|---:|---:|---:|
| 原5,000图 | 上装 | 59.7794% | 82.0232% | 66.3629% |
| 原5,000图 | 下装 | 52.1193% | 78.2103% | 55.4918% |
| 原5,000图 | 连衣裙 | 56.9837% | 80.1352% | 65.5150% |
| 原1,000图 | 上装 | 62.3693% | 82.4827% | 70.0446% |
| 原1,000图 | 下装 | 49.6128% | 76.7608% | 51.2822% |
| 原1,000图 | 连衣裙 | 56.2497% | 81.5387% | 61.3386% |

下装在原5,000图三项分别提高0.9420／0.1123／0.9655个百分点，在原1,000图提高0.9771／0.9449／0.9295个百分点。两批边界F1分别下降0.3785／0.4770个百分点；mask IoU与Dice提升，但不能据此宣称细边缘也改善。

## 当前逻辑架构

```mermaid
flowchart LR
    I[输入原图] --> C[完整C链路<br/>检测 HQ-SAM 连衣裙核验与修复]
    C --> U[U2上下装质量评分<br/>沿用固定权重和混合比例]
    U --> P[保护上装与连衣裙<br/>全部字段和排序不变]
    U --> L[下装原框与原掩码]
    L --> HQ[原生HQ-SAM<br/>原框 单次掩码提示修复]
    HQ --> BAND[B1边界带替换<br/>仅原轮廓附近短边0.5% 至少2像素]
    L --> BAND
    BAND --> O[三大类正式结果<br/>分数 框 类别 数量 顺序不变]
    P --> O
    C --> SIDE[补充候选与来源收据]
    O --> E[离线评测<br/>三类AP AP50 AP75 与边界F1]
    GT[GT仅评测侧读取] --> E
    classDef locked fill:#edf2fa,stroke:#607eab,color:#162f50;
    classDef active fill:#e4f3ed,stroke:#418c72,color:#173e30;
    class C,U,P locked;
    class HQ,BAND,O active;
```

## 当前工程结构

```mermaid
flowchart TB
    CLI[scripts/module3_infer.py<br/>当前默认入口] --> REL[module3_lower_release<br/>身份验证与采用收据]
    REL --> CONF[configs/module3_selected_lower_refinement.json<br/>B1默认标记]
    REL --> RUN[冻结 LowerSelectivePredictor]
    RUN --> U2[冻结 CurrentUpperLowerPredictor<br/>完整U2父链]
    RUN --> HQ[NativeUpperLowerRefiner<br/>原生HQ-SAM 无下装LoRA]
    HQ --> BAND[lower_selective_refinement<br/>下装窄带替换及空掩码回退]
    U2 --> BAND
    BAND --> SAVE[正式NPZ 补充NPZ JSON收据]
    CHECK[6000图回放 3张真实入口检查<br/>单元测试与证据哈希] --> REL
    FALLBACK[scripts/module3_main.py<br/>U2历史回退入口] --> U2
```

## 运行和回退

新的统一默认入口为 `scripts/module3_infer.py`，读取 `configs/module3_selected_lower_refinement.json`。已有U2入口与配置被历史证据哈希绑定，因此保留其原字节用于回退，而不重写旧实验。Python接口为 `CurrentLowerPredictor.predict(image_path)`，不接收GT。

```bash
PYTHONPATH=src:scripts PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-mac/bin/python scripts/module3_infer.py 图片路径 --output 输出目录
```

显式回退U2：

```bash
PYTHONPATH=src:scripts PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-mac/bin/python scripts/module3_main.py 图片路径 --output 独立输出目录
```

原C入口 `scripts/module3_current.py` 继续保留。输出拒绝覆盖历史预测；按图片处理，不保存大型图像编码缓存；存储保护至少25GB。

## 采用与验证记录

- [采用标记](../configs/module3_selected_lower_refinement.json)
- [用户采用决定](../artifacts/module3_lower_boundary_adoption_v1/user_decision.json)
- [6,000图接入回放](../artifacts/module3_lower_boundary_adoption_v1/replay.json)
- [真实默认入口检查](../artifacts/module3_lower_boundary_adoption_v1/smoke_checks.json)
- [原两批完整结果与边界取舍](../artifacts/module3_lower_selective_refinement_v1/required_confirmation/results.md)

新增1,000图在冻结商品组隔离条件下不足，未启动，采用B1不等于允许放宽数据隔离；官方test未使用。U2、C和原B1/B2实验记录保留。

## 接入验证完成

6,000张接入回放及预测缓存校验全部一致；3张真实默认CLI图片（2张有下装、1张无下装）通过，上装、连衣裙及全部非mask字段保持，真实下装mask与原开发缓存精确一致。48项相关测试通过，新增代码Black／flake8通过。默认标记与回放、真实检查的哈希相同；旧U2仍可独立加载回退。新增确认未运行，未上传GitHub。

[最终验证收据](../artifacts/module3_lower_boundary_adoption_v1/verification.json)
