# 连衣裙补报分级与主线收尾

2026 年 12 月 2 日已完成开发与完整同图评测。开发选中的 0.55 分级配置在原 5,000／1,000 张图上，分别移出 5／1 条误报，同时移出 5／1 件正确补报。连衣裙 AP 分别下降 0.0875／0.2585 个百分点，因此本阶段定稿沿用当前 0.50 难例核验主线。分级配置作为可运行诊断版本归档。[最终结论与九项指标](../artifacts/module3_supplement_tiers_v1/conclusions.md)

本轮承接已采用的难例加权核验器。原生检测、服饰评分、双核验、单向去重、条件 LoRA 与轻量核验头共同生成候选，新增后处理决定每条难例补报的去向。

## 输出与运行逻辑

```mermaid
flowchart TB
    A[输入图像] --> B[GroundingDINO 与原生 HQ-SAM]
    B --> C[分类别评分、双视觉核验与掩码去重]
    C --> D[原生连衣裙按条件执行 LoRA]
    D --> E[冻结的难例核验头与每图补报名额]
    E --> F[原生结果和原双核验结果]
    E --> G[已选中的难例补报]
    G --> H{面积与独立区域重叠检查}
    H -->|命中无效规则| I[过滤记录与原因]
    H -->|通过| J{核验置信分达到正式门槛}
    J -->|达到| K[正式连衣裙补报]
    J -->|较低| L[补充候选及来源记录]
    F --> M[正式三类预测]
    K --> M
    M --> N[既有独立评测器]
    GT[标注仅用于评测] --> N
```

分级只处理 `source=hard_verifier` 的新增结果。后处理发生在现有名额和去重决策之后，候选的框、掩码与排序分取自已有输出。过滤和分流后保留空余名额，正式预测及补充候选分别保存。

核验置信分用于决定去向，原有排序分用于计算 AP。每条记录关联原区域编号、来源实例、面积比例、独立区域重叠、置信分与去向。补充候选保存在独立子目录，正式评测读取正式预测。

## 两条规则

面积规则使用掩码像素数除以原图像素数。实验对比关闭规则与最低面积占比 0.001，并检查远景小连衣裙的去向。

重叠规则对比关闭规则与独立上装、下装掩码 IoU 达到 0.90。难例补报复用了来源上下装的掩码，检查时排除 `linked_baseline_indices` 指向的来源和相同 `region_indices` 的区域。只有其他原生上下装参与重叠筛查。

## 实验与冻结

使用原 1,024 张官方 train 校准图、原 500 张开发图。正式置信门槛比较 0.55 与 0.60，结合两条规则的开关构成八组有限对照。当前 0.50 门槛、关闭新规则的输出作为基线。

在校准与开发阶段冻结唯一候选，再分别回放历史 5,000 张与已使用的 1,000 张图。两批完整预测缓存保留了无损掩码、视觉特征和模型调用收据，本轮后处理实验复用经过哈希检查的缓存。小批量真实图像入口用于验证工程输出一致性。两批历史数据均作为已知回归记录。

升级依据为上下装预测与六项 AP 指标精确一致、连衣裙 AP/AP50/AP75 分别守住同图当前版、正式补报误报减少。正确补报移入补充候选或被规则过滤的数量单独披露。候选未通过时，当前已采用配置继续作为默认，诊断配置及其回放结果保留。

## 结果与复现

实测结果、唯一候选、采用判定和运行记录集中在[最终结论](../artifacts/module3_supplement_tiers_v1/conclusions.md)与[完整开发对照](../artifacts/module3_supplement_tiers_v1/report.md)。历史难例核验器的 80% 补报总精度线及用户采用依据继续保留于[父版本报告](../artifacts/module3_dress_hard_verifier_v1/followup_report.md)。

331 项模块三及连衣裙相关测试通过。5 张真实图片经统一入口完成推理，正式输出和补充候选逐数组匹配缓存回放。再次恢复时没有新增逐图重算，278 个回放和导出文件哈希一致。

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_supplement_tiers.py prepare
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_supplement_tiers.py run
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_supplement_tiers.py report
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_selected.py \
  --config configs/module3_supplement_tiers_diagnostic.json /path/to/image.jpg
```

## 工程结构

```mermaid
flowchart TB
    CLI[统一图片入口 module3_selected] --> OLD[已采用 HardVerifierPredictor]
    CLI --> OPT[显式诊断 TieredSupplementPredictor]
    OPT --> OLD
    OLD --> POLICY[补报后处理 dress_supplement_tiers]
    RELEASE[配置、冻结决策与证据哈希] --> OPT
    POLICY --> FORMAL[正式 NPZ 与收据]
    POLICY --> SIDE[独立目录中的补充 NPZ]
    POLICY --> AUDIT[逐实例去向与过滤原因]
    CACHE[已冻结掩码、特征与输入收据] --> STUDY[可恢复同图实验入口]
    STUDY --> POLICY
    FORMAL --> METRIC[独立 AP 评测]
    STUDY --> METRIC
    METRIC --> REPORT[开发对照、九项指标、案例与采用判定]
```

分级入口通过 `configs/module3_supplement_tiers_diagnostic.json` 显式调用。正式预测存为 `<sha>.npz`，低置信候选放在 `supplemental/<sha>.supplemental.npz`，JSON 收据记录两份文件哈希。批量评测读取正式目录，补充候选保留自己的路径和来源。

## 参考依据

Selective Classification 研究通过选择采纳哪些预测来控制覆盖率与错误率。本轮使用已冻结核验器的输出做分流。[NeurIPS 2017 论文](https://papers.neurips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html)

Learn then Test 提供校准后冻结验收的参考。本轮按照固定数据清单测量正式补报的精度与找回数量。[论文](https://doi.org/10.1214/24-AOAS1998) · [官方代码](https://github.com/aangelopoulos/ltt)

TIDE 将实例分割错误拆分分析，SAHI 提供 IoU 与包含比例的后处理实现。项目中的重叠筛查根据真实掩码和来源关系执行。[TIDE](https://github.com/dbolya/tide) · [SAHI](https://github.com/Small-Object-Detection/SAHI/blob/main/sahi/postprocess/utils.py)
