# 模块三：上下装质量评分专项

2026-12-13完成独立实验；2026-12-15按用户采用意向接入本地主线。当前入口为`scripts/module3_main.py`，连衣裙结果继续受保护。[采用、回退与架构](module3_upper_lower_adoption.md)

在完整C输出之后，为上装、下装分别增加一个小型评分头。它根据候选的语义、几何和掩码缩略图，估计轮廓与本类目标的匹配质量，再与原分数混合。类别、框、掩码、实例数和原始顺序不变，连衣裙原生结果与补报均不重新打分。

U1等权训练；U2对局部覆盖或错盖其他类别的难负例加2倍训练损失。两类各使用隐藏层32维的MLP，训练数据仅来自官方train的2,048图；标准化只在train拟合，原1,024图校准轮次和混合比例，原500图开发集冻结唯一方案。冻结结果为U2、种子42、上装混合比例0.75、下装0.50。种子7不改比例进行复验，校准与开发的六项指标均提高。

| 同图回归 | 类别 | C版 AP → U2 | AP50 | AP75 |
|---|---|---:|---:|---:|
| 原5,000图 | 上装 | 52.1509% → 59.7794% | 73.8081% → 82.0232% | 57.3702% → 66.3629% |
| 原5,000图 | 下装 | 45.6028% → 51.1773% | 74.3288% → 78.0980% | 47.2381% → 54.5263% |
| 原1,000图 | 上装 | 54.9649% → 62.3693% | 75.3542% → 82.4827% | 60.9218% → 70.0446% |
| 原1,000图 | 下装 | 43.6718% → 48.6357% | 72.2359% → 75.8159% | 43.8722% → 50.3527% |

连衣裙三项及完整曲线精确一致：5,000图为56.9837%／80.1352%／65.5150%，1,000图为56.2497%／81.5387%／61.3386%。总体AP分别从51.5791%升至55.9801%、从51.6288%升至55.7516%。

两批回归使用同一冻结候选，没有按数据集切换规则。两批均为已经曝光的回归集；本轮完整复用经哈希核验的真实模型预测与G0特征，另完成20张固定开发图的真实入口检查。所有非分数字段与连衣裙分数逐实例精确一致；特征重算存在最高约2.48×10⁻⁶的微小浮点差异，保留该记录，最终评分最大差5.36×10⁻⁷，均低于1e-6核查线。评分改善没有增加检测覆盖或改变轮廓，因此本轮暂不启动额外R1轮廓分支。

新增特征缓存约0.2GB，不保存大型编码器张量，写入受25GB剩余空间下限保护。A/B的14,310个历史文件哈希核对不变，原C默认配置不变。153项相关测试及Black、flake8检查通过。官方test未使用，未上传GitHub。

运行与恢复：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_upper_lower.py prepare
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_upper_lower.py run
PYTHONPATH=src:scripts PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-mac/bin/python scripts/module3_upper_lower_smoke.py
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_upper_lower_predict.py /path/to/image.jpg
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_upper_lower_report.py
```

`run`会恢复同协议下已完成的特征、训练与评测，不因种子复验的数值不达标而跳过两批回归。数据、源码、配置或权重身份变化后拒绝复用。预测API只接收图像；监督与GT诊断位于独立的训练、评测侧。

交付：[完整报告](../artifacts/module3_upper_lower_v1/report.md) · [冻结候选](../artifacts/module3_upper_lower_v1/frozen_candidate.json) · [逐类回归曲线](../artifacts/module3_upper_lower_v1/regression.json) · [验收收据](../artifacts/module3_upper_lower_v1/verification.json) · [真实入口检查](../artifacts/module3_upper_lower_v1/runtime_checks.json) · [排序改善与退步案例](../artifacts/module3_upper_lower_v1/cases/formal_ranking.json)
