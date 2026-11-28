# 模块三v4：按用户决定采用连衣裙质量分档

根据用户最新决定，接受连衣裙AP、AP50、AP75共同小幅提高，正式采用G0_quality为本地默认v4。上装、下装六项AP指标精确不变，总体AP为46.9318%。原“各提高1个百分点＋轮廓改善＋种子复验”自动条件仍记录为未通过，本次依据是用户明确采用，不改写原门槛或结果。

|连衣裙指标|父版本v3|当前默认v4|变化（百分点）|
|---|---:|---:|---:|
|AP|42.7330%|43.0416%|+0.3086|
|AP50|59.5483%|59.5770%|+0.0287|
|AP75|50.1432%|50.5147%|+0.3716|

## 当前默认链路

图像 → GroundingDINO → 官方原生HQ-SAM HQ-only（原框）→ 上装/下装原MLP16评分＋连衣裙十阈值质量分档线性评分 → 三大类结果。检测分数和学习评分各占0.5；使用既有G0_quality_42权重。框、mask、类别、候选集合不变，D2与扩框均关闭。

本次采用直接复用已完成的同一512／500／5000图实验结果，不重新训练或重跑5000图。本次新增两图真实CLI核对，47项相关测试通过；像素级mask及逐实例分数与已评测候选精确一致。

## 采用依据与历史边界

原开发和完整回归的自动条件、种子7判定均保留为false；原实验adoption.json仍记录当时未自动采用。本次新的user_acceptance.json记录用户接受已知5000图上的小幅共同提高与轮廓不变，不冒充独立确认、业务验收或轮廓改善。原保留1000图与test未用，未上传GitHub。

[用户采用记录](user_acceptance.json) · [真实CLI核对](runtime_check.json) · [新版本测试](tests.log) · [原实验完整报告](../module3_dress_quality_v2/report.md)

## 默认入口与历史对照

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_selected.py /path/to/image.jpg
```

默认配置为configs/module3_selected_v4.json，默认输出目录为artifacts/module3_selected_v4/predictions。使用--config可显式加载v1／v2／v3对照。

![当前v4中文架构](figures/module3_quality_mainline.png)

[SVG原图](figures/module3_quality_mainline.svg) · [统一主线](../../docs/module3_mainline.md) · [统一进度](../../docs/module3_status.md)

下一步继续围绕整件连衣裙错类、真实上下装搭配与缺少整件候选进行独立诊断，不追加统一扩框或无边界评分搜索。
