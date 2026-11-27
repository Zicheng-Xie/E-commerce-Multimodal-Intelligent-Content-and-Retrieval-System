# 模块三SAM 3实测交接清单

本轮仅完成接口、固定官方参考源码和环境检查，尚未执行SAM 3。统一主线仍为预训练模型与服饰适配，先比较三大类。默认方案保持GroundingDINO＋原生HQ-SAM的B0；1000张确认图继续保留。

## 已固定的目标

- 官方仓库：<https://github.com/facebookresearch/sam3>
- 代码提交：`31cb7e624e4fe95301b1be1d4e809111593d2e45`。
- 权重目标：官方`facebook/sam3`图像概念分割模型，本轮未申请访问、未下载，也没有权重校验值。
- 本地目标位置、源码路径和启用开关在`configs/module3_grounded_scoring_v1.json`的`sam3`部分。
- 对应提交的README、图像处理器和模型构建器参考代码保存在本轮实验的`references/`中；本地PDF及其哈希登记于论文索引。

官方README的基础要求为Python≥3.12、PyTorch≥2.7、CUDA兼容GPU及CUDA≥12.6。应使用隔离GPU环境，保留当前本机环境。完整GPU依赖锁和显存需求要在实际机器验证后记录，本轮没有生成“GPU部署已通过”的收据。

## 实测前必须补齐

1. 提供可用NVIDIA GPU环境并记录驱动、CUDA、PyTorch、精度及设备型号；不因准备交接而自动租用资源。
2. 经官方流程获取权重，核对发布校验值，在配置填入本地文件位置与`checkpoint_sha256`。
3. 检出固定源码提交并确认工作区未改动，安装的`sam3`模块必须来自该检出目录。
4. 当前`enabled=false`保持；正式执行阶段才显式启用。探测器同时检查CUDA、模型安装、源码提交及工作区、权重文件与哈希。条件缺失时不得自动下载或按成功处理。

准备状态可以用现有环境离线查看：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python -c 'import json; from pathlib import Path; from multimodal_ecommerce.sam3_adapter import probe_sam3; print(json.dumps(probe_sam3(json.loads(Path("configs/module3_grounded_scoring_v1.json").read_text())["sam3"]), indent=2))'
```

## 适配契约与验证顺序

`Sam3Adapter.predict(image_path)`只接收原图路径。使用B0的10个短概念逐个提示，每图图像特征只计算一次，每个概念前清除旧提示；不拼接为长句，不向模型传入GT。按词表映射为三大类。

输出为原图xyxy框、原生bool实例mask、原生分数、顶层类别、触发概念，二级类别为未实现。当前接口准备值为SAM 3原生0.5置信度阈值；不同于DINO分数尺度，应作为独立方案配置记录。统一上限20实例、同类框抑制0.5，保留跨类冲突用于分析。

先完成单图与相同清单前5张接线检查：尺寸、坐标、空结果、多实例、概念与类别、序列提示状态隔离。然后在完整106图用同一项目评测器输出三大类AP/AP50、IoU/Dice、错类/漏检/阶段统计及运行成本。

在B0、S0/S2开发候选和SAM 3之间统一选择一个方案，采用既定AP增幅及类别保护线，冻结后再使用保留1000图。SAM 3论文公共基准成绩不当作本项目实测结果；接口fixture单测也不当作模型验证。

[本轮核查说明](module3_scoring_diagnosis.md) · [环境探测收据](../artifacts/module3_grounded_scoring_v1/sam3_readiness.json) · [论文索引](../Module%20Three参考论文/README.md)
