# 连衣裙完整掩码质量与修复实验（本机CPU/MPS）

当前默认expanded_2保持不变。数据采用原train2048、校准1024、开发500、回归5000／1000清单。CUDA与外部GPU已按用户修正移出本轮，计算收据使用本机实际耗时。

当前状态：`complete`。

实测分割设备选择：mps；LoRA可行性：True。

- A train：2048/2048图，特征6267条，完整：True。
- A calibration：1024/1024图，特征2930条，完整：True。
- A development：500/500图，特征1426条，完整：True。
- B train：2048/2048图，特征8949条，完整：True。
- B calibration：1024/1024图，特征3960条，完整：True。
- B development：500/500图，特征1958条，完整：True。
- C train：2048/2048图，特征8949条，完整：True。
- C calibration：1024/1024图，特征3960条，完整：True。
- C development：500/500图，特征1958条，完整：True。
- C formal：5000/5000图，特征19019条，完整：True。
- C confirmation：1000/1000图，特征3851条，完整：True。

冻结候选：`C`。

formal：连衣裙AP／AP50／AP75＝56.9837%／80.1352%／65.5150%。

confirmation：连衣裙AP／AP50／AP75＝56.2497%／81.5387%／61.3386%。


不把单元测试、梯度试跑或部分特征清单当作完整效果。两批回归均已曝光，未运行的指标保持待测。原生上下装逐实例保护；GT仅用于监督与独立评测。未使用官方test、未上传GitHub、未自动采用新方案。
