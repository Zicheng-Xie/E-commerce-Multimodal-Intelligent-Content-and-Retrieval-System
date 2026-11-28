# 连衣裙精细评分与轮廓优化

本轮承接已经采用的v3：连衣裙AP/AP50/AP75为42.73%／59.55%／50.14%，总体AP46.83%。此前改进主要来自评分排序；本轮独立比较评分质量目标与分割提示框，检查轮廓本身是否改善。执行状态和最新实测数字以[实验报告](../artifacts/module3_dress_quality_v2/report.md)为准。

## 固定实验

原512张官方train、500张开发图、5000张已知回归图保持不变。每张图真实执行GroundingDINO，有候选时执行原生HQ-SAM编码与HQ-only解码。当前实验内可共享编码，不读取旧预测作为模型输入。大模型权重冻结；轻量linear评分头仅在512张train上训练。

|分割分支|二元评分目标|十阈值质量目标|
|---|---|---|
|G0：原框|冻结v3；另做重训复现|G0_quality|
|G5：宽高扩大5%|G5_binary|G5_quality|
|G10：宽高扩大10%|G10_binary|G10_quality|

分割提示框以中心扩大并裁到原图边界；检测框保持原值。仅连衣裙改变mask与评分，上装、下装保持原结果。不合并mask、不改类别、不追加NMS。质量目标是与同类GT最大IoU通过0.50、0.55……0.95十个阈值的比例，采用软标签二元交叉熵。36维特征标准化只拟合train。固定linear、100轮、batch128、AdamW、学习率0.01、weight decay0.0001，检测分数与学习概率各占0.5。种子42选型，种子7复验。

## 逻辑结构

```mermaid
flowchart LR
    I[原图像素] --> D[GroundingDINO真实检测]
    D --> B[原始框 类别 检测分数]
    I --> E[HQ-SAM共享图像编码]
    B --> G0[原框HQ-only分割]
    B --> G5[仅连衣裙提示框扩大5%]
    B --> G10[仅连衣裙提示框扩大10%]
    E --> G0
    E --> G5
    E --> G10
    G0 --> F[各分支36维图像与区域特征]
    G5 --> F
    G10 --> F
    F --> Q[连衣裙二元或质量分档评分]
    G0 --> P[上装下装原mask与原评分]
    P --> O[三大类预测]
    Q --> O
    O --> V[独立评测与轮廓检查]
    GT[GT仅供训练和评测] --> V
    classDef model fill:#e8f1fb,stroke:#4774a5,color:#183b60;
    classDef adapt fill:#e6f3ec,stroke:#49856a,color:#20543f;
    classDef eval fill:#fff2dd,stroke:#bf9245,color:#6a4a19;
    class D,E,G0,G5,G10 model;
    class F,Q,P adapt;
    class V eval;
```

扩大提示框不是扩大检测召回；HQ-SAM原生质量分仍只是特征之一，不称为经过校准的HQ轮廓质量概率。

## 工程与执行顺序

```mermaid
flowchart TB
    CLI[独立入口 module3_dress_quality] --> PRE[冻结源码 配置 权重 数据清单]
    PRE --> FIVE[5图真实兼容检查]
    FIVE --> PILOT[20图吞吐与内存实测]
    PILOT --> INF[512训练图和500开发图真实推理]
    INF --> T[仅train生成标签与训练轻量头]
    T --> DEV[开发500图六组对照及种子7复验]
    DEV --> LOCK[冻结一个候选]
    LOCK --> FULL[原5000图真实检测 编码 解码]
    FULL --> EVAL[当前v3与唯一候选同图评测]
    EVAL --> CHECK[恢复验证 运行入口检查 回归测试]
    CHECK --> GATE{全部升级条件通过}
    GATE -->|是| V4[新增v4并接入默认入口]
    GATE -->|否| V3[保留v3和本轮诊断结果]
    HOLD[保留1000图与官方test] -. 不进入本轮 .-> ISO[保持隔离]
```

原5图和20图属于500开发图，不额外抽样。每图记录检测、编码、解码实际调用次数；空预测如实记录编码/解码0。两进程、各两线程、每批4框；中断恢复只复用本轮同协议且哈希一致的结果。

## 选优与验收

开发和已知5000图均要求连衣裙AP/AP50/AP75分别提高至少1个百分点，上装下装三项保持一致，总体AP提高。同类mask覆盖率@0.5不下降，逐GT最佳同类mask IoU及对应Dice均提高，避免把评分变化当成轮廓变化。独立逐GT检查不是一对一AP。

种子7须三项改善方向一致；仅在开发500图选型。按连衣裙AP、AP50、AP75排序，同分优先更小扩框。未通过时，最佳诊断候选仍完成5000图，但不升级、不在5000图改方案。开发集和5000图均已曝光，不称独立未见验收集。

## 运行与产物

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_quality.py run
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_quality.py status
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_quality.py resume
```

配置：`configs/module3_dress_quality_v2.json`；产物：`artifacts/module3_dress_quality_v2/`。支持prepare、infer、train、evaluate、report和check独立命令。预测入口只接收图像，GT仅进入训练标签生成和独立评测。

逐图保留原始检测框、分割提示框、模式、原始分数、最终分数、特征和调用收据。交付六组开发表、当前v3与候选逐类/分组指标、IoU/Dice/框指标、混淆与错误分类、固定改善/退步案例、检查收据和版本结论。默认不训练大模型、不租服务器、不使用test、不上传GitHub。
