# 模块三技术架构与运行逻辑

## 当前默认：B1＋上装质量评分

原入口先完整执行 B1，随后只修改上装分数。当前入口为 `scripts/module3_predict.py`。[同图回归、真实验证和运行方式](module3_upper_lower_classwise_results.md)

```mermaid
flowchart LR
    I[输入原图] --> B[完整 B1 推理]
    B --> U[上装 G0 特征与原分数]
    U --> H[原 U2 质量头<br/>预计 IoU、P50、P75]
    H --> S[联合质量分与 B1 分数各占一半]
    S --> O[按原实例位置写回上装分数]
    B --> L[保持下装与连衣裙预测及补充候选]
    L --> O
    O --> E[三大类正式结果、补充结果和收据]
```

## 父版本：完整C＋U2＋B1下装边界带

默认入口为`scripts/module3_infer.py`，配置为`configs/module3_selected_lower_refinement.json`。两批下装AP三项均提高，上装与连衣裙完整曲线不变；边界F1退步与用户采用取舍留痕。旧U2与C入口保持。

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

[全部指标、采用依据及运行方式](module3_lower_boundary_adoption.md)


## 父版本：C＋U2（保留原入口回退）

父版本U2入口`scripts/module3_main.py`读取`configs/module3_selected_mainline.json`。完整运行C版后，冻结所有连衣裙输出，对上下装原有实例分别执行U2质量评分和固定比例混合。类别、框、掩码和顺序不变。原C实现与入口保留回退；下方C图为当前主线的父链。[完整采用与保护说明](module3_upper_lower_adoption.md)

```mermaid
flowchart LR
    IMG[输入原图] --> DEFAULT[统一入口 module3_main]
    DEFAULT --> BIND[核对U2和C的权重 源码与配置]
    BIND --> C[完整C链路 检测 分割 核验 连衣裙修复]
    C --> D[冻结连衣裙原生结果与补报]
    C --> G[上下装G0原区域特征]
    G --> Q[U2 两类独立MLP32质量评分]
    Q --> MIX[上装0.75 下装0.50分数混合]
    MIX --> O[三大类正式结果]
    D --> O
    C --> SIDE[补充候选和JSON收据]
```

### 当前工程结构

```mermaid
flowchart TB
    MAIN[scripts/module3_main.py] --> REL[module3_upper_lower_release]
    REL --> CONFIG[configs/module3_selected_mainline.json]
    REL --> U[冻结 UpperLowerPredictor]
    U --> C[冻结 CurrentJointPredictor]
    C --> PIPE[既有检测 HQ-SAM 双核验与连衣裙适配]
    C --> G[G0图像与区域特征]
    G --> HEAD[U2上装头 U2下装头]
    HEAD --> SCORE[仅更新上下装分数]
    PIPE --> KEEP[连衣裙及所有非分数字段保护]
    SCORE --> OUT[正式NPZ 补充NPZ 来源JSON]
    KEEP --> OUT
    QA[回放与真实默认入口检查] --> REL
    GT[GT仅训练和离线评测] --> EVAL[九项指标与逐实例保护核验]
    OUT --> EVAL
```


## 父版本 C组（2026-12-13）

当前统一入口`module3_current.py`采用C组质量头和种子42的rank8 HQ-SAM解码器适配器，追加准入阈值0.50。上装、下装保持，连衣裙重新计分并在原框候选中选择轮廓。历史源码与父版本图保留。[当前采用、指标及运行方式](module3_joint_quality_adoption.md)

```mermaid
flowchart LR
    I[输入原图] --> CLI[统一默认入口 module3_current]
    CLI --> V[校验C方案与冻结权重]
    V --> P[既有检测分割与难例核验父链]
    P --> U[保护上装和下装的全部实例字段]
    P --> E[FG-CLIP2语义与服饰记忆库]
    E --> Q[原区域9B双提示核验]
    P --> M[候选原掩码G0]
    P --> L[原框提示修复 R1与R2]
    L --> H[HQ-SAM解码器 rank8 LoRA]
    M --> F[2596维区域特征]
    H --> F
    F --> S[质量头 预测IoU与两档合格概率]
    S --> A[连衣裙质量评分与候选选择]
    Q --> A
    A --> D[准入0.50 去重 补报总上限两件]
    U --> O[正式三大类结果]
    D --> O
    D --> X[补充候选及决策收据]
```

### 当前工程结构

```mermaid
flowchart TB
    CLI[scripts/module3_current.py] --> RELEASE[module3_joint_release 加载当前采用记录]
    RELEASE --> BIND[configs/module3_selected_joint_quality.json]
    RELEASE --> RUN[已冻结 JointQualityPredictor]
    RUN --> P[父链 HardVerifierPredictor]
    RUN --> SEM[语义编码器与服饰记忆库]
    RUN --> CAP[JointCapture 原生HQ-SAM与LoRA]
    RUN --> T[本地视觉模型双提示核验]
    RUN --> POST[dress_joint_runtime.apply_quality]
    POST --> F[正式预测 NPZ]
    POST --> SIDE[补充候选 NPZ]
    POST --> RECEIPT[JSON 来源与模型调用收据]
    STUDY[原实验与两批回归记录] --> BIND
    QA[module3_joint_adoption 回放验证] --> POST
    QA --> REPORT[采用报告与回放收据]
    GT[官方标注 仅训练及独立评测] --> EVAL[指标与保护检查]
    F --> EVAL
```

## 历史父阶段架构

当前架构在双核验、单向去重与条件 LoRA 后，使用难例加权核验器以 0.50 追加连衣裙实例，作为本阶段定稿。新增可显式调用的补报分级分支，配有面积和独立上下装重叠检查、正式与低置信双出口。中文逻辑图、工程结构图及完整回归结论见[补报分级与主线收尾](module3_supplement_tiers.md)。主线入口见[模块三当前主线](module3_mainline.md)，以下保留各父阶段架构。

<!-- quality-rendered-overview:begin -->
## 历史 v4 中文架构总图

![历史 v4 推理主线与采用依据](../artifacts/module3_quality_adoption_v4/figures/module3_quality_mainline.png)

[可编辑SVG](../artifacts/module3_quality_adoption_v4/figures/module3_quality_mainline.svg)。原自动条件未通过的记录保留；本次按用户接受三项共同小幅提高采用。仅更新连衣裙评分，mask、框、类别和上装下装保持原样。
<!-- quality-rendered-overview:end -->

2026-11-28 采用 schema v4 的 HQ-only、上装／下装 MLP16 和连衣裙十阈值质量分档线性评分，配置为 `configs/module3_selected_v4.json`。完整 6012 图真实推理与 500／5000 图条件检查见对应进度记录。[模块三进度](module3_status.md)

## 总体架构

<!-- dress-current-default-graph:begin -->
### 历史 v4：三类评分与连衣裙质量分档

```mermaid
flowchart LR
    I[原图像素] --> D[GroundingDINO真实检测]
    D --> B[固定阈值 同类NMS 最多20候选]
    I --> H[官方HQ-SAM图像编码]
    B --> M[HQ-only单mask解码]
    H --> M
    M --> F[36维图像与区域特征]
    B --> F
    I --> F
    F --> U[上装MLP16]
    F --> L[下装MLP16]
    F --> R[连衣裙质量分档线性头]
    U --> S[原检测分数与学习评分各占一半]
    L --> S
    R --> S
    M --> O[三类结果 框 mask 分数 来源收据]
    S --> O
    O --> E[独立评测与错误诊断]
    GT[GT仅供训练和评测] --> E
    X[D2类别纠正：实验保留 默认关闭]
    style X fill:#f1f3f5,stroke:#b7bec6,color:#666
```
<!-- dress-current-default-graph:end -->

### 历史D1/D2接入实验（已完成）

本轮实验工程已完成。开发集与完整5000图均通过既定条件，种子7方向一致，默认采用H1_AP50_DRESS_D1_linear；历史H1_AP50保留。全部图像重新执行检测；有框时真实执行图像编码与mask解码，无框时记录空预测和SAM调用0。同一上游输出供当前版和候选版分支共用。

```mermaid
flowchart LR
    A[原图像素] --> B[GroundingDINO真实检测]
    P[原固定服饰提示与阈值] --> B
    B --> C[原图框 类别 短语分数]
    A --> D[官方HQ-SAM真实图像编码]
    C --> E[HQ-only单mask解码]
    D --> E
    E --> F[36维图像与候选特征]
    A --> F
    C --> F
    F --> G[当前版：上装与下装评分]
    F --> H[D1：增加连衣裙质量评分]
    H --> I[D2：可选连衣裙类别纠正]
    G --> J[当前版独立预测]
    H --> K[候选独立预测]
    I --> K
    J --> M[独立评测与错误诊断]
    K --> M
    GT[标注：只进入训练和评测侧] --> M
    M --> N[逐类AP 拆分候选 错类 漏检 案例]
    N --> R{开发与完整回归是否达标}
    R -->|通过| V[发布schema v3]
    R -->|未通过| S[保留H1_AP50]
    classDef frozen fill:#e8f1fb,stroke:#4774a5,color:#183b60;
    classDef adapt fill:#e6f3ec,stroke:#49856a,color:#20543f;
    classDef eval fill:#fff2dd,stroke:#bf9245,color:#6a4a19;
    class B,D,E frozen;
    class G,H,I adapt;
    class M,N,R eval;
```

### 历史D1/D2工程结构与数据流

```mermaid
flowchart TB
    CLI[统一实验入口 module3_dress_repair] --> PRE[冻结数据与模型协议]
    PRE --> INF[真实推理模块 dress_inference]
    INF --> T[原512张train]
    INF --> DEV[原500张开发图]
    T --> TRAIN[仅train拟合评分与分类头]
    DEV --> SEL[开发对照与种子复验]
    TRAIN --> SEL
    SEL --> LOCK[冻结唯一候选]
    LOCK --> FULL[原5000图真实检测与分割]
    FULL --> EVAL[评测模块：GT匹配和分类别指标]
    EVAL --> REP[报告 案例 运行收据与恢复检查]
    REP --> MAIN[条件升级默认主线]
    ACC[鞋包帽：数据与分类预研] -. 独立准备 不计入三类AP .-> MAIN
    HOLD[原保留1000图和官方test] -. 本轮不进入 .-> OFF[保持隔离]
```

512／500／5000清单与原实验完全相同，不重新抽样。D1仅改评分；D2允许连衣裙与上下装间改类，保留框、mask和实例集合，不进行上下装mask拼接。鞋、包、帽仅预留独立类别和数据标注状态，尚未加入推理。

### 父版本H1_AP50架构（保留对照）

```mermaid
flowchart LR
    IMG[原图像素] --> DINO[GroundingDINO Tiny]
    TXT[固定英文服饰提示词] --> DINO
    DINO --> BOX[类别分数与原图坐标框]
    BOX --> CLEAN[阈值0.25 同类NMS0.5 最多20框]
    IMG --> SAM[官方原生HQ-SAM ViT-B]
    CLEAN --> SAM
    SAM --> MASK[逐实例原图尺寸mask]
    MASK --> FEAT[36维图像与预测特征]
    IMG --> FEAT
    CLEAN --> FEAT
    FEAT --> U[上装MLP16 固定种子42]
    FEAT --> L[下装MLP16 固定种子42]
    U --> MIX[原检测分数与学习概率各占0.5]
    L --> MIX
    CLEAN --> D[连衣裙保留检测分数]
    MASK --> OUT[三大类 框 mask 分数 收据]
    MIX --> OUT
    D --> OUT
    OUT --> EVAL[独立评测器]
    GT[官方validation真值 仅评测侧读取] --> EVAL
    EVAL --> REP[总体 逐类 分组指标与失败案例]
```

HQ-SAM根据图像和框切出轮廓，服饰类别由GroundingDINO给出。上装、下装按混合评分排序，连衣裙保留检测分数；原生质量分作为评分特征之一，不直接当作校准概率。主线不改变H1候选集合、框、类别和mask，也不追加NMS或截断。默认入口`scripts/module3_selected.py`读取`configs/module3_selected_v2.json`，推理只接收图片路径。

5000图批处理复用历史检测结果并真实重算HQ-only mask，再应用同一评分头；原检测分数保留，用于同图H1对照。四进程各两线程、按图可恢复，标注只在后续评测侧读取。进度及最终5000图数字见[批处理报告](../artifacts/module3_ap50_formal_v1/report.md)，不将500图成绩改标为5000图结果。

## 两级类别与数据隔离

```mermaid
flowchart TB
    ROOT[服饰] --> UP[一级 上装]
    ROOT --> LOW[一级 下装]
    ROOT --> DRESS[一级 连衣裙]
    UP --> U[二级原始类别1至6]
    LOW --> L[二级原始类别7至9]
    DRESS --> R[二级原始类别10至13]
    U --> KEEP[保留原始类别 以后接二级识别]
    L --> KEEP
    R --> KEEP
```

原始13类真值保留，不改写原数据；评测时映射为上装、下装、连衣裙。同一图像的多个同类服饰仍是不同实例。新预测的二级类别为空，不用一级类别伪造二级结果。

正式清单从官方validation中按冻结哈希顺序选5000图，排除旧106图开发集。30图接线检查取自旧开发集，与正式5000图隔离。官方train/validation/test归属不变；该基线阶段不训练、不读test，当前连衣裙专项仅用train拟合轻量头。旧模型在完全相同5000图上重新推理并映射到三大类，以独立评测器重算。

## 坐标与分割逻辑

```mermaid
flowchart LR
    A[DINO归一化中心框cxcywh] --> B[换成原图xyxy]
    B --> C[裁到原图边界 去掉无效框]
    C --> D[官方SAM坐标变换]
    D --> E[图像特征每图计算一次]
    E --> F[每批最多4框解码 单框单mask]
    F --> G[还原原图尺寸 二值mask]
    G --> H[无损位压缩NPZ 加SHA256收据]
```

内部原始标注bbox为xywh；GT多边形始终在原图尺寸栅格化。HQ-SAM使用官方原生ViT-B源码与原始权重，当前HQ-only为`multimask_output=False`、`hq_token_only=True`；历史B0融合才使用`hq_token_only=False`。跨类重叠候选保留用于诊断，不能通过隐藏冲突提高成绩。

## 可恢复运行

```mermaid
flowchart TD
    START[启动冻结协议] --> ID[核对模型 源码 配置 数据哈希]
    ID --> SCAN[逐图检查已提交收据]
    SCAN --> EXIST{已有完整匹配预测}
    EXIST -->|是| SKIP[跳过已完成图片]
    EXIST -->|否| RUN[只对待完成图片推理]
    RUN --> OK{是否成功}
    OK -->|是| SAVE[先保存NPZ 再原子提交收据]
    OK -->|否| RETRY[重试并记错误 不当空预测]
    SAVE --> PROG[更新进度]
    SKIP --> PROG
    RETRY --> PROG
    PROG --> ALL{5000图是否全部完成}
    ALL -->|否| RUN
    ALL -->|是| EVAL[独立评测 自动更新结果与文档]
```

协议或文件损坏时拒绝复用。正常未检出目标会保存空预测并按漏检计分；程序异常另记错误，整批不标为完成。单进程锁避免重复启动正式控制器。

## 评测和诊断的边界

项目内AP采用类别相关匹配、0.50至0.95阈值与101点插值；未实现完整COCO的crowd与面积分档规则，因此不称官方COCO评测。IoU和Dice采用同类、分数顺序、一对一且IoU≥0.5的匹配，未匹配真值计0。框召回为同类框IoU≥0.5的覆盖比例，不是框AP。

遮挡、视角、缩放、zoom_in分组均按“图像包含该属性值”选图，保留整图所有实例，各组可重叠。GT框诊断单独保存，明确使用了真值框和类别，不混入端到端AP。

最初HF转换HQ-SAM适配出现碎片轮廓，已保留在`converted_adapter_initial`中。当前正式实现已切换到未修改的官方原生预测器，经过同图与批量框检查；被拒绝的转换结果不进入正式比较。

[历史Mask R-CNN架构快照](archive/module3_architecture_pre_grounded_20261125.md)保留训练、冻结、checkpoint、顺序实验等实现说明；不代表当前继续执行那些训练任务。

## 三大类基线的分阶段诊断

```mermaid
flowchart LR
    CACHE[冻结的5000图预测] --> CHECK[核对收据与哈希]
    GT[独立读取GT] --> CHECK
    CHECK --> AP[重算AP 核对原值]
    CHECK --> STAGE[框覆盖 类别 轮廓 额外预测]
    STAGE --> CASE[按ID固定选择案例]
    DEV[独立106图] --> E2E[同配置端到端]
    DEV --> ORACLE[GT框辅助HQ-SAM 不计AP]
    AP --> REPORT[三大类报告与下一轮建议]
    CASE --> REPORT
    E2E --> REPORT
    ORACLE --> REPORT
```

本阶段新增工具在第一阶段控制器结束前保持等待，不修改运行中的模型和源码。GT阶段覆盖与预测一对一诊断分别统计；辅助真值框结果被正常AP入口拒绝。详细定义和运行状态见[第二阶段说明](module3_top3_diagnostics.md)。

## 正式报告交付逻辑

```mermaid
flowchart LR
    SEALED[5000图与106图产物] --> VERIFY[只核验 收据 哈希 指标与隔离]
    VERIFY --> EVIDENCE[结合逐类指标与案例复核结论]
    EVIDENCE --> BUILD[只重建Word与页面]
    BUILD --> REVIEW[逐页实际检查 绑定结果与页面哈希]
    REVIEW --> PUBLISH[原子发布 保留上一版]
    PUBLISH --> DONE[交付完成]
    BUILD -->|失败| BUILD
    VERIFY -->|尚未完成| WAIT[等待现有任务 不重复推理]
```

独立收尾入口不调用预测或训练。候选变化后旧检查失效；生成成功不等于已经发布。详细操作见[正式交付说明](module3_delivery.md)。

## 类别打分核查与新模型对照准备

```mermaid
flowchart TB
    DEV[固定106张开发图] --> RAW[分别用B0与B2提示运行DINO]
    RAW --> CACHE[保存全部查询框 原始token分数 分词位置与哈希]
    CACHE --> PARITY[原规则重放 与历史106图逐项核对]
    PARITY --> FIXED[固定各自候选框 排序与mask 仅替换类别判定]
    FIXED --> DIAG[匹配框分类准确率与混淆 不是AP]
    PARITY --> SCORE[短语跨度归一化打分]
    SCORE --> CLEAN[原阈值和候选清理保持不变]
    CLEAN --> SAM[原生HQ-SAM 完全相同框可复用已核验mask]
    SAM --> METRICS[S0与S2完整链路AP及分组诊断]
    METRICS --> REGISTER[只登记开发候选 默认B0保持]
    PREP[SAM 3独立接口与环境预检] -.未来有GPU及权重后.-> SAM3[同106图实测 尚未执行]
    REGISTER -.后续统一比较.-> SELECT[冻结一个胜出方案]
    SAM3 -.后续统一比较.-> SELECT
    SELECT -.当时的确认设计.-> CONFIRM[保留1000图 后由用户取消]
```

原始检测缓存用于隔离类别打分变化，按图像、源码、配置、权重及分词身份校验。固定候选诊断保留原检测分数，不把类别变化混同于筛框变化；完整链路则重新执行筛框与HQ-SAM，按实际调用和复用数量分别记时。缓存回放耗时不能当作冷启动推理速度。

SAM 3适配器仅接收原图，目标输出仍是原图尺寸的三大类实例。当前缺少CUDA、模型安装和权重，状态为`not_ready`，真实模型验证为`not_run`。本轮不修改当前环境，不使用官方test或新增1000图，不训练。[核查协议与结果](module3_scoring_diagnosis.md) · [SAM 3交接清单](module3_sam3_handoff.md)。

## 历史免训练轮廓对照

```mermaid
flowchart TB
    IMG[图像像素] --> BOX[固定B0检测框 类别 分数与顺序]
    IMG --> ENC[同一原生HQ-SAM图像编码]
    BOX --> SUM[B0 SAM与HQ融合输出]
    BOX --> HQ[H1 HQ-only输出]
    ENC --> SUM
    ENC --> HQ
    SUM --> SAVE[不同模式的预测与身份收据]
    HQ --> SAVE
    SAVE --> EVAL[独立评测与几何一致性核对]
    GT[GT仅在评测侧读取] --> EVAL
    EVAL --> QUICK[106图至少一项主指标提高]
    QUICK -->|是| DEV[固定新增500图 同图两方案]
    QUICK -->|否| STOP[记录负结果 保留B0]
    DEV --> NINE[逐类AP AP50 AP75九项与配对区间]
    NINE -->|九项均提高且总体AP增加至少1个百分点| PENDING[仅登记待确认候选]
    NINE -->|未通过| PARTIAL[保留局部冠军 不拼接模型成绩]
```

106图复用经过核验的历史检测，500图共享一次检测和图像编码，分别执行两种mask解码。两种模式用独立协议和缓存保存；该轮质量分不参与重排序。共享编码的成本与各分支解码单独记录，不作为两个独立冷启动模型的时延。该轮未训练评分头、未运行SAM 3或保留1000图；后续评分训练与主线合并见下方。[执行说明](module3_mask_mode.md) · [历史结果](../artifacts/module3_mask_mode_v1/report.md)。

### 用户采用决定

上述500图实验自动判定仍为8项提高、连衣裙AP75下降，未通过九项共同提高。用户当时接受该取舍，形成父版本`configs/module3_selected_v1.json`；后续用户再次明确采用评分方法，当前同一入口`scripts/module3_selected.py`默认读取v2配置，执行HQ-only＋评分头。保留原实验状态、阈值和B0结果，1000图未运行。

## 历史AP50专项：只学习上装和下装评分

```mermaid
flowchart LR
    TR[固定512张官方train像素] --> H1[冻结的GroundingDINO与HQ-only]
    H1 --> P[原框 类别 mask与检测分数]
    TR --> F[36维图像与预测特征]
    P --> F
    P --> Y[训练侧计算同类mask IoU是否达到0.5]
    GT[官方train标注] --> Y
    F --> HEAD[上装与下装独立小评分头]
    Y --> HEAD
    HEAD --> CKPT[两种头型 两种种子 固定轮次]
    VA[已固定500图H1预测与图像特征] --> SCORE[仅调整上装与下装分数]
    CKPT --> SCORE
    SCORE --> EVAL[独立AP50与其他指标评测]
    VG[validation真值 仅评测侧读取] --> EVAL
    EVAL --> CHOICE[同一头型两种子均提高才保留候选]
    CHOICE --> BUNDLE[已导出两类MLP16 种子42候选包]
    BUNDLE --> ADOPT[用户明确采用 已合并默认主线]
    ADOPT --> APPLY[原5000图更新 不重新训练]
```

特征包含原有10短语分数、检测分数、未校准原生质量分、框/mask形状及区域颜色，不额外加载视觉模型。标准化和网络参数仅用train拟合。候选集合、框、类别、mask及连衣裙评分相对H1不变，也不重做NMS；上装AP50是主目标，下装独立检查。原专项没有自动采用，当前由用户明确决定合并为`H1_AP50`，不改写历史实验判定。[主线说明](module3_mainline.md)。

已完成：同一500图上，上装AP50由55.75%提高至69.20%，下装由69.69%提高至75.24%，两类均在种子42和7上提高；AP/AP75也提高，连衣裙保持原值。500份候选几何核验、独立2图批量推理及恢复核验通过。随后默认主线真实推理与该候选精确一致、30项相关回归通过，已按用户要求跳过1000图并处理历史5000图。[前序实测](../artifacts/module3_ap50_v1/conclusions.md) · [当前处理状态](../artifacts/module3_ap50_formal_v1/state.json)。

5000图更新已全部完成：当前主线总体AP/AP50为45.25%/67.13%，上装/下装AP50为73.81%/74.33%。相对同图H1，评分头带来上装AP50 +14.7734、下装 +4.7785个百分点；连衣裙指标相同。原5000图B0、旧模型与500图开发结果分开保留，恢复检查禁止重推理和训练后仍通过，5012份文件哈希不变。[最终5000图证据](../artifacts/module3_ap50_formal_v1/conclusions.md)。

<!-- dress-quality-architecture:begin -->
## 历史自动判定与六组实验结构（用户采用决定另记）

以下是已完成的六组实验结构。六组开发对照没有候选通过全部条件。原框质量分档G0_quality完成同一5000图诊断，连衣裙三项小幅提高，但均不足1个百分点；种子7开发复验未全部同向，真实轮廓IoU/Dice不变，因此保留当前v3，不发布v4。上装、下装AP/AP50/AP75精确不变。原6012张真实推理已完成；原自动判定当时没有替换v3。随后用户接受三项小幅共同提高，已将G0_quality合并为上方v4架构。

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


<!-- dress-quality-architecture:end -->
