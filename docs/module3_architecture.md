# 模块三技术架构与运行逻辑

更新：2026-11-27。当前默认版本为`H1_AP50`：GroundingDINO → 原生HQ-SAM的HQ-only输出 → 上装/下装独立MLP16评分。用户明确要求直接合并本轮方法并更新原5000图，跳过保留1000图确认。父版本H1与原融合B0保留为对照，先交付三大类分割；SAM 3仍为未实测的独立候选。[当前入口](module3_mainline.md) · [实际进度](module3_status.md)。

## 总体架构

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

正式清单从官方validation中按冻结哈希顺序选5000图，排除旧106图开发集。30图接线检查取自旧开发集，与正式5000图隔离。官方train/validation/test归属不变；本轮不训练、不读test。旧模型在完全相同5000图上重新推理并映射到三大类，以独立评测器重算。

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

内部原始标注bbox为xywh；GT多边形始终在原图尺寸栅格化。HQ-SAM使用官方原生ViT-B源码与原始权重，`multimask_output=False`、`hq_token_only=False`。跨类重叠候选保留用于诊断，不能通过隐藏冲突提高成绩。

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

## 当前免训练轮廓对照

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

## 当前AP50专项：只学习上装和下装评分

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
