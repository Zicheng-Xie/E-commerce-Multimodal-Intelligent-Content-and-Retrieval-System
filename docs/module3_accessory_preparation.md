# 模块三鞋、包、帽扩展准备

更新：2026-11-27。状态为数据与接口预研，不代表已经具备鞋包帽识别能力。本轮主任务仍为512／500／5000图的连衣裙专项真实推理。

## 类别与评测口径

保留上装1、下装2、连衣裙3；预留鞋4、包5、帽6。鞋不归下装。前三类当前AP不混入新类别。旧数据图片里可能出现鞋包帽，但没有相应实例标注，因此不能把未标注区域视为可靠负样本。

配置见`configs/module3_accessory_preparation_v1.json`，扩展默认关闭。数据记录需区分`annotated_present`、`annotated_absent`、`not_annotated`、`unknown`；只有经过该类别完整标注协议核验，才能使用“标注不存在”训练负样本。当前数据转换和三类预测接口不受影响。

## 数据源核查

|项目|Fashionpedia（首选）|ModaNet（备选）|
|---|---|---|
|相关标签|shoe、bag, wallet、hat|boots、footwear、bag、headwear|
|标注|COCO风格实例分割、bbox、属性；支持polygon或RLE|COCO风格polygon、bbox，13个服饰元类别|
|获取|CVDF官方提供train图像、val/test图像及分开的标注下载|官方仓库提供标注，图像基于PaperDoll来源，需另核可获取性|
|类别边界|bag, wallet合并标签不能假装只有手提包；帽与发带分开|boots与footwear可汇总鞋；headwear需先审查帽/其他头饰边界|
|使用条件|官方标注与本体为CC BY 4.0；图像版权不归Fashionpedia，需另依图像来源条款核验|官方标注许可CC BY-NC 4.0；图像来源条款另核|
|存储规划|HTTP HEAD实测训练图zip为3,344,364,592字节（约3.34GB），val/test图zip为236,499,034字节（约0.24GB）；验证标注约14.53MB。保留原包＋解压＋预测，初步预留至少10GB，实际解压大小另测|官方README标注train约101MB、val约210KB；图像总量与可获取量待核，不填写虚构GB数|
|本轮状态|只核查官方说明，未下载大规模图像或运行新类别实验|只核查官方说明，未下载图像|

来源（核查日期2026-11-27）：[Fashionpedia官方数据仓库](https://github.com/cvdfoundation/fashionpedia)、[官方类别定义](https://github.com/KMnP/fashionpedia-api/blob/master/data/demo/category_attributes_descriptions.json)、[使用条款](https://fashionpedia.github.io/home/data_license.html)、[ModaNet官方README](https://github.com/eBay/modanet)、[ModaNet标注许可](https://github.com/eBay/modanet/blob/master/LICENSE)。数据下载和商用资格仍以实际资源逐项核验为准。

文件长度收据保存在`artifacts/module3_dress_repair_v1/accessory_sources.json`。本轮仅发送HEAD请求，下载正文0字节；10GB为后续空间规划，不是已经测得的解压体积。

## 后续小目标实验顺序

1. 首先用新数据的官方划分，建立鞋、包、帽完整标注的小型开发集与留出集，保留原实例粒度、遮挡和尺寸。对来源图像SHA-256及解码RGB重复做隔离检查。
2. 先固定原图推理基线，再分别测试更高分辨率和25%重叠裁剪；不同时修改提示、阈值、尺寸以混淆原因。
3. 裁剪记录原图尺寸、裁剪原点与缩放系数，mask和bbox逐步逆变换至原图。只对同类别、同一实际物体的跨裁剪重复候选合并；相邻两只鞋不得仅因相近而合并，保留原标注实例定义。
4. 除AP/AP50/AP75外，按目标面积占原图比例分组（<1%、1%—5%、≥5%），报告召回、重复检测、边界偏移和耗时。每组保留整图全部标注，标明此为项目内分档，不冒称COCO small定义。
5. 原图、大分辨率和裁剪方案在同一清单选优；冻结后在新留出集确认，再决定是否接入默认六类能力。

六类接入时还需单独检查候选预算：多人穿搭加上两只鞋、包和帽可能超过当前每图20实例的上限，届时以20／40候选作独立对照，同时报告小物件召回、额外误检和耗时；本轮三类预算保持20。跨类重叠可能来自正常穿戴或遮挡，不采用全局跨类NMS强删。先保持整图上下文供检测，再比较裁剪提示分割，避免把手提包带、帽檐等细部简单裁掉。

## 六类实现前的接口迁移检查

- 新数据ID使用独立来源命名空间，例如`fashionpedia/train2020/...`，不改现有`train/...`和`validation/...`，也不按相同数字ID跨数据源拼接。
- 按来源类别名称映射，保存原类别ID与名称；Fashionpedia原ID从0开始，不能直接套用当前13类的编号规则。数据适配需同时支持polygon和RLE，保留`iscrowd`及逐图license。
- 当前评分特征严格固定10个服饰短语、共36维。加入鞋包帽提示时需发布新的提示与特征版本，或明确提取原10列供旧评分头使用；不能把扩展后的短语分数直接喂给现有头。
- 六类预测使用新的类别校验与发布版本，不直接放宽当前三类校验器。三类旧模型、数据和评测仍可显式使用，扩展关闭时不产生新类别。
- 建立鞋包帽评测前明确RLE、crowd和标注缺失处理，优先对接来源官方COCO风格评测；若采用项目内指标，应独立标明差异，不直接与当前三类AP合并平均。

目前未实施六类推理、扩展训练、数据下载或新类别AP评测。
