# 模块三正式结果核验与报告交付

当前默认主线已升级为H1_AP50，并完成原5000图更新，总体AP/AP50为45.25%/67.13%，上装/下装AP50为73.81%/74.33%。[当前入口](module3_mainline.md) · [最新5000图结论](../artifacts/module3_ap50_formal_v1/conclusions.md)。

本文以下保留历史B0的5000图基线、106图诊断及原Word报告的核验与发布方法；旧控制器和报告不被改标为新主线。独立收尾入口不调用模型推理、训练或重新计算AP，Word生成失败时只恢复文档步骤。

## 三项操作

在项目根目录执行，只核验已有结果：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_top3_finalize.py verify
```

核验覆盖完整5000/106清单、官方validation归属和两组隔离、模型权重与源码、预测收据与文件哈希、同图指标、缓存AP一致性、GT辅助隔离、逐类与案例产物，以及成功测试收据。输出包括结果指纹，不打印数千条逐图记录。正式分析未完成时返回`not_ready`和退出码2，不写完成标记；损坏或不一致返回失败。

只重建Word候选与页面预览：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_top3_finalize.py rebuild
```

默认复用phase2/launch.json中已由Codex工作区依赖工具定位的文档Python与渲染器，也可用`--document-python`和`--doc-renderer`明确指定。此命令不运行预测、pytest或全套诊断。分析控制器尚未释放锁时拒绝重建，避免同时写同一候选。

候选固定为工作目录中的phase2-report.docx及phase2-render页面，不替换正式Word。重建前标记旧候选失效；渲染前清除该任务目录中的page-*.png，避免旧页面混入新文档。完整结果指纹、候选哈希、每页图片哈希、页数及字体检查写入word_candidate.json。

发布已逐页检查的同一份候选：

```bash
PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_top3_finalize.py publish --review artifacts/module3_grounded_v1/phase2/visual_review.json
```

发布仅复制已经检查的候选，不临时重新生成另一份Word。上一版保存在phase2/delivery_history，再原子替换正式文件并记录publication.json。重复发布同一结果不会生成多份备份；中断后可按相同记录恢复。

## 证据复核与逐页检查

这两项由执行任务的Codex完成，不需要用户再确认。程序不能以“生成成功”代替实际检查，也不会自动填写通过记录。

正式结果完成后，先读取总体与逐类指标、GT阶段缺口、预测侧重复及其他错误，并查看固定案例。将中文结论、复核依据和verify给出的结果指纹写入phase2/evidence_assessment.json，最小内容为results_fingerprint、conclusion和basis。不能只把程序按最大GT缺口生成的建议当成唯一根因。没有这份记录时可生成明确标注为初步线索的草稿，但不能正式发布。

重建候选后，逐页打开全部PNG，核对文字、指标、图表、分页和中文显示。visual_review.json必须记录status为passed、candidate_sha256、results_fingerprint、page_sha256、完整reviewed_pages列表、results_reviewed为true，以及与证据复核一致的conclusion。只能在实际查看后填写。

候选、证据、结论或任一页面变化都会使旧记录失效。Word需要保持10.5pt、中文SimSun、英文Arial、正文首行两字符、单倍行距、不超过6页。程序检查OOXML及页面序列，视觉检查确认没有裁切、重叠、缺字或错误结论。预览沿用本任务的宋体字体回退配置，DOCX字体属性保留SimSun。

## 完成状态

只有核验完成、结论复核、逐页检查及正式文件发布都完成，第二阶段才标记completed/published。publication.json记录交付版本，诊断summary保持其原始分析快照，统一进度与诊断报告另追加正式发布和复核结论。工程交付完成不等于业务验收；本轮不启动优化实验、二级分类、test推理、云端租机或GitHub上传。

[第二阶段说明](module3_top3_diagnostics.md) · [当前主线](module3_status.md) · [交付核验入口](../scripts/module3_top3_finalize.py)
