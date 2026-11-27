"""Publish actual coarse-class results; incomplete runs cannot become final scores."""

import argparse
from datetime import datetime
from multimodal_ecommerce.grounded_reporting import backend_state
import json
from pathlib import Path
from multimodal_ecommerce.grounded_segmentation import dump, TOP_NAMES
from multimodal_ecommerce.segmentation import sha256_file


def publish_status(root, summary, pilot_metrics, diagnostic):
    """Keep one current index while retaining the previous development narrative."""
    path = Path("docs/module3_status.md")
    archive = Path("docs/archive/module3_status_pre_grounded_20261125.md")
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_text(path.read_text())
    lines = [
        "# 模块三当前进度与推进路线",
        "",
        f"更新：{datetime.now():%Y-%m-%d}。本页为本地状态；目标维护分支module3-dev，本轮未上传GitHub。",
        "",
        "## 统一开发主线",
        "",
        "官方v2数据与独立评测 → Mask R-CNN工程验证与历史实验 → 上级指导切换预训练GroundingDINO＋HQ-SAM → 先完成上装、下装、连衣裙三大类 → 同5000张验证图评测 → 再设计13类二级识别。",
        "",
        "已停止追加旧模型训练。数据契约、原始标注、评测算法和历史证据继续复用；旧模型仅为三大类公平对照推理。此前四图学习、211张双种子、1000张扩样和顺序实验均为历史路线，不能替代新链路的验收。",
        "",
        "## 当前已完成",
        "",
        "- 固定三大类与13类映射；同类多个实例保持独立，新预测二级标签为空。",
        "- 冻结5000张官方validation图，排除原106张开发图；共8192实例，覆盖13类。train和test不参与本轮。",
        "- GroundingDINO Tiny接HQ-SAM官方原生ViT-B；公开权重与源码逐项校验，CPU两线程，不训练。",
        "- 独立图片预测、原图坐标、无损压缩mask、逐图收据及断点恢复已实现；运行异常与正常无检测分开。",
        "- 原有74项核心回归通过；新增诊断测试见phase2测试收据，实际权重检查见native_check.json。",
        "",
    ]
    if pilot_metrics:
        lines += [
            f"30张小批检查：mask AP={pilot_metrics['mask_map']*100:.2f}%，AP50={pilot_metrics['mask_ap50']*100:.2f}%。仅用于接线和轮廓检查，不能代表5000张或完整validation结果。",
            "",
        ]
    if diagnostic:
        lines += [
            f"同30张GT框诊断：mean IoU={diagnostic['mean_iou']:.4f}，Dice={diagnostic['mean_dice']:.4f}。使用了真值框和类别，仅诊断分割模块，不计入端到端AP。",
            "",
        ]
    lines += ["## 正式运行", "", "|链路|已完成图像|推理状态|评测状态|", "|---|---:|---|---|"]
    for backend, label in [
        ("legacy", "历史模型三大类对照"),
        ("grounded", "GroundingDINO＋HQ-SAM"),
    ]:
        v = summary["models"][backend]
        r = v.get("run", {})
        count = r.get("processed_images", r.get("completed", 0))
        lines.append(f"|{label}|{count}/5000|{v['inference_status']}|{v['evaluation_status']}|")
    lines += [
        "",
        "同口径正式指标只在完整5000张评测后发布；当前成绩和运行进度以[实验报告](../artifacts/module3_grounded_v1/progress.md)及[运行状态](../artifacts/module3_grounded_v1/pipeline.json)为准。",
        "",
        "## 接下来的顺序",
        "",
        "先以5000张同口径结果建立三大类基线，再完成缓存分阶段诊断及106图检测与分割分离诊断，依据证据提出下一轮单因素优化建议；二级13类、局部语言定位、属性和问答继续排在三大类评审之后。",
        "",
        "test隔离；本轮没有全量训练、云端租机或GitHub上传。业务验收阈值尚未指定，工程完成与效果达标分别报告。",
        "",
        "[当前架构与逻辑](module3_architecture.md) · [运行说明](module3_grounded_baseline.md) · [历史进度完整快照](archive/module3_status_pre_grounded_20261125.md) · [Git交接](module3_git_handoff.md)",
    ]
    path.write_text("\n".join(lines) + "\n")


def main(root):
    manifest = json.loads(
        Path("data/module3_grounded_official_v1/manifest.json").read_text()
    )
    pilot = root / "grounded_pilot/run_summary.json"
    p = json.loads(pilot.read_text()) if pilot.exists() else None
    pm_path = root / "pilot_evaluation/metrics.json"
    pm = json.loads(pm_path.read_text()) if pm_path.exists() else None
    dg_path = root / "diagnostic_gt_boxes/summary.json"
    dg = json.loads(dg_path.read_text()) if dg_path.exists() else None
    comparisons = {
        backend: backend_state(root, backend, expected=5000)
        for backend in ["grounded", "legacy"]
    }
    completed = all(v["status"] == "completed" for v in comparisons.values())
    summary = dict(
        status="completed" if completed else "in_progress",
        models=comparisons,
        pilot=p,
        taxonomy=TOP_NAMES,
        formal_images=5000,
        source_distribution=manifest["distributions"]["formal"],
        test_used=False,
        training_performed=False,
        pilot_metrics=pm,
        gt_box_diagnostic=dg,
    )
    dump(root / "summary.json", summary)
    lines = [
        "# 模块三预训练分割与顶层分类基线",
        "",
        "统一主线：v2数据与评测 → Mask R-CNN历史学习/扩样/顺序实验 → 上级指导切换GroundingDINO＋HQ-SAM → 三大类与5000张评测。旧模型仅保留为对照，不再追加训练。",
        "",
        "本轮直接加载预训练权重，输出上装、下装、连衣裙三大类与独立实例轮廓。13类原始真值保留为二级分类数据；新模型不输出二级分类。正式5000张来自官方validation，排除原106张开发图；test未使用。",
        "",
        "## 数据与协议",
        "",
        f"正式5000张共{manifest['distributions']['formal']['objects']}个实例：上装3637、下装3157、连衣裙1398，含3065张多目标图。按冻结哈希顺序选图，不根据模型效果换图。",
        "",
        "检测采用IDEA-Research/grounding-dino-tiny，分割采用SysCV/sam-hq官方原生ViT-B实现与原始权重。均固定公开revision、发布LFS SHA-256和本地文件哈希；原生源码按Git blob逐文件校验。CPU FP32两线程；GroundingDINO和HQ-SAM使用官方处理器默认尺寸；检测阈值0.25、同类框NMS 0.5、上限20实例；跨类冲突保留。每框单mask，hq_token_only=False；AP使用检测分数，分割质量分数单独保存。",
        "",
        "采用现有项目内AP和流式评测；不是官方COCO完整协议。按属性分组是“含该属性值的图像组”，保留图内全部实例，组间可重叠；不宣称为该属性实例单独AP。旧模型同5000图重推并映射三大类后重算，原13类18.74%/32.31%不直接参与本次数值比较。",
        "",
    ]
    if p:
        lines += [
            "## 本机测速",
            "",
            f"30张清单当前完成{p['processed_images']}/{p['requested_images']}；状态{p['status']}。平均{p['mean_seconds']:.2f}秒/图，P95为{p['p95_seconds']:.2f}秒；单进程历史峰值RSS约{p['process_max_rss_bytes']/2**30:.2f}GiB。",
            f"按实测均值估算5000张新链路推理约{p['mean_seconds']*5000/3600:.1f}小时，另计评测与旧模型对照；这是估计，不是实际完成耗时。用户已接受较长本机运行，不自动租机或改变模型。",
            "",
        ]
    if pm:
        lines += [
            "## 小批链路检查",
            "",
            f"原生HQ-SAM的30张结果：AP={pm['mask_map']*100:.2f}%，AP50={pm['mask_ap50']*100:.2f}%，mean IoU={pm['mean_mask_iou']:.4f}、Dice={pm['mean_dice']:.4f}。共52个GT；这不是正式5000张结果。",
            "",
        ]
    if dg:
        lines += [
            f"GT框辅助诊断：同30图、52实例，mean IoU={dg['mean_iou']:.4f}、Dice={dg['mean_dice']:.4f}；输入真值框和类别，仅用于分割质量诊断，不是端到端AP。",
            "",
        ]
    lines += ["## 当前执行进度", ""]
    for name, value in comparisons.items():
        r = value.get("run", {})
        lines.append(
            f"- {name}：{r.get('processed_images',r.get('completed',0))}/{r.get('requested_images',r.get('requested',5000))}；推理{value['inference_status']}，评测{value['evaluation_status']}。"
        )
    if completed:
        lines += [
            "",
            "## 同口径正式结果",
            "",
            "|模型|mask AP|AP50|mean IoU|Dice|框召回@0.5|",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, value in comparisons.items():
            m = value["metrics"]
            lines.append(
                f"|{name}|{m['mask_map']*100:.2f}%|{m['mask_ap50']*100:.2f}%|{m['mean_mask_iou']:.4f}|{m['mean_dice']:.4f}|{m['box_recall_50']:.4f}|"
            )
        lines += ["", "|类别|新链路AP50|旧模型AP50|", "|---|---:|---:|"]
        for c, label in TOP_NAMES.items():
            lines.append(
                f"|{label}|{comparisons['grounded']['metrics']['per_class'][str(c)]['ap50']*100:.2f}%|{comparisons['legacy']['metrics']['per_class'][str(c)]['ap50']*100:.2f}%|"
            )
        new = comparisons["grounded"]["metrics"]
        old = comparisons["legacy"]["metrics"]
        delta = dict(
            ap=new["mask_map"] - old["mask_map"],
            ap50=new["mask_ap50"] - old["mask_ap50"],
        )
        dump(
            root / "comparison.json",
            dict(
                status="completed",
                same_images=5000,
                same_top_categories=3,
                delta=delta,
                old_13_class_numbers_reused=False,
                engineering_complete=True,
                overall_metrics_improved=all(v >= 0 for v in delta.values()),
                business_acceptance_threshold="not_specified",
                test_used=False,
            ),
        )
        lines += [
            "",
            f"AP变化{delta['ap']*100:+.2f}个百分点，AP50变化{delta['ap50']*100:+.2f}个百分点。工程完成与效果改善分开记录；新方案未超过对照时不自动退回旧训练路线，而按检测漏框、类别错分、轮廓偏移继续诊断。",
            "",
            "[新链路案例](grounded_evaluation/cases.html) · [旧模型案例](legacy_evaluation/cases.html) · [对照收据](comparison.json)",
        ]
    else:
        lines += [
            "",
            "5000张正式评测尚未全部完成，不提供或推算正式AP，不将小批测速成绩冒充大样本结果。",
        ]
    lines += [
        "",
        "## 交付与后续",
        "",
        "原始数据、已有AP算法与历史实验不变。预测只接收图片和固定文本；GT由独立评测侧读取。轮廓无损位压缩保存；每图预测文件与提交收据分开，恢复时核对代码、配置、数据及权重身份。运行错误记录后重试，不能当作空预测；无候选框是正常空预测并计入漏检。",
        "",
        "顶层结果评审后再制定13类二级识别方案；本轮不增加微调、语言局部定位、属性识别或问答。已完成单图链路与测试不代表完整验证集或业务验收。",
        "",
        "[新链路指标](grounded_evaluation/metrics.json) · [图像级分组](grounded_evaluation/groups.json) · [GT框诊断](diagnostic_gt_boxes/summary.json) · [配置](../../configs/module3_grounded_v1.json)",
    ]
    (root / "progress.md").write_text("\n".join(lines) + "\n")
    publish_status(root, summary, pm, dg)
    paths = [root / "summary.json", root / "progress.md", root / "environment.json"]
    for backend in ["grounded", "legacy"]:
        paths += [
            root / (backend + "_formal") / name
            for name in ["protocol.json", "run_summary.json"]
        ]
        paths += [
            root / (backend + "_evaluation") / name
            for name in ["metrics.json", "confusion.json", "groups.json"]
        ]
    dump(
        root / "artifact_manifest.json",
        dict(
            status=summary["status"],
            files={str(path): sha256_file(path) for path in paths if path.exists()},
            prediction_integrity="Each NPZ has a SHA-256 committed in its per-image JSON receipt",
            data_manifest_sha256=sha256_file(
                Path("data/module3_grounded_official_v1/manifest.json")
            ),
            training_performed=False,
            test_used=False,
            github_uploaded=False,
        ),
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
