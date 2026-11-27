"""Independent evaluation and status reporting for the adopted 5000-image release."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from multimodal_ecommerce.grounded_segmentation import (
    digest,
    dump,
    gt_arrays,
    iter_rows,
    load_prediction,
    mapped_row,
    resume_record,
)
from multimodal_ecommerce.regression_metrics import evaluate_curves, prediction_errors
from multimodal_ecommerce.segmentation_release import read_json


def base_scores(row: dict) -> dict:
    """Recover unmodified H1 scores with the same HQ-only geometry and categories.

    Args:
        row: Compact adopted prediction and independent evaluation overlaps.

    Returns:
        Copied row with original detector scores.
    """
    return dict(row, scores=row["original_scores"])


def supporting(rows: list) -> dict:
    """Compute original class-aware IoU/Dice/box summaries from compact overlaps.

    Args:
        rows: Image-level evaluator records.

    Returns:
        Overall and class-specific geometry summaries.
    """
    from module3_grounded import same_class_matches

    values: dict[str, dict[str, list]] = defaultdict(
        lambda: dict(mask=[], box=[], covered=[])
    )
    for row in rows:
        gt = np.asarray(row["gt_labels"], int)
        labels = np.asarray(row["labels"], int)
        scores = np.asarray(row["scores"], float)
        for kind, key in (("mask", "mask_ious"), ("box", "box_ious")):
            overlaps = np.asarray(row[key], float).reshape(len(labels), len(gt))
            matches = same_class_matches(
                dict(gt_labels=gt, labels=labels, scores=scores, overlaps=overlaps)
            )
            for c, v in zip(gt, matches):
                values[str(c)][kind].append(float(v))
            if kind == "box":
                for k, c in enumerate(gt):
                    values[str(c)]["covered"].append(
                        bool(np.any(overlaps[labels == c, k] >= 0.5))
                    )
    per_class = {}
    for category, v in values.items():
        mask = np.asarray(v["mask"])
        per_class[category] = dict(
            ground_truth=len(mask),
            mask_iou=float(mask.mean()),
            dice=float(np.mean(2 * mask / (1 + mask))),
            bbox_iou=float(np.mean(v["box"])),
            box_recall50=float(np.mean(v["covered"])),
        )
    masks = np.asarray([v for c in values.values() for v in c["mask"]])
    return dict(
        per_class=per_class,
        mask_iou=float(masks.mean()),
        dice=float(np.mean(2 * masks / (1 + masks))),
        bbox_iou=float(np.mean([v for c in values.values() for v in c["box"]])),
        matching="class-aware score-ordered one-to-one IoU>=0.5; unmatched GT=0",
    )


def evaluate_application(root: Path, spec: dict) -> None:
    """Evaluate fixed predictions; annotations are read only on this side.

    Args:
        root: New application artifact directory.
        spec: Verified application identity.
    """
    from module3_class_regression import _groups, _mask_overlaps
    from module3_grounded import bbox_overlaps
    from multimodal_ecommerce.grounded_scoring_report import _draw
    from multimodal_ecommerce.instance_confusion import InstanceConfusion

    identity = digest(spec)
    compact = []
    receipts = []
    rows = sorted(iter_rows(root / "formal.jsonl"), key=lambda r: r["image_id"])
    if len(rows) != 5000:
        raise ValueError("Full historical list required")
    selected: list[str] = []
    for i, row in enumerate(rows):
        receipt = resume_record(root / "predictions", row, identity)
        if receipt is None:
            raise ValueError("Missing completed adopted prediction")
        stem = row["image_id"].replace("/", "_")
        target = root / "overlaps" / (stem + ".json")
        if target.exists():
            cache = read_json(target)
            if (
                cache["identity"] != identity
                or cache["prediction_sha256"] != receipt["prediction_sha256"]
                or cache["content_sha256"] != digest(cache["data"])
            ):
                raise ValueError("Overlap cache changed")
            data = cache["data"]
        else:
            pred = load_prediction(root / "predictions" / (stem + ".npz"))
            if pred["mask_mode_code"].item() != 1:
                raise ValueError("HQ-only masks required")
            labels, masks, boxes = gt_arrays(mapped_row(row))
            if not np.array_equal(
                pred["scores"][pred["labels"] == 3],
                pred["original_detection_scores"][pred["labels"] == 3],
            ):
                raise ValueError("Dress scores changed")
            data = dict(
                image_id=row["image_id"],
                gt_labels=labels.tolist(),
                labels=pred["labels"].tolist(),
                scores=pred["scores"].tolist(),
                original_scores=pred["original_detection_scores"].tolist(),
                mask_ious=_mask_overlaps(pred["masks"], masks).tolist(),
                box_ious=bbox_overlaps(pred["boxes"], boxes).tolist(),
                groups=_groups(row),
            )
            dump(
                target,
                dict(
                    identity=identity,
                    prediction_sha256=receipt["prediction_sha256"],
                    data=data,
                    content_sha256=digest(data),
                ),
            )
        compact.append(data)
        receipts.append(receipt)
        if len(selected) < 6:
            pred = load_prediction(root / "predictions" / (stem + ".npz"))
            original = dict(pred, scores=pred["original_detection_scores"])
            _draw(
                row,
                [("H1 HQ-only", original), ("Main H1 + score heads", pred)],
                root / "cases" / (stem + ".png"),
            )
            selected.append(row["image_id"])
        if (i + 1) % 250 == 0:
            dump(
                root / "state.json",
                dict(
                    status="running",
                    stage="evaluation",
                    completed=i + 1,
                    requested=5000,
                    current_adopted="H1_AP50",
                ),
            )
            print("EVALUATED", i + 1, "/ 5000", flush=True)
    before = [base_scores(r) for r in compact]
    metrics = dict(
        H1=evaluate_curves(before, "mask_ious"),
        H1_AP50=evaluate_curves(compact, "mask_ious"),
    )
    for category in ("1", "2", "3"):
        if (
            category == "3"
            and metrics["H1"]["per_class"][category]
            != metrics["H1_AP50"]["per_class"][category]
        ):
            raise ValueError("Dress metric drift")
    for name in ("legacy", "grounded"):
        metrics[name] = read_json(
            Path(spec["config"]["historical_analysis"]) / (name + "_analysis.json")
        )["mask_ious"]
        if {c: v["ground_truth"] for c, v in metrics[name]["per_class"].items()} != {
            c: v["ground_truth"] for c, v in metrics["H1"]["per_class"].items()
        }:
            raise ValueError("Historical evaluation GT counts differ")
    dump(root / "compact.json", compact)
    dump(root / "metrics.json", metrics)
    dump(
        root / "supporting_metrics.json",
        dict(H1=supporting(before), H1_AP50=supporting(compact)),
    )
    dump(
        root / "ranking_diagnostics.json",
        dict(H1=prediction_errors(before), H1_AP50=prediction_errors(compact)),
    )
    confusion = {}
    for name, records in (("H1", before), ("H1_AP50", compact)):
        accumulator = InstanceConfusion(classes=3)
        for row in records:
            overlaps = np.asarray(row["mask_ious"]).reshape(
                len(row["labels"]), len(row["gt_labels"])
            )
            accumulator.update(row["gt_labels"], row["labels"], row["scores"], overlaps)
        confusion[name] = accumulator.compute()
    dump(root / "confusion.json", confusion)
    groups = defaultdict(list)
    for i, row in enumerate(compact):
        for group in row["groups"]:
            groups[group].append(i)
    dump(
        root / "groups.json",
        {
            g: dict(
                images=len(ids),
                H1=evaluate_curves([before[i] for i in ids], "mask_ious"),
                H1_AP50=evaluate_curves([compact[i] for i in ids], "mask_ious"),
            )
            for g, ids in groups.items()
        },
    )
    dump(
        root / "cases/selection.json",
        dict(
            rule="first six lexicographic historical image IDs, independent of scores or outcomes",
            image_ids=selected,
        ),
    )
    dump(
        root / "run_receipt.json",
        dict(
            images=5000,
            gt=sum(v["ground_truth"] for v in metrics["H1"]["per_class"].values()),
            detector_reused=True,
            segmentation_mode="hq_only",
            training_repeated=False,
            confirmation_images=0,
            test_used=False,
            inference_gt_inputs=False,
            process_seconds_sum=sum(
                r["timing"]["application_seconds"] for r in receipts
            ),
            timing_scope="cached detection plus HQ-only and score application; concurrent worker times summed, not wall time",
            max_worker_rss_bytes=max(r["process_max_rss_bytes"] for r in receipts),
            predictions={r["image_id"]: r["prediction_sha256"] for r in receipts},
        ),
    )


def write_report(root: Path) -> None:
    """Report adoption separately from the observed completeness of 5000 processing.

    Args:
        root: New application artifact directory.
    """
    state = (
        read_json(root / "state.json")
        if (root / "state.json").exists()
        else dict(status="prepared", stage="prepared", completed=0)
    )
    lines = [
        "# 模块三主线：HQ-only＋上装/下装评分头，5000图更新",
        "",
        f"状态：`{state['status']}`；阶段：`{state.get('stage', 'unknown')}`；已完成：{state.get('completed', 0)}/5000。",
        "",
        "用户已明确要求直接采用本轮方法并应用于历史5000图，跳过保留1000图确认。主推理默认配置已升级为`configs/module3_selected_v2.json`。原500图实验的未自动采用记录保持原样，当前采用依据另行记录。",
        "",
        "复用原5000图检测框、类别和短语分数，真实重算原生HQ-only mask，再应用固定种子42的上装/下装MLP16评分头；原B0融合mask不被标为HQ-only。四进程、每进程CPU两线程，模型权重和混合比例不变，不重新训练。",
        "",
        "这5000图为已知诊断集，不是独立确认集。原B0、旧模型、原Word与原实验结果保留；保留1000图和test未使用。",
    ]
    path = root / "metrics.json"
    if path.exists():
        metrics = read_json(path)
        lines += ["", "## 同一5000图总体指标", "", "|方案|AP|AP50|", "|---|---:|---:|"]
        for key, name in (
            ("legacy", "历史Mask R-CNN"),
            ("grounded", "历史B0融合"),
            ("H1", "同图HQ-only原评分"),
            ("H1_AP50", "当前主线HQ-only＋评分头"),
        ):
            m = metrics[key]
            lines.append(f"|{name}|{m['mean_ap']:.2%}|{m['ap50']:.2%}|")
        lines += [
            "",
            "## 分类别结果",
            "",
            "|类别|指标|历史B0|HQ-only原评分|当前主线|评分增幅（百分点）|",
            "|---|---|---:|---:|---:|---:|",
        ]
        with (root / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ["category", "metric", "legacy", "B0", "H1", "H1_AP50", "head_delta"]
            )
            for c, name in (("1", "上装"), ("2", "下装"), ("3", "连衣裙")):
                for key in ("ap", "ap50", "ap75"):
                    b, h, a = [
                        metrics[k]["per_class"][c][key]
                        for k in ("grounded", "H1", "H1_AP50")
                    ]
                    lines.append(
                        f"|{name}|{key}|{b:.2%}|{h:.2%}|{a:.2%}|{(a-h)*100:+.4f}|"
                    )
                    writer.writerow(
                        [c, key, metrics["legacy"]["per_class"][c][key], b, h, a, a - h]
                    )
        lines += [
            "",
            "连衣裙保持同图H1的分数与指标；相对历史B0的变化来自HQ-only轮廓模式。评分头只改变上装/下装候选的排序，不补回漏检、不直接修正类别。IoU/Dice、框指标、属性分组、排序诊断与固定案例分别保存在对应JSON及`cases/`。",
            "",
            "同5000图的实际变化以此表为准，不把500图增幅复制为5000图成绩。用户直接采用不等于独立确认通过。",
        ]
    lines += [
        "",
        "[运行状态](state.json) · [冻结协议](protocol.json) · [统一进度](../../docs/module3_status.md)",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
