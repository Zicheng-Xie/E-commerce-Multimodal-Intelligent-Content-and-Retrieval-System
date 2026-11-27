"""Diagnose cached end-to-end predictions, or run isolated GT-box diagnostics."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import inspect
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from multimodal_ecommerce.grounded_segmentation import (
    TOP_NAMES,
    GroundedPredictor,
    digest,
    dump,
    gt_arrays,
    iter_rows,
    load_prediction,
    mapped_row,
    resume_record,
    run_identity,
    save_prediction,
    verify_input,
)
from multimodal_ecommerce.grounded_diagnostics import (
    classify_stages,
    require_end_to_end,
)
from multimodal_ecommerce.instance_accumulator import InstanceAccumulator
from multimodal_ecommerce.segmentation import sha256_file
from module3_grounded import bbox_overlaps


def draw_case(raw, prediction, path, reasons):
    row = mapped_row(raw)
    gtlabels, gtmasks, gtboxes = gt_arrays(row)
    with Image.open(row["image_path"]) as im:
        base = im.convert("RGB")
    canvas = Image.new("RGB", (1260, 490), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=13)
    colors = {1: (55, 120, 190), 2: (65, 155, 90), 3: (170, 95, 170)}
    names = {1: "upper", 2: "lower", 3: "dress"}
    panels = [
        ("Image", [], [], []),
        ("GT", gtmasks, gtboxes, gtlabels),
        ("Prediction", prediction["masks"], prediction["boxes"], prediction["labels"]),
    ]
    for index, (title, masks, boxes, labels) in enumerate(panels):
        panel = base.copy()
        for mask, label in zip(masks, labels):
            panel.paste(
                Image.new("RGB", base.size, colors[int(label)]),
                mask=Image.fromarray(mask.astype("uint8") * 85),
            )
        resized = ImageOps.contain(panel, (400, 400))
        x, y = index * 420 + 10, 30
        canvas.paste(resized, (x, y))
        draw.text((x, 7), title, fill="black", font=font)
        sx, sy = resized.width / base.width, resized.height / base.height
        for j, (box, label) in enumerate(zip(boxes, labels)):
            rect = [x + box[0] * sx, y + box[1] * sy, x + box[2] * sx, y + box[3] * sy]
            draw.rectangle(rect, outline=colors[int(label)], width=2)
            text = f"{j}: {names[int(label)]}"
            if index == 2:
                text += f" {prediction['scores'][j]:.3f}"
            draw.text(
                (rect[0], max(30, rect[1] - 14)),
                text,
                fill="black",
                stroke_width=1,
                stroke_fill="white",
                font=font,
            )
    draw.text((10, 443), row["image_id"], fill="black", font=font)
    draw.text(
        (10, 464), "Events: " + ", ".join(sorted(reasons)), fill="black", font=font
    )
    canvas.save(path)


def bind_output(output, protocol):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("Diagnostic output belongs to a different protocol")
    dump(path, protocol)


def cached(args):
    rows = sorted(iter_rows(args.manifest), key=lambda row: row["image_id"])
    protocol = json.loads((args.predictions / "protocol.json").read_text())
    require_end_to_end(protocol)
    if protocol["identity"]["subset_sha256"] != sha256_file(args.manifest):
        raise ValueError("Prediction manifest mismatch")
    summary = json.loads((args.predictions / "run_summary.json").read_text())
    if (
        summary["status"] != "completed"
        or summary["processed_images"] != len(rows)
        or summary["requested_images"] != len(rows)
    ):
        raise ValueError("Full requested prediction set must complete first")
    bind_output(
        args.output,
        dict(
            purpose="cached_stage_diagnostics",
            diagnostic_source_sha256=sha256_file(Path(__file__)),
            algorithm_source_sha256=sha256_file(Path(inspect.getfile(classify_stages))),
            manifest_sha256=sha256_file(args.manifest),
            prediction_identity_sha256=protocol["identity_sha256"],
            threshold=0.5,
            case_selection="first 6 image IDs per reason",
            test_used=False,
        ),
    )
    accumulator = InstanceAccumulator()
    counts = Counter()
    predcounts = Counter()
    perclass = defaultdict(Counter)
    selection = defaultdict(list)
    prediction_hashes = {}
    visuals = args.output / "visuals"
    visuals.mkdir(exist_ok=True)
    started = time.time()
    temporary = args.output / "objects.jsonl.tmp"
    with temporary.open("w", encoding="utf-8") as stream:
        for index, raw in enumerate(rows):
            verify_input(raw)
            receipt = resume_record(
                args.predictions / "predictions", raw, protocol["identity_sha256"]
            )
            if receipt is None:
                raise ValueError("Missing committed prediction")
            stem = raw["image_id"].replace("/", "_")
            pred = load_prediction(args.predictions / "predictions" / (stem + ".npz"))
            row = mapped_row(raw)
            labels, masks, boxes = gt_arrays(row)
            accumulator.update(
                dict(
                    gt_labels=labels,
                    gt_masks=masks,
                    labels=pred["labels"],
                    masks=pred["masks"],
                    scores=pred["scores"],
                )
            )
            events = classify_stages(
                labels,
                pred["labels"],
                pred["scores"],
                bbox_overlaps(pred["boxes"], boxes),
                accumulator.images[-1]["overlaps"],
            )
            counts.update(events["gt_counts"])
            predcounts.update(events["prediction_counts"])
            prediction_hashes[raw["image_id"]] = receipt["prediction_sha256"]
            for event in events["targets"]:
                obj = raw["objects"][event["target"]]
                event.update(
                    leaf_category_id=obj["category_id"],
                    source=obj.get("source", raw.get("source")),
                    attributes={
                        key: obj.get(key)
                        for key in ["occlusion", "viewpoint", "scale", "zoom_in"]
                    },
                )
                perclass[event["category_id"]][event["reason"]] += 1
            stream.write(
                json.dumps(dict(image_id=raw["image_id"], **events), ensure_ascii=False)
                + "\n"
            )
            reasons = {e["reason"] for e in events["targets"] + events["predictions"]}
            need = [reason for reason in sorted(reasons) if len(selection[reason]) < 6]
            if need:
                draw_case(raw, pred, visuals / (stem + ".png"), reasons)
                for reason in need:
                    selection[reason].append(
                        dict(image_id=raw["image_id"], image="visuals/" + stem + ".png")
                    )
            if (index + 1) % 250 == 0:
                print("CACHED_DIAG", index + 1, "/", len(rows), flush=True)
    temporary.replace(args.output / "objects.jsonl")
    metrics = accumulator.compute()
    if args.reference:
        reference = json.loads(args.reference.read_text())
        for key in ["mask_map", "mask_ap50"]:
            if abs(metrics[key] - reference[key]) > 1e-12:
                raise ValueError("Cached AP changed: " + key)
        for c in metrics["per_class"]:
            for key in ["ap", "ap50", "ground_truth"]:
                if (
                    abs(metrics["per_class"][c][key] - reference["per_class"][c][key])
                    > 1e-12
                ):
                    raise ValueError("Per-class AP changed")
    failures = {k: v for k, v in counts.items() if k != "covered"}
    ranked = sorted(failures.items(), key=lambda item: (-item[1], item[0]))
    result = dict(
        status="completed",
        images=len(rows),
        objects=sum(counts.values()),
        gt_counts=dict(counts),
        prediction_counts=dict(predcounts),
        per_class={str(k): dict(v) for k, v in perclass.items()},
        metrics_recomputed=metrics,
        reference_ap_unchanged=bool(args.reference),
        gt_coverage_is_not_one_to_one_ap=True,
        primary_stage=ranked[0][0] if ranked and ranked[0][1] else "none",
        ranked_gt_failures=ranked,
        seconds=time.time() - started,
        test_used=False,
    )
    dump(args.output / "prediction_hashes.json", prediction_hashes)
    dump(args.output / "summary.json", result)
    dump(args.output / "case_selection.json", selection)
    with (args.output / "per_class.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        keys = ["box_not_covered", "class_confusion", "mask_below_threshold", "covered"]
        writer = csv.writer(file)
        writer.writerow(["category_id", "category_name", *keys])
        for c in TOP_NAMES:
            writer.writerow([c, TOP_NAMES[c], *[perclass[c][key] for key in keys]])
    lines = [
        '<!doctype html><meta charset="utf-8"><title>Top3 stage diagnostics</title><h1>固定分阶段案例</h1><p>每个原因按图像ID取前6张；覆盖统计不是AP，额外预测不全部等于背景误检。</p>'
    ]
    for reason, items in sorted(selection.items()):
        lines.append("<h2>" + reason + "</h2>")
        for item in items:
            lines.append(
                f'<p>{item["image_id"]}</p><img src="{item["image"]}" style="max-width:100%">'
            )
    (args.output / "cases.html").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)


def oracle(args):
    cfg = json.loads(args.config.read_text())
    identity = run_identity(cfg, args.manifest, "grounded")
    rows = sorted(iter_rows(args.manifest), key=lambda row: row["image_id"])
    if any(row["split"] != "validation" for row in rows):
        raise ValueError("Oracle uses official validation development only")
    protocol = dict(
        identity=identity,
        diagnostic_source_sha256=sha256_file(Path(__file__)),
        purpose="gt_box_diagnostic",
        gt_boxes_used=True,
        gt_classes_used=True,
        not_end_to_end=True,
    )
    key = digest(protocol)
    protocol["identity_sha256"] = key
    bind_output(args.output, protocol)
    outputs = args.output / "predictions"
    outputs.mkdir(exist_ok=True)
    existing = {}
    pending = []
    for row in rows:
        verify_input(row)
        r = resume_record(outputs, row, key)
        if r:
            existing[row["image_id"]] = r
        else:
            pending.append(row)
    model = GroundedPredictor(cfg) if pending else None
    for index, raw in enumerate(pending):
        row = mapped_row(raw)
        labels, gt, boxes = gt_arrays(row)
        with Image.open(row["image_path"]) as im:
            image = im.convert("RGB")
        masks, quality, seconds = model.segment(image, boxes)
        values = []
        for i, (a, b) in enumerate(zip(masks, gt)):
            union = np.logical_or(a, b).sum()
            iou = float(np.logical_and(a, b).sum() / union) if union else 0.0
            values.append(
                dict(
                    target=i,
                    category_id=int(labels[i]),
                    iou=iou,
                    dice=2 * iou / (1 + iou),
                )
            )
        path = outputs / (row["image_id"].replace("/", "_") + ".npz")
        save_prediction(
            path,
            dict(
                labels=labels,
                boxes=boxes,
                scores=np.ones(len(labels)),
                masks=masks,
                sam_quality=quality,
            ),
            (row["height"], row["width"]),
        )
        receipt = dict(
            image_id=row["image_id"],
            identity_sha256=key,
            image_sha256=row["image_sha256"],
            annotation_sha256=row["annotation_sha256"],
            prediction_sha256=sha256_file(path),
            object_metrics=values,
            segmentation_seconds=seconds,
            gt_boxes_used=True,
            gt_classes_used=True,
        )
        dump(path.with_suffix(".json"), receipt)
        existing[row["image_id"]] = receipt
        dump(
            args.output / "progress.json",
            dict(status="running", completed=len(existing), requested=len(rows)),
        )
        if index % 10 == 0:
            print("ORACLE", len(existing), "/", len(rows), flush=True)
    values = [
        obj for row in rows for obj in existing[row["image_id"]]["object_metrics"]
    ]
    result = dict(
        status="completed",
        images=len(rows),
        objects=len(values),
        mean_iou=float(np.mean([v["iou"] for v in values])),
        mean_dice=float(np.mean([v["dice"] for v in values])),
        per_class={},
        gt_boxes_used=True,
        gt_classes_used=True,
        not_end_to_end=True,
        manifest_sha256=sha256_file(args.manifest),
        segmentation_seconds=sum(r["segmentation_seconds"] for r in existing.values()),
    )
    for c in TOP_NAMES:
        subset = [v for v in values if v["category_id"] == c]
        result["per_class"][str(c)] = dict(
            objects=len(subset),
            mean_iou=float(np.mean([v["iou"] for v in subset])) if subset else None,
        )
    # Deliberately no run_summary.json: this format is not an AP input.
    dump(args.output / "diagnostic_summary.json", result)
    dump(
        args.output / "progress.json",
        dict(status="completed", completed=len(existing), requested=len(rows)),
    )
    print(json.dumps(result, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("cached")
    c.add_argument("--predictions", type=Path, required=True)
    c.add_argument("--reference", type=Path)
    o = sub.add_parser("oracle")
    o.add_argument(
        "--config", type=Path, default=Path("configs/module3_grounded_v1.json")
    )
    for parser in [c, o]:
        parser.add_argument("--manifest", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    {"cached": cached, "oracle": oracle}[args.command](args)


if __name__ == "__main__":
    main()
