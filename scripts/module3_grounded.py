"""Prepare, predict and score the module3 GroundingDINO + HQ-SAM baseline."""

import argparse
import json
import time
import resource
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from multimodal_ecommerce.grounded_segmentation import (
    TOP_NAMES,
    LEAF_TO_TOP,
    ALIASES,
    PROMPT,
    digest,
    dump,
    iter_rows,
    mapped_row,
    select_validation,
    dataset_distribution,
    gt_arrays,
    save_prediction,
    load_prediction,
    GroundedPredictor,
    LegacyPredictor,
    run_identity,
    resume_record,
    verify_input,
)
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.instance_accumulator import InstanceAccumulator
from multimodal_ecommerce.instance_confusion import InstanceConfusion


def prepare(args):
    root = args.output
    if root.exists():
        raise ValueError("Do not overwrite an existing data release")
    original = json.loads(
        Path("artifacts/module3_learning_v1/subsets.json").read_text()
    )["validation"]
    excluded = {r["image_id"] for r in original}
    rows = select_validation(iter_rows(args.data / "validation.jsonl"), excluded)
    root.mkdir(parents=True)
    sets = dict(formal=rows, development=original, pilot=original[:30])
    files = {}
    for name, selected in sets.items():
        p = root / (name + ".jsonl")
        with p.open("w") as f:
            for row in selected:
                verify_input(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        files[p.name] = sha256_file(p)
    dump(
        root / "taxonomy.json",
        dict(
            top_names=TOP_NAMES,
            leaf_to_top=LEAF_TO_TOP,
            aliases=ALIASES,
            prompt=PROMPT,
            leaf_prediction="not_implemented",
        ),
    )
    dump(
        root / "manifest.json",
        dict(
            schema_version=1,
            selection="sha256(module3-grounded-v1:+image_id), then image_id",
            files=files,
            official_manifest_sha256=sha256_file(args.data / "manifest.json"),
            excluded_development_ids=sorted(excluded),
            distributions={k: dataset_distribution(v) for k, v in sets.items()},
            test_used=False,
        ),
    )
    print("PREPARED", len(rows), flush=True)


def configured(args):
    cfg = json.loads(args.config.read_text())
    if cfg["device"] != "cpu" or cfg["threads"] != 2:
        raise ValueError("Frozen protocol requires CPU two threads")
    if cfg["hq_token_only"] or cfg["multimask_output"]:
        raise ValueError("Frozen HQ-SAM mode changed")
    if cfg["text_threshold"] != cfg["box_threshold"]:
        raise ValueError(
            "This alias-max protocol requires equal text and box thresholds"
        )
    return cfg


def predict(args):
    cfg = configured(args)
    rows = list(iter_rows(args.manifest))
    if args.limit:
        rows = rows[: args.limit]
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    identity = run_identity(cfg, args.manifest, args.backend)
    key = digest(identity)
    protocol = folder / "protocol.json"
    if protocol.exists():
        if json.loads(protocol.read_text())["identity"] != identity:
            raise ValueError("Output directory belongs to another protocol")
    else:
        dump(
            protocol,
            dict(
                identity=identity,
                identity_sha256=key,
                prompt=PROMPT,
                top_names=TOP_NAMES,
                created_unix=time.time(),
                test_used=False,
            ),
        )
    outputs = folder / "predictions"
    outputs.mkdir(exist_ok=True)
    pending = []
    records = []
    for row in rows:
        if row["split"] != "validation":
            raise ValueError("Only official validation allowed here")
        verify_input(row)
        record = resume_record(outputs, row, key)
        if record is None:
            pending.append(row)
        else:
            records.append(record)
    backend = None
    started = time.time()
    errors = []
    if pending:
        backend = (
            GroundedPredictor(cfg)
            if args.backend == "grounded"
            else LegacyPredictor(cfg)
        )
    for index, row in enumerate(pending):
        success = False
        for attempt in range(1, 3):
            try:
                pred, timing = backend.predict(row["image_path"])
                path = outputs / (row["image_id"].replace("/", "_") + ".npz")
                save_prediction(path, pred, (row["height"], row["width"]))
                receipt = dict(
                    image_id=row["image_id"],
                    identity_sha256=key,
                    image_sha256=row["image_sha256"],
                    annotation_sha256=row["annotation_sha256"],
                    prediction_sha256=sha256_file(path),
                    predictions=len(pred["labels"]),
                    timing=timing,
                    process_max_rss_bytes=resource.getrusage(
                        resource.RUSAGE_SELF
                    ).ru_maxrss,
                    leaf_prediction=(
                        "unavailable"
                        if args.backend == "grounded"
                        else "historical_only"
                    ),
                    category_level="top",
                    instances=[
                        dict(
                            top_category_id=int(c),
                            leaf_category_id=(
                                None
                                if args.backend == "grounded"
                                else int(pred["leaf_category_ids"][j])
                            ),
                            bbox_xyxy=pred["boxes"][j].tolist(),
                            detection_score=float(pred["scores"][j]),
                            sam_quality=(
                                float(pred["sam_quality"][j])
                                if "sam_quality" in pred
                                else None
                            ),
                        )
                        for j, c in enumerate(pred["labels"])
                    ],
                )
                dump(path.with_suffix(".json"), receipt)
                records.append(receipt)
                success = True
                break
            except Exception as exc:
                event = dict(
                    image_id=row["image_id"],
                    attempt=attempt,
                    error_type=type(exc).__name__,
                    error=str(exc),
                )
                with (folder / "errors.jsonl").open("a") as f:
                    f.write(json.dumps(event) + "\n")
                print("IMAGE_ERROR", json.dumps(event), flush=True)
        if not success:
            errors.append(row["image_id"])
        progress = dict(
            status="running",
            requested=len(rows),
            completed=len(records),
            failed=errors,
            elapsed_this_attempt=time.time() - started,
            last_image_id=row["image_id"],
        )
        dump(folder / "progress.json", progress)
        if (index + 1) % 10 == 0 or index == 0:
            print(
                "PROGRESS",
                args.backend,
                len(records),
                "/",
                len(rows),
                row["image_id"],
                timing["total_seconds"] if success else "failed",
                flush=True,
            )
    times = [r["timing"]["total_seconds"] for r in records]
    summary = dict(
        status=(
            "completed" if len(records) == len(rows) and not errors else "incomplete"
        ),
        backend=args.backend,
        requested_images=len(rows),
        processed_images=len(records),
        failed_images=errors,
        seconds_sum=sum(times),
        mean_seconds=float(np.mean(times)) if times else None,
        p95_seconds=float(np.percentile(times, 95)) if times else None,
        process_max_rss_bytes=max(
            (r["process_max_rss_bytes"] for r in records), default=None
        ),
        elapsed_this_attempt=time.time() - started,
        test_used=False,
        identity_sha256=key,
    )
    for name in ["detection_seconds", "segmentation_seconds"]:
        values = [r["timing"][name] for r in records if r["timing"][name] is not None]
        summary["mean_" + name] = float(np.mean(values)) if values else None
    dump(folder / "run_summary.json", summary)
    dump(folder / "progress.json", summary)
    print("FINISHED", json.dumps(summary), flush=True)
    if summary["status"] != "completed":
        raise RuntimeError("Prediction incomplete; see per-image errors")


def bbox_overlaps(boxes, gt):
    if not len(boxes) or not len(gt):
        return np.zeros((len(boxes), len(gt)), dtype=np.float32)
    a = np.maximum(boxes[:, None, :2], gt[None, :, :2])
    b = np.minimum(boxes[:, None, 2:], gt[None, :, 2:])
    inter = np.maximum(b - a, 0).prod(-1)
    areas = (boxes[:, 2:] - boxes[:, :2]).prod(-1)
    target = (gt[:, 2:] - gt[:, :2]).prod(-1)
    return inter / (areas[:, None] + target[None, :] - inter + 1e-12)


def same_class_matches(compact):
    used = set()
    ious = np.zeros(len(compact["gt_labels"]))
    for j in np.argsort(-compact["scores"], kind="stable"):
        candidates = [
            k
            for k, c in enumerate(compact["gt_labels"])
            if c == compact["labels"][j] and k not in used
        ]
        if not candidates:
            continue
        best = max(candidates, key=lambda k: compact["overlaps"][j, k])
        v = compact["overlaps"][j, best]
        if v >= 0.5:
            used.add(best)
            ious[best] = v
    return ious


def visual(row, pred, path):
    base = Image.open(row["image_path"]).convert("RGB")
    gt = gt_arrays(row)
    panels = [base.copy(), base.copy(), base.copy()]
    colors = {1: (55, 120, 190), 2: (100, 160, 100), 3: (160, 105, 180)}
    for panel, masks, labels in [
        (panels[1], gt[1], gt[0]),
        (panels[2], pred["masks"], pred["labels"]),
    ]:
        for mask, label in zip(masks, labels):
            panel.paste(
                Image.new("RGB", base.size, colors[int(label)]),
                mask=Image.fromarray(mask.astype("uint8") * 90),
            )
    canvas = Image.new("RGB", (1200, 390), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=14)
    for i, (panel, name) in enumerate(zip(panels, ["Image", "GT", "Prediction"])):
        canvas.paste(ImageOps.contain(panel, (290, 320)), (i * 295, 25))
        draw.text((i * 295 + 5, 5), name, fill="black", font=font)
    names = {1: "upper", 2: "lower", 3: "dress"}
    for i, (c, s) in enumerate(zip(pred["labels"], pred["scores"])):
        draw.text(
            (900, 10 + 17 * i),
            f"{names[int(c)]} {float(s):.3f}",
            fill="black",
            font=font,
        )
    draw.text(
        (5, 360),
        row["image_id"] + " | native prediction; mask colors by top class",
        fill="black",
        font=font,
    )
    canvas.save(path)


def evaluate(args):
    rows = sorted(iter_rows(args.manifest), key=lambda r: r["image_id"])
    folder = args.output
    summary = json.loads((args.predictions / "run_summary.json").read_text())
    if summary["status"] != "completed" or summary["requested_images"] != len(rows):
        raise ValueError("Full requested manifest has not completed")
    protocol = json.loads((args.predictions / "protocol.json").read_text())
    from multimodal_ecommerce.grounded_diagnostics import require_end_to_end

    require_end_to_end(protocol)
    identity = protocol["identity_sha256"]
    if protocol["identity"]["subset_sha256"] != sha256_file(args.manifest):
        raise ValueError("Evaluation manifest mismatch")
    folder.mkdir(parents=True, exist_ok=False)
    acc = InstanceAccumulator()
    conf = InstanceConfusion(classes=3)
    groups = defaultdict(list)
    all_ious = []
    all_labels = []
    box_recalled = Counter()
    gt_counts = Counter()
    events = []
    selection = defaultdict(list)
    vfolder = folder / "visuals"
    vfolder.mkdir()
    for i, raw in enumerate(rows):
        verify_input(raw)
        receipt = resume_record(args.predictions / "predictions", raw, identity)
        if receipt is None:
            raise ValueError("Missing committed prediction")
        pred = load_prediction(
            args.predictions
            / "predictions"
            / (raw["image_id"].replace("/", "_") + ".npz")
        )
        row = mapped_row(raw)
        labels, masks, gtboxes = gt_arrays(row)
        acc.update(
            dict(
                gt_labels=labels,
                gt_masks=masks,
                labels=pred["labels"],
                masks=pred["masks"],
                scores=pred["scores"],
            )
        )
        compact = acc.images[-1]
        event = conf.update(labels, pred["labels"], pred["scores"], compact["overlaps"])
        events.append(dict(image_id=row["image_id"], events=event))
        values = same_class_matches(compact)
        all_ious.extend(values.tolist())
        all_labels.extend(labels.tolist())
        biou = bbox_overlaps(pred["boxes"], gtboxes)
        for k, c in enumerate(labels):
            gt_counts[int(c)] += 1
            box_recalled[int(c)] += int(
                any(
                    biou[j, k] >= 0.5 and pred["labels"][j] == c
                    for j in range(len(pred["labels"]))
                )
            )
        for attr in ["occlusion", "viewpoint", "scale", "zoom_in"]:
            for value in {str(o.get(attr, "missing")) for o in row["objects"]}:
                groups[attr + "=" + value].append(i)
        groups["targets=" + ("multiple" if len(labels) > 1 else "single")].append(i)
        # Selection is first lexicographic IDs, independent of outcome quality.
        reasons = {e["reason"] for e in event}
        for c in set(labels):
            reasons.add("category_" + str(int(c)))
        want = any(len(selection[r]) < 4 for r in reasons)
        if want:
            name = row["image_id"].replace("/", "_") + ".png"
            visual(row, pred, vfolder / name)
            for reason in sorted(reasons):
                if len(selection[reason]) < 4:
                    selection[reason].append(
                        dict(image_id=row["image_id"], image="visuals/" + name)
                    )
        if (i + 1) % 250 == 0:
            print("EVALUATE", i + 1, "/", len(rows), flush=True)
    metrics = acc.compute()
    metrics.update(
        images=len(rows),
        iou_dice_matching="class-aware confidence-ordered one-to-one mask IoU>=0.5; unmatched GT=0",
        mean_mask_iou=float(np.mean(all_ious)),
        mean_dice=float(np.mean([2 * x / (1 + x) for x in all_ious])),
        box_recall_50=sum(box_recalled.values()) / sum(gt_counts.values()),
        matched_gt=int(np.count_nonzero(all_ious)),
        test_used=False,
    )
    for c in range(1, 4):
        vs = [v for v, label in zip(all_ious, all_labels) if label == c]
        metrics["per_class"][str(c)].update(
            mean_mask_iou=float(np.mean(vs)),
            mean_dice=float(np.mean([2 * v / (1 + v) for v in vs])),
            box_recall_50=box_recalled[c] / gt_counts[c],
        )
    grouped = {}
    for name, indices in groups.items():
        a = InstanceAccumulator()
        a.images = [acc.images[j] for j in indices]
        grouped[name] = dict(images=len(indices), **a.compute())
    dump(folder / "metrics.json", metrics)
    dump(folder / "confusion.json", conf.compute())
    dump(folder / "matching_events.json", events)
    dump(
        folder / "groups.json",
        dict(
            protocol="Image-level overlapping groups: image contains attribute value; all instances retained. Not instance-specific attribute AP.",
            groups=grouped,
        ),
    )
    dump(folder / "visual_selection.json", selection)
    lines = [
        '<!doctype html><meta charset="utf-8"><title>Module3 cases</title><h1>Fixed case selection</h1><p>First image IDs per event. Extra predictions are not all duplicate detections.</p>'
    ]
    for reason, selected in sorted(selection.items()):
        lines.append("<h2>" + reason + "</h2>")
        for item in selected:
            lines.append(
                f'<p>{item["image_id"]}</p><img src="{item["image"]}" style="max-width:100%">'
            )
    (folder / "cases.html").write_text("\n".join(lines))
    print("METRICS", metrics["mask_map"], metrics["mask_ap50"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("prepare")
    a.add_argument(
        "--data", type=Path, default=Path("data/module3_segmentation_official_v2")
    )
    a.add_argument("--output", type=Path, required=True)
    a = sub.add_parser("predict")
    a.add_argument(
        "--config", type=Path, default=Path("configs/module3_grounded_v1.json")
    )
    a.add_argument("--backend", choices=["grounded", "legacy"], required=True)
    a.add_argument("--manifest", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--limit", type=int, default=0)
    a = sub.add_parser("evaluate")
    a.add_argument("--manifest", type=Path, required=True)
    a.add_argument("--predictions", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    globals()[args.command](args)


if __name__ == "__main__":
    main()
