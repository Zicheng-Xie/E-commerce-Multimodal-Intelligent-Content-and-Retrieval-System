"""Mine, visually verify, and train the protected dress boundary pilot."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion

from module3_class_regression import _mask_overlaps
from module3_grounded import bbox_overlaps
from multimodal_ecommerce.dress_class_evaluation import ground_truth
from multimodal_ecommerce.dress_class_inference import DressPromptPredictor, load_fresh
from multimodal_ecommerce.dress_guard_edges import hem_boundary_f1
from multimodal_ecommerce.dress_inference import atomic_json, instrument, read
from multimodal_ecommerce.grounded_segmentation import (
    digest, file_bundle_identity, iter_rows, load_prediction, save_prediction, verify_input,
)
from multimodal_ecommerce.segmentation import sha256_file


ROOT = Path("artifacts/module3_dress_guard_edges_v1")
PAST = Path("artifacts/module3_dress_class_v1")
OFFICIAL = Path("data/module3_segmentation_official_v2/train.jsonl")
REQUIRED = {"train": 32, "edge": 16, "ordinary": 16}


def protocol():
    return read(PAST / "inference_protocol.json")


def extra_order(image_id):
    return sha256(("module3-dress-guard-edges-v1:" + image_id).encode()).hexdigest()


def build_pool(root, spec):
    path = root / "pool.json"
    forbidden = {
        row["image_sha256"]
        for p in (*(PAST / "subsets" / f"{s}.jsonl" for s in ("train", "development", "formal")),
                  Path(spec["config"]["reserved_manifest"]))
        for row in iter_rows(p)
    }
    if path.exists():
        pool = read(path)
        if any(row["split"] != "train" or row["image_sha256"] in forbidden for row in pool["rows"]):
            raise ValueError("Invalid LoRA supplement pool")
        if pool["official_sha256"] != sha256_file(OFFICIAL):
            raise ValueError("Official train manifest changed")
        return pool
    groups = {c: [] for c in range(10, 14)}
    for row in iter_rows(OFFICIAL):
        if row["image_sha256"] in forbidden or not row["eligible"] or row["split"] != "train":
            continue
        categories = {
            obj["category_id"] for obj in row["objects"] if obj["category_id"] in groups
            and obj["eligible"] and obj["bbox"][3] >= 128 and obj.get("occlusion") == 1
            and obj["bbox"][1] + obj["bbox"][3] <= row["height"] - 2
        }
        if categories:
            key = extra_order(row["image_id"])
            for category in categories:
                groups[category].append((key, row["image_id"], row))
    ordered_groups = {k: iter(sorted(v, key=lambda x: x[:2])) for k, v in groups.items()}
    # Interleave the four categories so a partial screening pass is balanced.
    rows, used = [], set(forbidden)
    for _ in range(64):
        for group in ordered_groups.values():
            row = next(v for _, _, v in group if v["image_sha256"] not in used)
            used.add(row["image_sha256"])
            rows.append(row)
    pool = dict(official_sha256=sha256_file(OFFICIAL), prior_inference=digest(spec), rows=rows)
    atomic_json(path, pool)
    return pool


def matches(row, pred, min_f1=None, max_f1=None):
    labels, gt, boxes = ground_truth(row)
    j_ids, k_ids = np.flatnonzero(pred["labels"] == 3), np.flatnonzero(labels == 3)
    if not len(j_ids) or not len(k_ids):
        return []
    mi = _mask_overlaps(pred["masks"][j_ids], gt[k_ids])
    bi = bbox_overlaps(pred["boxes"][j_ids], boxes[k_ids])
    out = []
    for offset, k in enumerate(k_ids):
        good = np.flatnonzero((mi[:, offset] >= .5) & (bi[:, offset] >= .75))
        if not len(good):
            continue
        pick = good[np.argmax(mi[good, offset])]
        j = int(j_ids[pick])
        ys = np.flatnonzero(gt[k].any(axis=1))
        if not len(ys) or ys[-1] >= row["height"] - 2:
            continue
        lower = int(ys[0] + (ys[-1] - ys[0]) * 2 / 3)
        tolerance = max(2, round(.003 * np.hypot(*gt[k].shape)))
        f1 = hem_boundary_f1(pred["masks"][j], gt[k], lower, tolerance)
        if (min_f1 is not None and f1 < min_f1) or (max_f1 is not None and f1 >= max_f1):
            continue
        out.append(dict(image_id=row["image_id"], target=int(k), instance=j,
                        box_iou=float(bi[pick, offset]), mask_iou=float(mi[pick, offset]),
                        hem_boundary_f1=f1, tolerance_px=tolerance, lower_start=lower))
    return sorted(out, key=lambda c: (c["hem_boundary_f1"], c["target"]))


def output_stem(root, row):
    return root / "extra" / row["image_id"].replace("/", "_")


def screen(root, limit):
    spec = protocol()
    pool = build_pool(root, spec)
    pool_sha = sha256_file(root / "pool.json")
    rows = pool["rows"][:limit]
    pending = [row for row in rows if not output_stem(root, row).with_suffix(".json").exists()]
    if not pending:
        return
    for name in ("dino", "sam"):
        if file_bundle_identity(spec["base"][f"{name}_path"]) != spec["models"][name]:
            raise ValueError("Model assets changed")
    model = DressPromptPredictor(spec["base"], "dress")
    calls = instrument(model)
    for i, row in enumerate(pending, len(rows) - len(pending) + 1):
        verify_input(row)
        for key in calls:
            calls[key] = 0
        result, duration = model.predict(row["image_path"], ("G0",))
        raw = result["G0"]
        n = len(raw["labels"])
        expected = dict(dino=1, sam_encode=int(n > 0),
                        sam_decode=(n + 3) // 4)
        if dict(calls) != expected:
            raise ValueError("Missing native model calls")
        # Only the post-inference screen reads annotations.
        candidates = matches(row, raw, max_f1=.89)
        stem = output_stem(root, row)
        stem.parent.mkdir(parents=True, exist_ok=True)
        evidence = None
        if candidates:
            path = stem.with_suffix(".npz")
            save_prediction(path, raw, (row["height"], row["width"]))
            evidence = sha256_file(path)
        atomic_json(stem.with_suffix(".json"), dict(image_id=row["image_id"], pool_sha256=pool_sha,
            image_sha256=row["image_sha256"], calls=expected, timing=duration,
            screening_f1_ceiling=.89, prediction_sha256=evidence,
            candidate=candidates[0] if candidates else None))
        if i % 10 == 0 or candidates:
            print(f"SCREEN {i}/{len(rows)} {row['image_id']} candidate={bool(candidates)}", flush=True)


def historical_rows(split):
    return {r["image_id"]: r for r in iter_rows(PAST / "subsets" / f"{split}.jsonl")}


def historical_candidates(spec, split, records, rows):
    denied = read(PAST / "edge_audit/training_annotation_audit.json")["reviews"] if split == "train" else []
    denied = {(c["image_id"], c["target"], c["instance"]) for c in denied}
    for c in records:
        sig = (c["image_id"], c["target"], c["instance"])
        if sig in denied:
            continue
        row = rows[c["image_id"]]
        raw, _ = load_fresh(PAST, split, "v4", row, digest(spec))
        labels, gt, _ = ground_truth(row)
        k, j = c["target"], c["instance"]
        if not (labels[k] == 3 and raw["labels"][j] == 3) or gt[k, -2:].any():
            continue
        f1 = hem_boundary_f1(raw["masks"][j], gt[k], c["lower_start"], c["tolerance_px"])
        if f1 < .8:
            yield dict(c, hem_boundary_f1=f1, source=split), row, raw


def montage(case, row, prediction, improved=None):
    _, gt, _ = ground_truth(row)
    p, g = prediction["masks"][case["instance"]], gt[case["target"]]
    mask = g | p
    if improved is not None:
        mask |= improved
    x0, y0, x1, y1 = Image.fromarray(mask).getbbox()
    x0, y0 = max(0, x0 - 9), max(0, min(y0, case["lower_start"]) - 9)
    y0 = max(y0, case["lower_start"] - max(20, (y1-y0)//5))
    x1, y1 = min(x1 + 9, row["width"]), min(y1 + 9, row["height"])
    with Image.open(row["image_path"]) as im:
        crop = im.convert("RGB").crop((x0, y0, x1, y1))
    layers = [("Image", None), ("GT", g), ("HQ-SAM", p)]
    if improved is not None:
        layers.append(("LoRA", improved))
    panel = Image.new("RGB", (160 * len(layers), 174), (248, 250, 252))
    draw = ImageDraw.Draw(panel)
    draw.text((5, 3), f"{case['image_id']}  hem F1={case['hem_boundary_f1']:.2f}", fill="#172554")
    for col, (title, boundary) in enumerate(layers):
        pixels = np.asarray(crop).copy()
        if boundary is not None:
            edge = (boundary & ~binary_erosion(boundary))[y0:y1, x0:x1]
            pixels[edge] = (65, 255, 80) if title == "GT" else (255, 98, 25)
        preview = Image.fromarray(pixels)
        preview.thumbnail((156, 130))
        panel.paste(preview, (160 * col + 2, 38))
        draw.text((160 * col + 4, 21), title, fill="#334155")
    return panel


def pages(root, kind, entries):
    audit = root / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    records = []
    for index in range(0, len(entries), 12):
        canvas = Image.new("RGB", (1440, 696), "white")
        page = index // 12 + 1
        for pos, (case, row, raw) in enumerate(entries[index:index+12]):
            canvas.paste(montage(case, row, raw), ((pos % 3) * 480, (pos // 3) * 174))
            records.append(dict(case, review_page=page, image_sha256=row["image_sha256"]))
        canvas.save(audit / f"{kind}_{page:02d}.jpg", quality=94)
    return records


def audit(root, group):
    spec = protocol()
    old = read(PAST / "edge_audit/shortlist.json")["selection"]
    if group in ("historical", "all"):
        for role, split in (("train", "train"), ("edge", "development")):
            rows = historical_rows(split)
            entries = list(historical_candidates(spec, split, old[split], rows))
            used = {case["image_id"] for case, _, _ in entries}
            if role == "train":
                excluded = read(PAST / "edge_audit/training_annotation_audit.json")["reviews"]
                used.update(c["image_id"] for c in excluded)
            for key in sorted(rows, key=extra_order):
                row = rows[key]
                if key in used or not any(o["category_id"] >= 10 for o in row["objects"]):
                    continue
                raw, _ = load_fresh(PAST, split, "v4", row, digest(spec))
                found = matches(row, raw, max_f1=.89)
                if found:
                    entries.append((dict(found[0], source=split), row, raw))
                if len(entries) >= 80:
                    break
            atomic_json(root / "audit" / f"{role}.json", pages(root, role, entries))
            if role == "edge":
                edge_ids = {case["image_id"] for case, _, _ in entries}
        rows = historical_rows("development")
        normal = []
        for k in sorted(rows, key=extra_order):
            row = rows[k]
            if k in edge_ids or not any(o["category_id"] >= 10 for o in row["objects"]):
                continue
            raw, _ = load_fresh(PAST, "development", "v4", row, digest(spec))
            found = matches(row, raw, min_f1=.89)
            if found:
                normal.append((dict(found[-1], source="development"), row, raw))
            if len(normal) == 24:
                break
        atomic_json(root / "audit/ordinary.json", pages(root, "ordinary", normal))
    if group in ("extra", "all"):
        pool_file = root / "pool.json"
        pool = read(pool_file)
        identity = sha256_file(pool_file)
        entries = []
        for row in pool["rows"]:
            stem = output_stem(root, row)
            path = stem.with_suffix(".json")
            if not path.exists():
                continue
            receipt = read(path)
            if receipt["pool_sha256"] != identity or receipt["image_sha256"] != row["image_sha256"]:
                raise ValueError("Supplement receipt does not match frozen pool")
            pred_file = stem.with_suffix(".npz")
            case = receipt["candidate"]
            if case:
                if sha256_file(pred_file) != receipt["prediction_sha256"]:
                    raise ValueError("Supplement prediction changed")
                entries.append((dict(case, source="extra"), row, load_prediction(pred_file)))
        atomic_json(root / "audit/extra.json", pages(root, "extra", entries))
        print("EXTRA_CANDIDATES", len(entries), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("screen", "audit", "pilot", "status"))
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--limit", type=int, choices=range(1, 257), default=128, metavar="1–256")
    parser.add_argument("--group", choices=("historical", "extra", "all"), default="all")
    args = parser.parse_args()
    if args.command == "screen":
        screen(args.output, args.limit)
    elif args.command == "audit":
        audit(args.output, args.group)
    elif args.command == "pilot":
        from module3_dress_guard_edge_pilot import run
        run(args.output)
    elif (args.output / "result.json").exists():
        print(read(args.output / "result.json"))
    else:
        print("Supplement receipts", len(list((args.output / "extra").glob("*.json"))))


if __name__ == "__main__":
    main()
