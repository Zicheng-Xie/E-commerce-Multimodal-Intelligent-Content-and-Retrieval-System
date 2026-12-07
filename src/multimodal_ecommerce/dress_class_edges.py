"""Audit boundary examples before attempting a decoder-only LoRA pilot."""

from pathlib import Path

import numpy as np
from PIL import Image

from multimodal_ecommerce.dress_class_cases import panel
from multimodal_ecommerce.dress_class_evaluation import ground_truth
from multimodal_ecommerce.dress_class_inference import load_fresh
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import digest, iter_rows, load_prediction


def boundary_f1(first, second, tolerance):
    from scipy.ndimage import binary_erosion, distance_transform_edt

    edges = [mask & ~binary_erosion(mask) for mask in (first, second)]
    if not all(edge.any() for edge in edges):
        return float(np.array_equal(*edges))
    a, b = edges
    p = float(np.mean(distance_transform_edt(~b)[a] <= tolerance))
    r = float(np.mean(distance_transform_edt(~a)[b] <= tolerance))
    return 2 * p * r / (p + r) if p + r else 0.


def edge_candidates(root, spec, split, arm):
    from module3_class_regression import _mask_overlaps
    from module3_grounded import bbox_overlaps

    candidates = []
    identity = digest(spec)
    for row in iter_rows(root / "subsets" / f"{split}.jsonl"):
        if not any(obj["category_id"] >= 10 for obj in row["objects"]):
            continue
        raw, _ = load_fresh(root, split, arm, row, identity)
        if not np.any(raw["labels"] == 3):
            continue
        labels, masks, boxes = ground_truth(row)
        mi = _mask_overlaps(raw["masks"], masks)
        bi = bbox_overlaps(raw["boxes"], boxes)
        for k in np.flatnonzero(labels == 3):
            js = np.flatnonzero((raw["labels"] == 3) & (bi[:, k] >= .75) & (mi[:, k] >= .5))
            if not len(js):
                continue
            j = max(js, key=lambda j: mi[j, k])
            # Measure the lower part of the garment, where the hem is expected.
            ys = np.flatnonzero(masks[k].any(axis=1))
            if not len(ys):
                continue
            start = int(ys[0] + (ys[-1]-ys[0]) * 2/3)
            tolerance = max(2, round(0.003 * np.hypot(*masks[k].shape)))
            f1 = boundary_f1(raw["masks"][j, start:], masks[k, start:], tolerance)
            if f1 < .80:
                candidates.append(dict(image_id=row["image_id"], target=int(k), instance=int(j),
                                       box_iou=float(bi[j, k]), mask_iou=float(mi[j, k]),
                                       hem_proxy_boundary_f1=f1, tolerance_px=tolerance, lower_start=start))
    candidates.sort(key=lambda r: (r["hem_proxy_boundary_f1"], r["image_id"], r["target"]))
    # One independent image per sample.
    unique = {}
    for candidate in candidates:
        unique.setdefault(candidate["image_id"], candidate)
    return list(unique.values())


def audit_panels(root, spec, split, arm, cases):
    data = {r["image_id"]: r for r in iter_rows(root / "subsets" / f"{split}.jsonl")}
    out = root / "edge_audit" / split
    out.mkdir(parents=True, exist_ok=True)
    for case in cases:
        row = data[case["image_id"]]
        target, j = case["target"], case["instance"]
        raw, _ = load_fresh(root, split, arm, row, digest(spec))
        _, masks, _ = ground_truth(row)
        with Image.open(row["image_path"]) as im:
            image = im.convert("RGB")
        gt = masks[target]
        roi = Image.fromarray(gt | raw["masks"][j]).getbbox()
        left, top, right, bottom = roi
        padding = 14
        left, top = max(0, left-padding), max(0, top-padding)
        right, bottom = min(image.width, right+padding), min(image.height, bottom+padding)
        image = image.crop((left, top, right, bottom))
        parts = [panel(image, case["image_id"], max_size=(300, 350))]
        for key, mask in (("GT", gt), ("HQ-SAM", raw["masks"][j])):
            parts.append(panel(image, key, [mask[top:bottom, left:right]], [3], max_size=(300,350)))
        grid = Image.new("RGB", (900, 386), "white")
        for i, part in enumerate(parts):
            grid.paste(part, (300*i, 0))
        name = case["image_id"].replace("/", "_") + ".jpg"
        grid.save(out / name, quality=90)
        case["review_image"] = str(out / name)


def run_edge_stage(root, spec):
    result_path = root / "classification_result.json"
    if not result_path.exists():
        raise ValueError("Complete the classification experiment before the edge phase")
    decision = read(root / "decision.json")
    out = root / "edge_audit"
    out.mkdir(exist_ok=True)
    # Keep the original prompt fixed for the geometry pilot, as in v4.
    selected = {split: edge_candidates(root, spec, split, "v4") for split in ("train", "development")}
    required = {"train": 32, "development": 16}
    counts = {split: len(rows) for split, rows in selected.items()}
    for split, rows in selected.items():
        audit_panels(root, spec, split, "v4", rows[:required[split]+8])
    atomic_json(out / "shortlist.json", dict(
        inference_identity=digest(spec), required=required, counts=counts,
        geometric_filter=dict(min_box_iou=.75, min_mask_iou=.5, lower_third_boundary_f1_under=.8),
        selection=selected, use="visual verification of hem/fold error and annotation fidelity"))
    if any(counts[s] < required[s] for s in required):
        atomic_json(out / "decision.json", dict(status="insufficient_screened_samples",
                     counts=counts, required=required, lora_training_started=False))
        return
    review = root / "edge_preflight/rejected_training_preview.json"
    if review.exists():
        rejected = verify_prior_edge_review(root, spec, selected["train"], read(review)["records"])
        upper_bound = counts["train"] - len(rejected)
        atomic_json(out / "training_annotation_audit.json", dict(
            screened=counts["train"], rejected=len(rejected), max_usable=upper_bound,
            reviews=rejected))
        if upper_bound < required["train"]:
            atomic_json(out / "decision.json", dict(
                status="insufficient_boundary_annotation_fidelity",
                counts=counts, train_upper_bound=upper_bound, required=required,
                rejection_audit=str(out / "training_annotation_audit.json"),
                lora_training_started=False))
            return
    verified = out / "visual_review.json"
    if not verified.exists():
        atomic_json(out / "decision.json", dict(status="awaiting_visual_review",
                     counts=counts, required=required, lora_training_started=False))
        return
    reviews = read(verified)
    if reviews["shortlist_identity"] != digest(read(out / "shortlist.json")):
        raise ValueError("Visual review does not match the frozen shortlist")
    records = {}
    for split in required:
        usable = set(reviews[split])
        records[split] = [c for c in selected[split] if c["image_id"] in usable][:required[split]]
    counts = {split: len(rows) for split, rows in records.items()}
    if counts != required:
        atomic_json(out / "decision.json", dict(status="insufficient_verified_samples",
                     counts=counts, required=required, lora_training_started=False))
        return
    from multimodal_ecommerce.dress_edge_lora import run_pilot
    run_pilot(root, spec, records, decision)


def verify_prior_edge_review(root, spec, candidates, review):
    """Transfer each visual judgment only after verifying the exact fresh mask."""
    rows = {r["image_id"]: r for r in iter_rows(root / "subsets/train.jsonl")}
    selected = {(c["image_id"], c["target"], c["instance"]) for c in candidates}
    checks = []
    for record in review:
        key = record["image_id"]
        j = record["instance"]
        if (key, record["target"], j) not in selected or record["verdict"] != "exclude":
            continue
        old_path = (Path(spec["config"]["parent_study"]) / "fresh/train/G0"
                    / (key.replace("/", "_")+".npz"))
        old = load_prediction(old_path)
        now, _ = load_fresh(root, "train", "v4", rows[key], digest(spec))
        if (np.array_equal(old["masks"][j], now["masks"][j])
                and np.array_equal(old["boxes"][j], now["boxes"][j])
                and now["labels"][j] == old["labels"][j] == 3):
            checks.append(dict(record, fresh_mask_exact_match=True))
    return checks
