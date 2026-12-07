"""Evaluate isolated dress prompt passes with the frozen main predictions."""

from collections import defaultdict

import numpy as np

from multimodal_ecommerce.dress_admission_evaluation import admission_row, evaluate_admission
from multimodal_ecommerce.dress_protected_study import summarize_records


def prompt_supplement_row(image_id, native, baseline, candidate, gt, *, proposals=None):
    """Build a paired score row and optional raw-prompt coverage diagnostics."""
    from module3_class_regression import _mask_overlaps
    from module3_grounded import bbox_overlaps

    pair = admission_row(image_id, native, baseline, candidate, gt)
    gt_labels, gt_masks, gt_boxes = gt
    baseline_count = len(baseline["labels"])
    overlaps = np.asarray(pair["candidate"]["mask_ious"]).reshape(
        len(candidate["labels"]), len(gt_labels),
    )
    old_dress = np.asarray(baseline["labels"]) == 3
    baseline_matched = (overlaps[:baseline_count][old_dress] >= .5).any(axis=0)
    missed = np.flatnonzero((gt_labels == 3) & ~baseline_matched)
    original = overlaps[:len(native["labels"]), missed].max(axis=0, initial=0.)
    retained = overlaps[baseline_count:, missed].max(axis=0, initial=0.)
    by_target = {
        entry["target"]: entry["outcome"] for entry in pair["additional"]
        if entry["outcome"] in ("recovered_new_mask", "recovered_wrong_class")
    }

    raw_masks, raw_boxes = [None] * len(missed), [None] * len(missed)
    if proposals is not None:
        proposal_masks = np.asarray(proposals["masks"])
        proposal_boxes = np.asarray(proposals["boxes"])
        if (proposal_masks.dtype != np.bool_ or proposal_masks.ndim != 3
                or proposal_masks.shape[1:] != gt_masks.shape[1:]
                or proposal_boxes.shape != (len(proposal_masks), 4)
                or not np.isfinite(proposal_boxes).all()):
            raise ValueError("Invalid raw prompt boxes or original-size masks")
        if len(missed):
            raw_masks = _mask_overlaps(proposal_masks, gt_masks[missed]).max(axis=0, initial=0.)
            raw_boxes = bbox_overlaps(proposal_boxes, gt_boxes[missed]).max(axis=0, initial=0.)

    pair["prompt_coverage"] = [
        dict(image_id=image_id, target=int(target), native_has_whole=bool(native_iou >= .5),
             best_native_mask_iou=float(native_iou),
             best_prompt_box_iou=None if box_iou is None else float(box_iou),
             best_prompt_mask_iou=None if mask_iou is None else float(mask_iou),
             best_retained_prompt_mask_iou=float(retained_iou), recovery=by_target.get(int(target)))
        for target, native_iou, box_iou, mask_iou, retained_iou in zip(
            missed, original, raw_boxes, raw_masks, retained, strict=True,
        )
    ]
    pair["proposal_rows"] = None if proposals is None else len(proposal_masks)
    return pair


def _summarize_coverage(rows):
    details = [entry for row in rows for entry in row["prompt_coverage"]]
    missing = [entry for entry in details if not entry["native_has_whole"]]
    known_boxes = [entry for entry in missing if entry["best_prompt_box_iou"] is not None]
    known_masks = [entry for entry in missing if entry["best_prompt_mask_iou"] is not None]
    counts = dict(
        stage1_missed_dress_targets=len(details),
        missed_with_original_whole=len(details) - len(missing),
        missed_without_original_whole=len(missing),
        genuinely_missing_with_prompt_diagnostics=len(known_masks),
        genuinely_missing_with_raw_box_at_50=sum(e["best_prompt_box_iou"] >= .5 for e in known_boxes),
        genuinely_missing_with_raw_mask_at_50=sum(e["best_prompt_mask_iou"] >= .5 for e in known_masks),
        genuinely_missing_with_retained_mask_at_50=sum(
            e["best_retained_prompt_mask_iou"] >= .5 for e in missing
        ),
        missing_whole_recovered=sum(e["recovery"] == "recovered_new_mask" for e in missing),
        original_whole_wrong_class_recovered=sum(
            e["recovery"] == "recovered_wrong_class" for e in details
        ),
    )
    return dict(counts=counts, raw_prompt_proposals=sum(row["proposal_rows"] or 0 for row in rows),
                raw_prompt_images=sum(row["proposal_rows"] is not None for row in rows), details=details)


def evaluate_prompt_supplements(rows, *, min_precision=.8):
    """Keep the frozen Stage 1 baseline and require a genuinely new whole recovery."""
    rows = sorted(rows, key=lambda row: row["image_id"])
    result = evaluate_admission(rows, min_precision=min_precision)
    coverage = _summarize_coverage(rows)
    by_source = defaultdict(list)
    for entry in result["additional"]["additions"]:
        by_source[entry["source"]].append(entry)
    result["additional"]["by_source"] = {
        source: summarize_records(records) for source, records in sorted(by_source.items())
    }
    result["proposal_coverage"] = coverage
    gate = result["gate"]
    gate["checks"]["genuinely_missing_whole_recovered"] = (
        coverage["counts"]["missing_whole_recovered"] > 0
    )
    gate["passed"] = all(gate["checks"].values())
    return result
