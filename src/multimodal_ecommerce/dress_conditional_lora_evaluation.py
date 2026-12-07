"""Paired audit of native, full, and conditionally applied dress LoRA masks."""

import numpy as np

from multimodal_ecommerce.dress_protected_output import _same_bytes
from multimodal_ecommerce.regression_metrics import evaluate_curves


ARMS = ("native", "full", "conditional")
GROUPS = ("edge", "ordinary")
METRICS = ("hem_boundary_f1", "whole_mask_iou", "image_dress_ap75", "pilot_roi_ap75")


def _check_mask_outputs(native, full, conditional, selected_indices):
    labels = np.asarray(native["labels"])
    indices = np.asarray(selected_indices)
    if (indices.ndim != 1 or (len(indices) and indices.dtype.kind not in "iu")
            or len(np.unique(indices)) != len(indices) or np.any(indices < 0)
            or np.any(indices >= len(labels))):
        raise ValueError("Invalid conditional LoRA instance indices")
    indices = indices.astype(np.intp, copy=False)
    if np.any(labels[indices] != 3):
        raise ValueError("Conditional LoRA may only refine dress masks")
    masks = np.asarray(native["masks"])
    if masks.dtype != bool or masks.ndim != 3 or len(masks) != len(labels):
        raise ValueError("Expected one original-size Boolean mask per instance")
    trigger = np.zeros(len(labels), dtype=bool)
    trigger[indices] = True
    for result, protected in ((full, labels != 3), (conditional, ~trigger)):
        if set(result) != set(native):
            raise ValueError("LoRA changed prediction fields")
        for name, values in native.items():
            if name != "masks" and not _same_bytes(np.asarray(values), np.asarray(result[name])):
                raise ValueError(f"LoRA changed the frozen prediction field: {name}")
        changed = np.asarray(result["masks"])
        if (changed.shape != masks.shape or changed.dtype != masks.dtype
                or not _same_bytes(masks[protected], changed[protected])):
            raise ValueError("LoRA changed a protected or untriggered mask")
    for index in indices:
        candidate = conditional["masks"][index]
        if not (_same_bytes(candidate, masks[index]) or _same_bytes(candidate, full["masks"][index])):
            raise ValueError("Conditional mask must be native or the same full-LoRA mask")
    return trigger


def conditional_lora_row(image_id, case, native, full, conditional, gt, *,
                         selected_indices, timings=None, trigger_trace=None):
    """Verify geometry-only changes and score the single frozen dress-to-GT ROI."""
    from module3_class_regression import _mask_overlaps
    from multimodal_ecommerce.dress_guard_edges import hem_boundary_f1

    triggered = _check_mask_outputs(native, full, conditional, selected_indices)
    group, instance, target = (case[field] for field in ("group", "instance", "target"))
    gt_labels, gt_masks, _ = gt
    labels = native["labels"]
    if (group not in GROUPS or not 0 <= instance < len(labels) or labels[instance] != 3
            or not 0 <= target < len(gt_labels) or gt_labels[target] != 3):
        raise ValueError("Expected a frozen matched dress ROI in an edge or ordinary group")
    start, tolerance = (case[field] for field in ("lower_start", "tolerance_px"))
    target_mask = np.asarray(gt_masks[target])
    if (target_mask.shape != native["masks"].shape[1:] or target_mask.dtype != bool
            or not target_mask.any() or not 0 <= start < target_mask.shape[0]
            or not np.isfinite(tolerance) or tolerance < 0):
        raise ValueError("Invalid frozen target and hem boundary coordinates")
    score = float(native["scores"][instance])
    if not np.isfinite(score):
        raise ValueError("Frozen ROI score must be finite")
    masks = dict(zip(ARMS, (native, full, conditional), strict=True))
    dress = labels == 3
    gt_dress = gt_labels == 3
    common = dict(image_id=image_id, gt_labels=gt_labels[gt_dress].tolist(),
                  labels=labels[dress].tolist(), scores=native["scores"][dress].tolist())
    metrics, compact = {}, {}
    for arm, prediction in masks.items():
        mask = prediction["masks"][instance]
        intersection = np.count_nonzero(mask & target_mask)
        union = np.count_nonzero(mask | target_mask)
        metrics[arm] = dict(
            whole_mask_iou=float(intersection / union),
            hem_boundary_f1=float(hem_boundary_f1(mask, target_mask, start, tolerance)),
        )
        overlaps = _mask_overlaps(prediction["masks"][dress], gt_masks[gt_dress])
        compact[arm] = dict(common, mask_ious=overlaps.tolist())
    timings = {} if timings is None else timings
    if any(arm not in ARMS or not np.isfinite(value) or value < 0
           for arm, value in timings.items()):
        raise ValueError("Timings must contain finite seconds by arm")
    return dict(
        image_id=image_id, group=group, instance=int(instance), target=int(target),
        score=score, trigger=bool(triggered[instance]),
        dress_instances=int(np.count_nonzero(labels == 3)),
        triggered_instances=int(triggered.sum()),
        selected_indices=np.flatnonzero(triggered).tolist(),
        metrics=metrics, compact=compact, timing_seconds={arm: float(value) for arm, value in timings.items()},
        trigger_trace=trigger_trace,
    )


def _group(rows):
    result = dict(images=len(rows))
    for arm in ARMS:
        ious = [row["metrics"][arm]["whole_mask_iou"] for row in rows]
        compact = [
            dict(image_id=row["image_id"], gt_labels=[3], labels=[3], scores=[row["score"]],
                 mask_ious=[[iou]])
            for row, iou in zip(rows, ious, strict=True)
        ]
        result[arm] = dict(
            whole_mask_iou=float(np.mean(ious)),
            hem_boundary_f1=float(np.mean([row["metrics"][arm]["hem_boundary_f1"] for row in rows])),
            image_dress_ap75=evaluate_curves([row["compact"][arm] for row in rows],
                                            "mask_ious")["per_class"]["3"]["ap75"],
            pilot_roi_ap75=evaluate_curves(compact, "mask_ious")["per_class"]["3"]["ap75"],
            roi_iou_at_75=sum(iou >= .75 for iou in ious),
        )
    triggered = [row for row in rows if row["trigger"]]
    potential = [row for row in rows if row["metrics"]["full"]["hem_boundary_f1"]
                 > row["metrics"]["native"]["hem_boundary_f1"]]
    effects = [
        row["metrics"]["conditional"]["hem_boundary_f1"] - row["metrics"]["native"]["hem_boundary_f1"]
        for row in triggered
    ]
    result["trigger"] = dict(
        matched_rois=len(rows), triggered_rois=len(triggered),
        trigger_rate=len(triggered) / len(rows), full_potential_improved_rois=len(potential),
        full_potential_improved_and_triggered=sum(row["trigger"] for row in potential),
        triggered_improved=sum(delta > 0 for delta in effects),
        triggered_harmed=sum(delta < 0 for delta in effects),
        triggered_unchanged=sum(delta == 0 for delta in effects),
        all_dress_instances=sum(row["dress_instances"] for row in rows),
        all_triggered_instances=sum(row["triggered_instances"] for row in rows),
    )
    return result


def _gate(groups, arm, min_edge_f1_gain):
    deltas = {
        name: {metric: groups[name][arm][metric] - groups[name]["native"][metric]
               for metric in METRICS}
        for name in GROUPS
    }
    edge, ordinary = deltas["edge"], deltas["ordinary"]
    checks = dict(
        edge_hem_f1_gain=edge["hem_boundary_f1"] + 1e-12 >= min_edge_f1_gain,
        edge_ap75_gain=edge["image_dress_ap75"] > 0,
        edge_whole_iou_maintained=edge["whole_mask_iou"] >= 0,
        ordinary_ap75_maintained=ordinary["image_dress_ap75"] >= 0,
    )
    return dict(passed=all(checks.values()), checks=checks,
                delta_pp={name: {metric: 100 * delta for metric, delta in values.items()}
                          for name, values in deltas.items()})


def evaluate_conditional_lora(rows, *, min_edge_f1_gain=.02):
    """Evaluate both pilots with the original effect gates on audited ROIs."""
    rows = sorted(rows, key=lambda row: row["image_id"])
    if (not 0 < min_edge_f1_gain <= 1 or len({row["image_id"] for row in rows}) != len(rows)
            or {row["group"] for row in rows} != set(GROUPS)):
        raise ValueError("Expected a positive gain threshold and unique cases in both groups")
    groups = {name: _group([row for row in rows if row["group"] == name]) for name in GROUPS}
    edge = [row for row in rows if row["group"] == "edge"]
    optimum = float(np.mean([
        max(row["metrics"]["native"]["hem_boundary_f1"], row["metrics"]["full"]["hem_boundary_f1"])
        for row in edge
    ]))
    oracle_gain = optimum - groups["edge"]["native"]["hem_boundary_f1"]
    timings = {}
    for arm in ARMS:
        values = [row["timing_seconds"][arm] for row in rows if arm in row["timing_seconds"]]
        timings[arm] = dict(
            measured_images=len(values),
            mean_seconds=float(np.mean(values)) if values else None,
            median_seconds=float(np.median(values)) if values else None,
            total_seconds=float(sum(values)) if values else None,
        )
    return dict(
        images=len(rows), ap75_scope="all_dress_predictions_and_annotations_per_pilot_image", groups=groups,
        full_gate=_gate(groups, "full", min_edge_f1_gain),
        conditional_gate=_gate(groups, "conditional", min_edge_f1_gain),
        oracle=dict(gt_assisted=True, edge_hem_boundary_f1=optimum, edge_gain_pp=100 * oracle_gain,
                    edge_f1_gate_reachable=oracle_gain + 1e-12 >= min_edge_f1_gain),
        latency=timings, cases=rows,
    )
