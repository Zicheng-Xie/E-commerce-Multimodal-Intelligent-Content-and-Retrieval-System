"""Cached instance AP curves and explicitly GT-assisted diagnostics."""

from __future__ import annotations

from collections import Counter

import numpy as np


def _arrays(row: dict, geometry: str) -> tuple:
    gt = np.asarray(row["gt_labels"], int)
    labels = np.asarray(row["labels"], int)
    scores = np.asarray(row["scores"], float)
    overlaps = np.asarray(row[geometry], float).reshape(len(labels), len(gt))
    if len(scores) != len(labels) or not np.isfinite(overlaps).all():
        raise ValueError("Invalid compact overlaps")
    if not np.isfinite(scores).all() or np.any((overlaps < 0) | (overlaps > 1)):
        raise ValueError("Invalid scores or IoU")
    if any(c not in (1, 2, 3) for c in [*gt, *labels]):
        raise ValueError("Invalid top-level class")
    return gt, labels, scores, overlaps


def _variant(row: dict, geometry: str, variant: str) -> tuple:
    gt, labels, scores, overlaps = _arrays(row, geometry)
    labels = labels.copy()
    rank = scores.copy()
    keep = np.ones(len(labels), bool)
    if variant == "label_oracle" and len(gt):
        for j in range(len(labels)):
            k = int(np.argmax(overlaps[j]))
            if overlaps[j, k] >= 0.5:
                labels[j] = gt[k]
    elif variant == "rank_oracle":
        rank = np.array(
            [max(overlaps[j, gt == c], default=0.0) for j, c in enumerate(labels)]
        )
    elif variant == "duplicate_oracle":
        used = set()
        for j in np.argsort(-scores, kind="stable"):
            candidates = [
                k for k, c in enumerate(gt) if c == labels[j] and overlaps[j, k] >= 0.5
            ]
            available = [k for k in candidates if k not in used]
            if available:
                used.add(max(available, key=lambda k: overlaps[j, k]))
            elif candidates:
                keep[j] = False
    elif variant not in ("baseline", "label_oracle"):
        raise ValueError("Unknown diagnostic variant")
    return gt, labels, scores, overlaps, rank, keep


def evaluate_curves(rows: list[dict], geometry: str, variant: str = "baseline") -> dict:
    """Evaluate original AP or one isolated auxiliary diagnostic.

    Args:
        rows: Compact image-level arrays in stable image-ID order.
        geometry: Either mask_ious or box_ious.
        variant: Baseline, label oracle, rank oracle or duplicate oracle.

    Returns:
        Per-class AP at ten IoUs and 101-point precision envelopes.
    """
    arrays = [_variant(r, geometry, variant) for r in rows]
    thresholds = np.linspace(0.5, 0.95, 10)
    recall_grid = np.linspace(0, 1, 101)
    output = {}
    for category in (1, 2, 3):
        count = sum(int((a[0] == category).sum()) for a in arrays)
        predictions = [
            (float(rank[j]), float(scores[j]), i, j)
            for i, (_, labels, scores, _, rank, keep) in enumerate(arrays)
            for j, c in enumerate(labels)
            if c == category and keep[j]
        ]
        # Baseline ties retain image ID and original instance order exactly.
        predictions.sort(
            key=(
                (lambda p: (-p[0], -p[1]))
                if variant == "rank_oracle"
                else (lambda p: -p[0])
            )
        )
        curves = []
        for threshold in thresholds:
            used: dict[int, set] = {}
            tp = []
            for _, _, i, j in predictions:
                gt, _, _, overlaps, _, _ = arrays[i]
                consumed = used.setdefault(i, set())
                candidates = [
                    k for k, c in enumerate(gt) if c == category and k not in consumed
                ]
                best = (
                    max(candidates, key=lambda k: overlaps[j, k])
                    if candidates
                    else None
                )
                matched = best is not None and overlaps[j, best] >= threshold
                tp.append(int(matched))
                if matched:
                    consumed.add(best)
            cumulative = np.cumsum(tp)
            recall = cumulative / count if count else np.zeros(len(tp))
            precision = cumulative / np.arange(1, len(tp) + 1)
            envelope = np.maximum.accumulate(precision[::-1])[::-1]
            positions = np.searchsorted(recall, recall_grid, side="left")
            grid = np.zeros(101)
            valid = positions < len(envelope)
            grid[valid] = envelope[positions[valid]]
            curves.append(
                dict(
                    iou=float(threshold),
                    ap=float(grid.mean()) if count else None,
                    precision=grid.tolist(),
                    maximum_recall=float(recall[-1]) if len(recall) else 0.0,
                )
            )
        output[str(category)] = dict(
            ground_truth=count,
            predictions=len(predictions),
            ap=float(np.mean([c["ap"] for c in curves])) if count else None,
            ap50=curves[0]["ap"],
            ap75=curves[5]["ap"],
            curves=curves,
        )
    valid_classes = [v for v in output.values() if v["ap"] is not None]
    return dict(
        geometry=geometry,
        variant=variant,
        gt_assisted=variant != "baseline",
        purpose=(
            "end_to_end_replay"
            if variant == "baseline"
            else "auxiliary_not_model_result"
        ),
        mean_ap=(
            float(np.mean([v["ap"] for v in valid_classes])) if valid_classes else None
        ),
        ap50=(
            float(np.mean([v["ap50"] for v in valid_classes]))
            if valid_classes
            else None
        ),
        per_class=output,
        recall_grid=recall_grid.tolist(),
    )


def prediction_errors(rows: list[dict]) -> dict:
    """Summarize class-aware mask errors and the first 100 ranked predictions.

    Args:
        rows: Original compact predictions without auxiliary modifications.

    Returns:
        Per-class counts and stable ranked prefixes; low overlap is not proven background.
    """
    events: dict[str, list] = {str(c): [] for c in (1, 2, 3)}
    for row in rows:
        gt, labels, scores, overlaps = _arrays(row, "mask_ious")
        used = set()
        for j in np.argsort(-scores, kind="stable"):
            same = [
                k for k, c in enumerate(gt) if c == labels[j] and overlaps[j, k] >= 0.5
            ]
            available = [k for k in same if k not in used]
            if available:
                used.add(max(available, key=lambda k: overlaps[j, k]))
                reason = "matched"
            elif same:
                reason = "duplicate"
            elif any(
                gt[k] != labels[j] and overlaps[j, k] >= 0.5 for k in range(len(gt))
            ):
                reason = "wrong_class_overlap"
            elif max(overlaps[j, gt == labels[j]], default=0.0) >= 0.1:
                reason = "same_class_low_iou"
            else:
                reason = "other_unmatched"
            events[str(labels[j])].append(
                dict(
                    image_id=row["image_id"],
                    instance=int(j),
                    score=float(scores[j]),
                    reason=reason,
                )
            )
    return {
        c: dict(
            counts=dict(Counter(r["reason"] for r in values)),
            ranked_first100=sorted(values, key=lambda r: -r["score"])[:100],
            above_score={
                str(t): dict(Counter(r["reason"] for r in values if r["score"] >= t))
                for t in (0.5, 0.75, 0.9)
            },
        )
        for c, values in events.items()
    }
