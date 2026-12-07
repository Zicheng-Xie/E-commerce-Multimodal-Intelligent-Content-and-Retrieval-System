"""Annotation-free uncertainty gates for a frozen dress boundary adapter."""

from math import hypot

import numpy as np

LOGIT_OFFSET = 1.0
PRIMARY_CUTOFFS = (0.85, 0.90)
LOOSE_CUTOFFS = (0.95, 0.95)
ROI_MARGIN_FRACTION = 0.003


def hem_roi(logits, mask_threshold=0.0):
    """Return an original-image xyxy window around the predicted lower third."""
    logits = np.asarray(logits)
    if (
        logits.ndim != 2
        or logits.dtype.kind not in "fiu"
        or not np.isfinite(mask_threshold)
    ):
        raise ValueError(
            "Expected one real mask-logit plane and a finite mask threshold"
        )
    if not np.isfinite(logits).all():
        return None
    native = logits > mask_threshold
    rows = np.flatnonzero(native.any(axis=1))
    if not len(rows):
        return None
    columns = np.flatnonzero(native.any(axis=0))
    height, width = logits.shape
    margin = max(2, round(ROI_MARGIN_FRACTION * hypot(height, width)))
    hem_start = int(rows[0] + (rows[-1] - rows[0] + 1) * 2 // 3)
    return (
        max(0, int(columns[0]) - margin),
        max(0, hem_start - margin),
        min(width, int(columns[-1]) + 1 + margin),
        min(height, int(rows[-1]) + 1 + margin),
    )


def hem_stability(logits, *, mask_threshold=0.0, offset=LOGIT_OFFSET):
    """Measure the IoU of strict and relaxed native HQ masks in the hem window."""
    if not np.isfinite(offset) or offset <= 0:
        raise ValueError("The stability offset must be finite and positive")
    logits = np.asarray(logits)
    roi = hem_roi(logits, mask_threshold)
    if roi is None:
        return float("nan")
    x0, y0, x1, y1 = roi
    values = logits[y0:y1, x0:x1]
    intersection = np.count_nonzero(values > mask_threshold + offset)
    union = np.count_nonzero(values > mask_threshold - offset)
    return float(intersection / union) if union else float("nan")


def trigger_mask(
    quality,
    stability,
    policy,
    *,
    quality_cutoff=PRIMARY_CUTOFFS[0],
    stability_cutoff=PRIMARY_CUTOFFS[1],
):
    """Flag low-quality or unstable masks according to one frozen policy.

    HQ-only uses the original SAM mask token's uncalibrated quality. Treat it
    as an auxiliary signal and leave its range unconstrained.
    """
    quality = np.asarray(quality, dtype=np.float64)
    stability = np.asarray(stability, dtype=np.float64)
    if quality.ndim != 1 or quality.shape != stability.shape:
        raise ValueError("Quality and hem stability must align to the same dress rows")
    if not np.isfinite(quality_cutoff) or not 0 <= stability_cutoff <= 1:
        raise ValueError("Invalid conditional LoRA cutoff")
    finite_stability = np.isfinite(stability)
    if np.any(finite_stability & ((stability < 0) | (stability > 1))):
        raise ValueError("Finite hem stability must be in [0, 1]")

    low_quality = np.isfinite(quality) & (quality < quality_cutoff)
    unstable_hem = finite_stability & (stability < stability_cutoff)
    if policy == "quality":
        return low_quality
    if policy == "stability":
        return unstable_hem
    if policy == "and":
        return low_quality & unstable_hem
    raise ValueError("Unknown conditional LoRA policy: " + str(policy))


def apply_triggered_masks(
    baseline, indices, adapted_masks, triggered, *, adapted_valid=None
):
    """Replace triggered dress masks; keep original predictions after invalid decoding.

    `adapted_valid` can report nonfinite decoder outputs before Boolean
    conversion. Empty replacement masks also keep the native prediction.
    """
    ids = np.asarray(indices)
    masks = np.asarray(adapted_masks)
    triggered = np.asarray(triggered)
    valid = (
        np.ones(len(masks), dtype=bool)
        if adapted_valid is None
        else np.asarray(adapted_valid)
    )
    if (
        ids.ndim != 1
        or (len(ids) and ids.dtype.kind not in "iu")
        or len(np.unique(ids)) != len(ids)
    ):
        raise ValueError("Expected distinct integer dress indices")
    ids = ids.astype(np.int64, copy=False)
    if (
        np.any(ids < 0)
        or np.any(ids >= len(baseline["labels"]))
        or np.any(baseline["labels"][ids] != 3)
    ):
        raise ValueError("Conditional LoRA may only replace existing dress rows")
    if (
        masks.shape != (len(ids), *baseline["masks"].shape[1:])
        or masks.dtype != np.bool_
        or triggered.shape != ids.shape
        or triggered.dtype != np.bool_
        or valid.shape != ids.shape
        or valid.dtype != np.bool_
    ):
        raise ValueError("Replacement masks and flags must align to the dress rows")

    trace = []
    replacements = []
    for j, index in enumerate(ids):
        applied = False
        if not triggered[j]:
            reason = "not_triggered"
        elif not valid[j] or not masks[j].any():
            reason = "invalid_adapter_mask"
        elif np.array_equal(masks[j], baseline["masks"][index]):
            reason = "same_mask"
        else:
            applied = True
            reason = "adapted"
            replacements.append(j)
        trace.append(
            dict(
                index=int(index),
                triggered=bool(triggered[j]),
                applied=applied,
                reason=reason,
            )
        )
    if not replacements:
        return baseline, trace
    modified = baseline["masks"].copy()
    modified[ids[replacements]] = masks[replacements]
    return dict(baseline, masks=modified), trace
