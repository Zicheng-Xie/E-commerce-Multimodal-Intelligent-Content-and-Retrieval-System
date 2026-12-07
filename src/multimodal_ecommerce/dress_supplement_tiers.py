"""Partition adopted dress supplements using image-only evidence."""

from collections.abc import Mapping
from typing import Any

import numpy as np

POLICY_KEYS = {"high_confidence", "min_area_fraction", "max_independent_iou"}


def validate_policy(policy: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the frozen postprocessing policy.

    Args:
        policy: The confidence, image-area and independent-overlap thresholds.

    Returns:
        A policy containing ordinary finite numeric scalars and an optional overlap
        threshold. Invalid or incomplete policies raise ``ValueError``.
    """
    if not isinstance(policy, Mapping) or set(policy) != POLICY_KEYS:
        raise ValueError(
            "Supplement policy must specify exactly the three policy fields"
        )
    values = {}
    for name in sorted(POLICY_KEYS):
        value = policy[name]
        if name == "max_independent_iou" and value is None:
            values[name] = None
            continue
        try:
            value = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError("Invalid supplement policy field " + name) from error
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Supplement policy fields must be finite values in [0, 1]")
        values[name] = value
    return values


def _select_rows(prediction, selected, count):
    """Copy instance arrays while retaining any scalar prediction metadata."""
    result = {}
    for name, value in prediction.items():
        if isinstance(value, np.ndarray):
            if value.ndim and len(value) == count:
                value = value[selected]
            value = value.copy()
        result[name] = value
    return result


def partition_supplements(
    prediction: dict[str, Any],
    probabilities: Mapping[int, float],
    policy: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Return formal predictions, lower-confidence supplements, and a decision audit.

    Probabilities are indexed by the supplement's native source instance. Existing
    native and dual-verification rows retain their values and relative order. Rules
    apply after the adopted selection and quota, so a removed row never promotes a
    previously rejected candidate.

    Args:
        prediction: Original-image masks, scores, categories and instance provenance.
        probabilities: Frozen verifier confidence indexed by native source instance.
        policy: Confidence and geometry thresholds accepted by ``validate_policy``.

    Returns:
        Formal predictions, supplemental predictions and JSON-safe decisions for
        every hard-verifier supplement. Existing prediction scores are preserved.
    """
    policy = validate_policy(policy)
    required = {
        "labels",
        "masks",
        "source",
        "is_supplement",
        "linked_baseline_indices",
        "region_indices",
    }
    if not required.issubset(prediction):
        raise ValueError("Supplement partition is missing prediction provenance")
    labels = np.asarray(prediction["labels"])
    count = len(labels)
    masks = np.asarray(prediction["masks"], dtype=bool)
    if masks.ndim != 3 or masks.shape[0] != count or min(masks.shape[1:]) <= 0:
        raise ValueError("Supplement masks must have original-image dimensions")
    if any(np.shape(prediction[name]) != (count,) for name in required - {"masks"}):
        raise ValueError("Supplement provenance lengths differ")

    is_supplement = np.asarray(prediction["is_supplement"], dtype=bool)
    hard_rows = np.flatnonzero(np.asarray(prediction["source"]) == "hard_verifier")
    if np.any(~is_supplement[hard_rows]) or np.any(labels[hard_rows] != 3):
        raise ValueError("Hard-verifier rows must be dress supplements")
    native_competitors = np.flatnonzero(~is_supplement & np.isin(labels, [1, 2]))
    regions = np.asarray(prediction["region_indices"])
    links = np.asarray(prediction["linked_baseline_indices"])
    formal = np.ones(count, dtype=bool)
    supplemental = np.zeros(count, dtype=bool)
    audit = []
    image_area = masks.shape[1] * masks.shape[2]

    for row_index in hard_rows:
        native_index = int(links[row_index])
        if not 0 <= native_index < count or is_supplement[native_index]:
            raise ValueError("Supplement source must reference a native instance")
        try:
            probability = float(probabilities[native_index])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Missing or invalid hard-verifier probability") from error
        if not np.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Hard-verifier probability must be finite and in [0, 1]")

        mask = masks[row_index]
        area = int(np.count_nonzero(mask))
        area_fraction = area / image_area
        competitors = native_competitors[native_competitors != native_index]
        if regions[row_index] >= 0:
            competitors = competitors[regions[competitors] != regions[row_index]]
        independent_iou = 0.0
        for competitor in competitors:
            intersection = np.count_nonzero(mask & masks[competitor])
            union = area + np.count_nonzero(masks[competitor]) - intersection
            independent_iou = max(independent_iou, intersection / max(1, union))

        decision, reason = "formal", "high_confidence"
        if not area:
            decision, reason = "filtered", "empty_mask"
        elif area_fraction < policy["min_area_fraction"]:
            decision, reason = "filtered", "small_area"
        elif (
            policy["max_independent_iou"] is not None
            and len(competitors)
            and independent_iou >= policy["max_independent_iou"]
        ):
            decision, reason = "filtered", "independent_upper_lower_overlap"
        elif probability < policy["high_confidence"]:
            decision, reason = "supplemental", "low_confidence"

        formal[row_index] = decision == "formal"
        supplemental[row_index] = decision == "supplemental"
        audit.append(
            dict(
                row_index=int(row_index),
                native_index=native_index,
                probability=probability,
                area_fraction=area_fraction,
                independent_iou=float(independent_iou),
                decision=decision,
                reason=reason,
            )
        )

    return (
        _select_rows(prediction, formal, count),
        _select_rows(prediction, supplemental, count),
        audit,
    )
