"""Admit extra linked dress hypotheses from frozen verifiers."""

import numpy as np

from multimodal_ecommerce.dress_guard_model import CONTAINMENT
from multimodal_ecommerce.dress_protected_output import FIELDS, append_dress_supplements

GEOMETRY_MARGIN = 0.10
SOURCE = "weighted_clip_admission"


def weighted_margins(probabilities, thresholds, *, openclip_weight=0.5):
    """Blend the signed distance from each verifier's frozen cutoff on [-1, 1]."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    thresholds = np.asarray(thresholds, dtype=np.float64)
    if (
        probabilities.ndim != 2
        or probabilities.shape[1] != 2
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
    ):
        raise ValueError("Expected two finite probabilities in [0, 1] per candidate")
    if thresholds.shape != (2,) or not np.all((thresholds > 0) & (thresholds < 1)):
        raise ValueError("Expected two verifier cutoffs in (0, 1)")
    if not 0 < openclip_weight < 1:
        raise ValueError("Both verifiers must have positive weight")
    difference = probabilities - thresholds
    widths = np.where(difference >= 0, 1 - thresholds, thresholds)
    return (difference / widths) @ np.array([openclip_weight, 1 - openclip_weight])


def fragment_flags(mask):
    """Flag strongly squat/short shapes or pieces separated across the waist."""
    rows = np.flatnonzero(mask.any(axis=1))
    if not len(rows):
        return []
    columns = np.flatnonzero(mask.any(axis=0))
    height, width = rows[-1] - rows[0] + 1, columns[-1] - columns[0] + 1
    flags = []
    if height <= 0.25 * mask.shape[0] and height <= 0.85 * width:
        flags.append("short_and_squat")
    if height >= 12:
        profile = mask[rows[0] : rows[-1] + 1].sum(axis=1)
        upper, waist, lower = np.array_split(profile, 3)
        side_width = min(upper.mean(), lower.mean())
        if side_width >= 0.15 * width:
            narrow = waist <= 0.08 * side_width
            span = max(2, int(np.ceil(0.10 * height)))
            if len(narrow) >= span:
                runs = np.convolve(narrow, np.ones(span, dtype=int), mode="valid")
                if np.any(runs == span):
                    flags.append("waist_gap")
    return flags


def _pending_decisions(ids, probabilities, thresholds, margins, prior_links, cutoff):
    passed = probabilities >= thresholds
    decisions = []
    for index, local_id in enumerate(ids):
        has_prior_link = local_id in prior_links
        reason = "eligible"
        if has_prior_link:
            reason = "previously_admitted"
        elif not passed[index].any():
            reason = "both_verifiers_below_threshold"
        elif margins[index] + 1e-12 < cutoff:
            reason = "weighted_cutoff"
        decisions.append(
            dict(
                local_id=int(local_id),
                weighted_margin=float(margins[index]),
                verifier_passed=passed[index].tolist(),
                accepted=bool(has_prior_link),
                reason=reason,
            )
        )
    return decisions


def _duplicate_reason(mask, area, existing, iou_threshold):
    overlaps = [(np.count_nonzero(mask & other), mass) for other, mass in existing]
    if any(intersection / area >= CONTAINMENT for intersection, _ in overlaps):
        return "containment"
    if any(
        intersection / (area + mass - intersection) >= iou_threshold
        for intersection, mass in overlaps
    ):
        return "mask_iou_dedup"
    return None


def admit_supplements(
    current,
    raw,
    local_ids,
    probabilities,
    thresholds,
    scores,
    *,
    openclip_weight=0.5,
    cutoff=0.0,
    geometry_guard=False,
    max_supplements=2,
    dress_dedup_iou=0.65,
):
    """Append candidates within the residual quota and keep the entire current prefix.

    Local IDs index the raw and original prediction rows. Scores are aligned to
    those IDs and already use the frozen score rule for new supplements.
    Decisions follow input order, with one final reason per candidate.
    """
    ids = np.asarray(local_ids)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    thresholds = np.asarray(thresholds, dtype=np.float64)
    expected_scores = np.asarray(scores, dtype=np.float64)
    margins = weighted_margins(
        probabilities, thresholds, openclip_weight=openclip_weight
    )
    if (
        ids.ndim != 1
        or (len(ids) and ids.dtype.kind not in "iu")
        or len(np.unique(ids)) != len(ids)
        or len(ids) != len(margins)
    ):
        raise ValueError(
            "Local IDs must be unique integers aligned to the verifier rows"
        )
    ids = ids.astype(np.int64, copy=False)
    if (
        expected_scores.shape != (len(ids),)
        or not np.isfinite(expected_scores).all()
        or np.any((expected_scores < 0) | (expected_scores > 1))
    ):
        raise ValueError("Expected one score in [0, 1] per local ID")
    if not 0 <= cutoff <= 1 or not 0 < dress_dedup_iou <= 1:
        raise ValueError("Invalid admission or dedup cutoff")
    if (
        isinstance(max_supplements, bool)
        or not isinstance(max_supplements, (int, np.integer))
        or max_supplements not in (0, 1, 2)
    ):
        raise ValueError("The supplement quota must be 0, 1, or 2")

    count = len(current["labels"])
    native_count = len(raw["labels"])
    existing_count = count - native_count
    if (
        not 0 <= existing_count <= max_supplements
        or not np.array_equal(
            current["is_supplement"], np.arange(count) >= native_count
        )
        or not np.array_equal(current["labels"][:native_count], raw["labels"])
        or np.any(current["labels"][native_count:] != 3)
    ):
        raise ValueError(
            "Expected all original rows followed by retained dress supplements"
        )
    if (
        np.any(ids < 0)
        or np.any(ids >= native_count)
        or not np.isin(raw["labels"][ids], (1, 2)).all()
    ):
        raise ValueError("Local IDs must point to existing upper/lower predictions")

    prior_links = set(current["linked_baseline_indices"][native_count:].tolist())
    decisions = _pending_decisions(
        ids, probabilities, thresholds, margins, prior_links, cutoff
    )
    eligible = [
        i for i, decision in enumerate(decisions) if decision["reason"] == "eligible"
    ]
    if not eligible:
        return current, decisions

    eligible.sort(key=lambda i: (-margins[i], -expected_scores[i], ids[i]))
    current_dresses = current["masks"][current["labels"] == 3]
    existing = [(mask, np.count_nonzero(mask)) for mask in current_dresses]
    selected = []
    available = max_supplements - existing_count
    for i in eligible:
        decision = decisions[i]
        mask = raw["masks"][ids[i]]
        area = np.count_nonzero(mask)
        if not area:
            decision["reason"] = "empty_mask"
            continue
        if geometry_guard and margins[i] <= cutoff + GEOMETRY_MARGIN:
            flags = fragment_flags(mask)
            if flags:
                decision.update(reason="geometry_guard", geometry_flags=flags)
                continue
        duplicate = _duplicate_reason(mask, area, existing, dress_dedup_iou)
        if duplicate:
            decision["reason"] = duplicate
        elif len(selected) == available:
            decision["reason"] = "quota"
        else:
            decision.update(reason="weighted_admitted", accepted=True)
            selected.append(i)
            existing.append((mask, area))

    if not selected:
        return current, decisions
    chosen = ids[selected]
    if any(
        not np.array_equal(raw[key][chosen], current[key][chosen])
        for key in ("boxes", "masks")
    ):
        raise ValueError("A weighted candidate differs from its linked native geometry")
    incoming = {field: raw[field][chosen] for field in FIELDS}
    incoming.update(
        labels=np.full(len(chosen), 3, dtype=raw["labels"].dtype),
        scores=expected_scores[selected],
    )
    appended = append_dress_supplements(
        current,
        incoming,
        source=SOURCE,
        linked_baseline_indices=chosen,
        max_supplements=available,
        dress_mask_iou_threshold=dress_dedup_iou,
    )
    if len(appended["labels"]) != count + len(selected):
        raise ValueError("Admission and output deduplication selected different masks")
    ordered = appended["source_indices"][count:].copy()
    appended["source_indices"][count:] = chosen[ordered]
    for key in appended.keys() - set(FIELDS):
        appended[key] = np.concatenate((current[key], appended[key][count:]))
    if "verifier_probabilities" in current:
        appended["verifier_probabilities"] = np.concatenate(
            (
                current["verifier_probabilities"],
                probabilities[np.asarray(selected)[ordered]],
            ),
        )
    return dict(current, **appended), decisions
