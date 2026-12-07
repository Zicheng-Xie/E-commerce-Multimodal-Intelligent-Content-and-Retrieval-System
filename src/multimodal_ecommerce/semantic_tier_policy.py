"""Apply explicit dress semantics while preserving native clothing predictions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from multimodal_ecommerce.dress_supplement_tiers import _select_rows


def _evidence(values, ids, name):
    if isinstance(values, Mapping):
        return {int(index): values.get(int(index)) for index in ids}
    rows = np.asarray(values)
    if rows.shape != (len(ids),):
        raise ValueError(name + " must align with the candidate indices")
    return dict(zip(ids.tolist(), rows.tolist(), strict=True))


def _margin(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _teacher(value):
    if value in ("dress", "non_dress", "uncertain"):
        return value
    return "invalid"


def _append(prediction, original, ids, scores):
    if not ids:
        return prediction
    count = len(original["labels"])
    ids = np.asarray(ids, dtype=np.int64)
    result = {}
    for name, source in original.items():
        rows = prediction[name]
        if (
            not isinstance(source, np.ndarray)
            or not source.ndim
            or len(source) != count
        ):
            result[name] = rows
            continue
        additions = source[ids].copy()
        if name == "labels":
            additions[:] = 3
        elif name == "scores":
            additions[:] = scores
        elif name == "is_supplement":
            additions[:] = True
        elif name in ("source_indices", "linked_baseline_indices"):
            additions[:] = ids
        elif name == "source":
            dtype = np.result_type(rows.dtype, np.asarray("semantic_v3").dtype)
            additions = np.full(len(ids), "semantic_v3", dtype=dtype)
            rows = rows.astype(dtype, copy=False)
        result[name] = np.concatenate((rows, additions))
    return result


def _duplicate(mask, dress_masks):
    area = int(np.count_nonzero(mask))
    if not area:
        return None
    for index, existing in dress_masks:
        intersection = int(np.count_nonzero(mask & existing))
        union = area + int(np.count_nonzero(existing)) - intersection
        if intersection / area >= 0.8 or intersection / max(1, union) >= 0.5:
            return int(index)
    return None


def partition(
    current: dict[str, Any],
    candidate_ids: np.ndarray,
    margins: Mapping[int, float] | Sequence[float],
    teacher_labels: Mapping[int, str] | Sequence[str],
    raw_supp_scores: Mapping[int, float] | Sequence[float],
    threshold: float,
    cap: int = 2,
    *,
    allow_new: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Partition current hard additions and optional rejected-region hypotheses.

    Args:
        current: Adopted native predictions and their existing supplement provenance.
        candidate_ids: Native upper/lower source indices with cached semantic evidence.
        margins: Dress minus other semantic margins, indexed by native source.
        teacher_labels: Two-prompt consensus labels, dress/non_dress/uncertain.
        raw_supp_scores: Existing dress-scoring function output for each native source.
        threshold: Nonnegative absolute semantic difference required to act.
        cap: Total formal supplements per image, either two or four.
        allow_new: Whether to consider new hypotheses beyond already admitted hard rows.

    Returns:
        Formal predictions, separate supplemental hypotheses and JSON-safe decisions.
        Missing evidence retains an existing hard row and keeps a new hypothesis in
        the supplemental output, with an explicit evidence-failure reason.
    """
    if isinstance(cap, bool) or cap not in (2, 4):
        raise ValueError("Semantic supplement cap must be two or four")
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Semantic threshold must be finite and nonnegative")
    required = {
        "labels",
        "scores",
        "boxes",
        "masks",
        "is_supplement",
        "source",
        "source_indices",
        "linked_baseline_indices",
        "region_indices",
    }
    if not required <= current.keys():
        raise ValueError("Semantic partition requires complete prediction provenance")
    labels = np.asarray(current["labels"])
    count = len(labels)
    supplements = np.asarray(current["is_supplement"], dtype=bool)
    n = int(np.count_nonzero(~supplements))
    masks = np.asarray(current["masks"], dtype=bool)
    ids = np.asarray(candidate_ids)
    if (
        masks.ndim != 3
        or len(masks) != count
        or min(masks.shape[1:]) <= 0
        or current["boxes"].shape != (count, 4)
        or any(np.shape(current[k]) != (count,) for k in required - {"boxes", "masks"})
        or not np.array_equal(supplements, np.arange(count) >= n)
        or ids.ndim != 1
        or not np.issubdtype(ids.dtype, np.integer)
        or len(set(ids.tolist())) != len(ids)
        or np.any(ids < 0)
        or np.any(ids >= n)
        or np.any(~np.isin(labels[ids], (1, 2)))
    ):
        raise ValueError(
            "Semantic candidate indices and native provenance do not align"
        )
    links = np.asarray(current["linked_baseline_indices"])
    if (
        np.any(links[n:] < 0)
        or np.any(links[n:] >= n)
        or len(set(links[n:].tolist())) != count - n
        or np.any(labels[n:] != 3)
    ):
        raise ValueError("Existing supplement links must be unique native sources")
    hard_rows = np.flatnonzero(np.asarray(current["source"]) == "hard_verifier")
    if np.any(~supplements[hard_rows]):
        raise ValueError("Only supplement rows may be marked as hard-verifier output")
    margin_values = _evidence(margins, ids, "Semantic margins")
    teacher_values = _evidence(teacher_labels, ids, "Teacher consensus")
    score_values = _evidence(raw_supp_scores, ids, "Supplement scores")
    keep = np.ones(count, dtype=bool)
    side = np.zeros(count, dtype=bool)
    audit = []

    for row in hard_rows:
        source = int(links[row])
        margin = _margin(margin_values.get(source))
        teacher = _teacher(teacher_values.get(source))
        rejected = margin is not None and margin < -threshold and teacher == "non_dress"
        keep[row], side[row] = not rejected, rejected
        reason = "semantic_non_dress" if rejected else "retain_current"
        failed = margin is None or teacher == "invalid"
        if failed:
            reason = "evidence_failed_retain_current"
        elif teacher == "uncertain":
            reason = "uncertain_retain_current"
        audit.append(
            dict(
                native_index=source,
                row_index=int(row),
                kind="existing",
                margin=margin,
                teacher_label=teacher,
                evidence_failed=failed,
                decision="supplemental" if rejected else "formal",
                reason=reason,
                final_score=float(current["scores"][row]),
            )
        )

    occupied = int(np.count_nonzero(supplements & keep))
    if occupied > cap:
        raise ValueError(
            "Supplement cap cannot discard a protected existing prediction"
        )
    formal = _select_rows(current, keep, count)
    supplemental = _select_rows(current, side, count)
    if not allow_new:
        return formal, supplemental, audit

    existing_links = set(links[n:].tolist())
    new_ids = [int(index) for index in ids if int(index) not in existing_links]

    # Missing evidence ranks last and remains a supplemental hypothesis.
    def order(index):
        margin, score = _margin(margin_values.get(index)), _margin(
            score_values.get(index)
        )
        return (
            -(margin if margin is not None else -np.inf),
            -(score if score is not None else -np.inf),
            index,
        )

    native_dress = [(int(i), masks[i]) for i in np.flatnonzero(labels[:n] == 3)]
    kept_dress = [(int(links[i]), masks[i]) for i in np.flatnonzero(supplements & keep)]
    accepted, accepted_scores, deferred, deferred_scores = [], [], [], []
    for index in sorted(new_ids, key=order):
        margin = _margin(margin_values.get(index))
        teacher = _teacher(teacher_values.get(index))
        score = _margin(score_values.get(index))
        score_valid = score is not None and 0 <= score <= 1
        failed = margin is None or teacher == "invalid" or not score_valid
        admitted, reason, duplicate = False, "semantic_not_confirmed", None
        if failed:
            reason = "evidence_failed_new_candidate"
        elif teacher == "uncertain":
            reason = "teacher_uncertain"
        elif teacher == "dress" and margin > threshold:
            if not masks[index].any():
                reason = "empty_mask"
            else:
                duplicate = _duplicate(masks[index], native_dress + kept_dress)
                if duplicate is not None:
                    reason = "duplicate_dress_mask"
                elif occupied >= cap:
                    reason = "supplement_cap"
                else:
                    admitted, reason = True, "semantic_dress_confirmed"
        final_score = float(score if score_valid else current["scores"][index])
        if admitted:
            occupied += 1
            accepted.append(index)
            accepted_scores.append(final_score)
            kept_dress.append((index, masks[index]))
        else:
            deferred.append(index)
            deferred_scores.append(final_score)
        audit.append(
            dict(
                native_index=index,
                row_index=None,
                kind="new",
                margin=margin,
                teacher_label=teacher,
                evidence_failed=failed,
                decision="formal" if admitted else "supplemental",
                reason=reason,
                final_score=final_score,
                duplicate_of=duplicate,
            )
        )
    return (
        _append(formal, current, accepted, accepted_scores),
        _append(supplemental, current, deferred, deferred_scores),
        audit,
    )
