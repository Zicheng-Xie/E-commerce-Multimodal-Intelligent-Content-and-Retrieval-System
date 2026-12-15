"""Image-only mask-quality decisions with immutable parent geometry.

This experimental policy re-scores dress rows and may append new dress copies of
native upper/lower regions. It never reads annotations, image IDs, or cohort names
to decide which result to retain. Scores are ranking values, not calibrated
probabilities.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

_REQUIRED = {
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
_BRANCH_ORDER = {"G0": 0, "R1": 1, "R2": 2}
_CAP = 2


def _number(value):
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _copy_prediction(prediction):
    return {
        k: value.copy() if isinstance(value, np.ndarray) else value
        for k, value in prediction.items()
    }


def _current(prediction):
    if not isinstance(prediction, Mapping) or not _REQUIRED <= prediction.keys():
        raise ValueError("Joint quality requires complete parent provenance")
    if any(not isinstance(prediction[k], np.ndarray) for k in _REQUIRED):
        raise ValueError("Parent prediction fields must be NumPy arrays")
    labels, masks = prediction["labels"], prediction["masks"]
    count = len(labels)
    if (
        labels.shape != (count,)
        or not np.issubdtype(labels.dtype, np.integer)
        or np.any(~np.isin(labels, (1, 2, 3)))
        or masks.dtype != np.bool_
        or masks.ndim != 3
        or len(masks) != count
        or min(masks.shape[1:]) <= 0
        or prediction["boxes"].shape != (count, 4)
        or prediction["is_supplement"].dtype != np.bool_
        or any(prediction[k].shape != (count,) for k in _REQUIRED - {"boxes", "masks"})
        or not np.issubdtype(prediction["scores"].dtype, np.floating)
    ):
        raise ValueError("Parent prediction dimensions or dtypes differ")
    scores, boxes = prediction["scores"], prediction["boxes"]
    h, w = masks.shape[1:]
    if (
        not np.isfinite(scores).all()
        or np.any((scores < 0) | (scores > 1))
        or not np.isfinite(boxes).all()
        or np.any(boxes[:, :2] < 0)
        or np.any(boxes[:, [0, 2]] > w)
        or np.any(boxes[:, [1, 3]] > h)
        or np.any(boxes[:, 2:] <= boxes[:, :2])
    ):
        raise ValueError("Parent scores or original-image coordinates are invalid")
    supplements = prediction["is_supplement"]
    native = int(np.count_nonzero(~supplements))
    links = prediction["linked_baseline_indices"]
    if (
        not np.array_equal(supplements, np.arange(count) >= native)
        or not np.issubdtype(links.dtype, np.integer)
        or np.any(links[native:] < 0)
        or np.any(links[native:] >= native)
        or np.any(labels[native:] != 3)
        or len(set(map(int, links[native:]))) != count - native
    ):
        raise ValueError("Parent supplement links must be unique native sources")
    if count - native > _CAP:
        raise ValueError("Parent supplements exceed the frozen two-instance cap")
    for key in ("source_indices", "region_indices"):
        if not np.issubdtype(prediction[key].dtype, np.integer):
            raise ValueError("Parent source indices must be integers")
    if prediction["source"].dtype.kind not in ("U", "S"):
        raise ValueError("Parent source labels must be non-object string arrays")
    return count, native


def _pool(current, pool, quality, native):
    if (
        not isinstance(pool, Mapping)
        or not {"ids", "branches", "masks", "boxes", "raw_supplement_scores"}
        <= pool.keys()
    ):
        raise ValueError("Joint candidate pool is incomplete")
    ids, branches = np.asarray(pool["ids"]), np.asarray(pool["branches"])
    masks, boxes, quality = (
        np.asarray(pool["masks"]),
        np.asarray(pool["boxes"]),
        np.asarray(quality),
    )
    count = len(ids)
    if (
        ids.shape != (count,)
        or not np.issubdtype(ids.dtype, np.integer)
        or np.any(ids < 0)
        or np.any(ids >= native)
        or branches.shape != (count,)
        or any(str(v) not in _BRANCH_ORDER for v in branches)
        or len({(int(i), str(b)) for i, b in zip(ids, branches, strict=True)}) != count
        or masks.dtype != np.bool_
        or masks.shape != (count, *current["masks"].shape[1:])
        or boxes.shape != (count, 4)
        or not np.isfinite(boxes).all()
        or quality.shape != (count, 3)
        or not np.isfinite(quality).all()
        or np.any((quality < 0) | (quality > 1))
        or np.any(quality[:, 2] > quality[:, 1])
    ):
        raise ValueError("Joint quality evidence is invalid or misaligned")
    if not np.array_equal(boxes, current["boxes"][ids]):
        raise ValueError("Joint mask branches must retain original native boxes")
    if not isinstance(pool["raw_supplement_scores"], Mapping):
        raise ValueError("Raw supplement scores require explicit native-source keys")
    if count:
        # G0 is used to re-score an existing row. Its actual geometry must be
        # the saved native geometry, not a refinement disguised as the baseline.
        base = branches == "G0"
        if not np.array_equal(masks[base], current["masks"][ids[base]]):
            raise ValueError("G0 masks must match saved native geometry")
    return ids.astype(np.int64, copy=False), branches.astype(str), masks, quality


def _duplicate(mask, existing):
    area = int(mask.sum())
    for row_index, previous in existing:
        intersection = int(np.count_nonzero(mask & previous))
        union = area + int(previous.sum()) - intersection
        if intersection / area >= 0.8 or intersection / max(1, union) >= 0.5:
            return int(row_index)
    return None


def _append_rows(prediction, original, candidates):
    """Copy native row metadata; only dress class, score, geometry and links differ."""
    if not candidates:
        return prediction
    native_ids = np.asarray([c["native_index"] for c in candidates], np.int64)
    count = len(original["labels"])
    result = {}
    for name, original_values in original.items():
        values = prediction[name]
        if (
            not isinstance(original_values, np.ndarray)
            or not original_values.ndim
            or len(original_values) != count
        ):
            result[name] = values
            continue
        new = original_values[native_ids].copy()
        if name == "labels":
            new[:] = 3
        elif name == "scores":
            new[:] = [c["final_score"] for c in candidates]
        elif name == "masks":
            new = np.stack([c["mask"] for c in candidates])
        elif name == "boxes":
            # Refiner inputs can describe broad context; detector evidence stays
            # the original native box rather than the extent of a new mask.
            new = original_values[native_ids].copy()
        elif name == "is_supplement":
            new[:] = True
        elif name in ("source_indices", "linked_baseline_indices"):
            new[:] = native_ids
        elif name == "source":
            label = b"joint_quality" if values.dtype.kind == "S" else "joint_quality"
            dtype = np.result_type(values.dtype, np.asarray(label).dtype)
            values = values.astype(dtype, copy=False)
            new = np.full(len(candidates), label, dtype=dtype)
        result[name] = np.concatenate((values, new))
    return result


def apply_quality(
    current: dict[str, Any],
    pool: dict[str, Any],
    quality: np.ndarray,
    threshold: float,
    teacher_labels: Mapping[int, str],
    margins: Mapping[int, float],
) -> tuple[dict, dict, list[dict]]:
    """Select image-only quality hypotheses while retaining every parent row.

    ``quality`` columns are predicted IoU, P(IoU>=.5), P(IoU>=.75).
    Existing dresses use G0 quality and keep their masks. New upper/lower source
    copies require positive semantic margin, a completed ``dress`` review, and
    the chosen mask's P(IoU>=.5) at least ``threshold``. A maximum of two total
    supplement rows and mask deduplication apply only to additions.

    Pool identity and semantic review caches must be validated by the caller.
    Teacher labels refer to the original reviewed region; this function does
    not misrepresent them as new visual reviews of a refined mask.
    """
    cutoff = _number(threshold)
    if cutoff is None or not 0 <= cutoff <= 1:
        raise ValueError("Admission threshold must be a finite probability")
    if not isinstance(teacher_labels, Mapping) or not isinstance(margins, Mapping):
        raise ValueError("Visual and semantic evidence require native-source mappings")
    count, native = _current(current)
    ids, branches, masks, quality = _pool(current, pool, quality, native)
    formal = _copy_prediction(current)
    side = {
        k: (
            v[:0].copy()
            if isinstance(v, np.ndarray) and v.ndim and len(v) == count
            else v
        )
        for k, v in current.items()
    }
    audit = []
    by_source = {}
    baseline = {}
    for j, (index, branch) in enumerate(zip(ids, branches, strict=True)):
        by_source.setdefault(int(index), []).append(j)
        if branch == "G0":
            baseline[int(index)] = j
    for row in np.flatnonzero(current["labels"] == 3):
        index = (
            int(current["linked_baseline_indices"][row])
            if current["is_supplement"][row]
            else int(row)
        )
        j = baseline.get(index)
        score = float(current["scores"][row])
        if j is not None:
            formal["scores"][row] = 0.5 * score + 0.5 * float(quality[j, 0])
        audit.append(
            dict(
                kind="existing",
                row_index=int(row),
                native_index=index,
                mask_branch="G0" if j is not None else None,
                decision="formal",
                reason=(
                    "quality_rescore"
                    if j is not None
                    else "missing_g0_keep_parent_score"
                ),
                original_score=score,
                final_score=float(formal["scores"][row]),
                predicted_iou=float(quality[j, 0]) if j is not None else None,
            )
        )

    existing_links = set(
        map(int, current["linked_baseline_indices"][current["is_supplement"]])
    )
    proposals = []
    for index, positions in by_source.items():
        if current["labels"][index] not in (1, 2) or index in existing_links:
            continue
        j = min(
            positions,
            key=lambda pos: (-float(quality[pos, 0]), _BRANCH_ORDER[branches[pos]]),
        )
        raw_score = _number(pool["raw_supplement_scores"].get(index))
        margin = _number(margins.get(index))
        teacher = teacher_labels.get(index)
        score = (
            0.5 * raw_score + 0.5 * float(quality[j, 0])
            if raw_score is not None and 0 <= raw_score <= 1
            else None
        )
        proposals.append(
            dict(
                native_index=index,
                position=j,
                mask=masks[j],
                branch=str(branches[j]),
                raw_score=raw_score,
                margin=margin,
                teacher_label=teacher if isinstance(teacher, str) else None,
                predicted_iou=float(quality[j, 0]),
                p50=float(quality[j, 1]),
                p75=float(quality[j, 2]),
                final_score=score,
            )
        )
    proposals.sort(
        key=lambda p: (
            -(p["final_score"] if p["final_score"] is not None else -np.inf),
            p["native_index"],
        )
    )
    occupied = int(current["is_supplement"].sum())
    dresses = [
        (int(i), current["masks"][i]) for i in np.flatnonzero(current["labels"] == 3)
    ]
    accepted, deferred = [], []
    for proposal in proposals:
        duplicate = None
        if (
            proposal["final_score"] is None
            or proposal["margin"] is None
            or proposal["teacher_label"] not in ("dress", "non_dress", "uncertain")
        ):
            reason = "missing_or_invalid_source_evidence"
        elif proposal["margin"] <= 0:
            reason = "semantic_margin_not_positive"
        elif proposal["teacher_label"] != "dress":
            reason = "original_region_not_verified_dress"
        elif proposal["p50"] < cutoff:
            reason = "mask_quality_below_threshold"
        elif not proposal["mask"].any():
            reason = "empty_mask"
        else:
            duplicate = _duplicate(proposal["mask"], dresses)
            if duplicate is not None:
                reason = "duplicate_dress_mask"
            elif occupied >= _CAP:
                reason = "supplement_cap"
            else:
                reason = "quality_dress_confirmed"
        admitted = reason == "quality_dress_confirmed"
        if admitted:
            accepted.append(proposal)
            dresses.append((count + len(accepted) - 1, proposal["mask"]))
            occupied += 1
        else:
            if proposal["final_score"] is None:
                proposal["final_score"] = float(
                    current["scores"][proposal["native_index"]]
                )
            deferred.append(proposal)
        event = {
            key: value
            for key, value in proposal.items()
            if key not in ("mask", "position", "branch")
        }
        event.update(
            kind="new",
            row_index=None,
            mask_branch=proposal["branch"],
            decision="formal" if admitted else "supplemental",
            reason=reason,
            duplicate_of=duplicate,
            original_region_review=True,
            refined_mask_new_teacher_review=False,
        )
        audit.append(event)
    formal = _append_rows(formal, current, accepted)
    side = _append_rows(side, current, deferred)

    # This assertion covers arbitrary row-aligned extension fields as well as
    # the canonical arrays; only parent dress scores may differ.
    for key, old in current.items():
        if isinstance(old, np.ndarray) and old.ndim and len(old) == count:
            expected = old.copy()
            if key == "scores":
                expected[current["labels"] == 3] = formal[key][:count][
                    current["labels"] == 3
                ]
            if not np.array_equal(formal[key][:count], expected):
                raise ValueError("Joint quality changed protected parent rows")
    return formal, side, audit
