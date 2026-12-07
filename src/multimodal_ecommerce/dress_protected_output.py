"""Emit dress hypotheses without changing any retained v4 prediction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from multimodal_ecommerce.grounded_segmentation import validate_prediction

FIELDS = ("labels", "boxes", "masks", "scores")


def _canonical(prediction: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    fields = {key: np.asarray(prediction[key]) for key in FIELDS}
    if fields["labels"].ndim != 1 or fields["labels"].dtype.kind not in "iu":
        raise ValueError("Expected one integer class per prediction")
    if fields["masks"].ndim != 3 or fields["masks"].dtype != bool:
        raise ValueError("Expected native N x H x W boolean masks")
    if min(fields["masks"].shape[1:]) < 1:
        raise ValueError("Invalid original-image shape")
    for key in ("boxes", "scores"):
        if fields[key].dtype.kind not in "fiu":
            raise ValueError(f"Expected real numeric {key}")
    validate_prediction(fields, fields["masks"].shape[1:])
    return fields


def _same_bytes(before: np.ndarray, after: np.ndarray) -> bool:
    return (
        before.dtype == after.dtype
        and before.shape == after.shape
        and before.tobytes(order="C") == after.tobytes(order="C")
    )


def assert_protected_output(
    baseline: Mapping[str, np.ndarray], result: Mapping[str, np.ndarray]
) -> None:
    """Require byte-exact arrays in the original upper/lower relative order."""
    old, new = _canonical(baseline), _canonical(result)
    old_keep, new_keep = old["labels"] != 3, new["labels"] != 3
    for key in FIELDS:
        if not _same_bytes(old[key][old_keep], new[key][new_keep]):
            raise ValueError(f"Protected upper/lower predictions changed: {key}")


def _merge(
    base: dict[str, np.ndarray],
    incoming: dict[str, np.ndarray],
    keep_base: np.ndarray,
    keep_incoming: np.ndarray,
    sources: np.ndarray,
    links: np.ndarray,
) -> dict[str, np.ndarray]:
    if base["masks"].shape[1:] != incoming["masks"].shape[1:]:
        raise ValueError("The baseline and dress masks must share the same image dimensions")

    result = {}
    for key in FIELDS:
        original = base[key][keep_base]
        supplement = incoming[key][keep_incoming]
        # Match the persisted v4 array representation so baseline rows stay byte-exact.
        if key in ("scores", "boxes") and original.dtype.kind in "iu":
            if not np.array_equal(supplement, supplement.astype(original.dtype)):
                raise ValueError(f"Dress {key} cannot be represented in the baseline dtype")
        result[key] = np.concatenate((original, supplement.astype(original.dtype, copy=False)))

    count = len(keep_base)
    added_links = links[keep_incoming]
    new_regions = len(base["labels"]) + np.arange(len(keep_incoming), dtype=np.int64)
    result.update(
        is_supplement=np.r_[np.zeros(count, dtype=bool), np.ones(len(keep_incoming), dtype=bool)],
        source=np.r_[np.full(count, "v4"), sources[keep_incoming]],
        source_indices=np.r_[keep_base, keep_incoming],
        linked_baseline_indices=np.r_[np.full(count, -1, dtype=np.int64), added_links],
        region_indices=np.r_[keep_base, np.where(added_links >= 0, added_links, new_regions)],
    )
    assert_protected_output(base, result)
    return result


def _links_and_sources(
    base: dict[str, np.ndarray],
    incoming: dict[str, np.ndarray],
    source: str | Sequence[str],
    linked_baseline_indices: Sequence[int] | np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    count = len(incoming["labels"])
    if isinstance(source, str):
        if not source:
            raise ValueError("Expected a nonempty candidate source")
        sources = np.full(count, source)
    else:
        values = list(source)
        if len(values) != count or any(not isinstance(value, str) or not value for value in values):
            raise ValueError("Expected one nonempty source string per incoming prediction")
        sources = np.asarray(values, dtype=str)

    if linked_baseline_indices is not None:
        links = np.asarray(linked_baseline_indices)
        if (links.shape != (count,) or (count and links.dtype.kind not in "iu")
                or np.any(links < -1) or np.any(links >= len(base["labels"]))):
            raise ValueError("Expected valid v4 indices or -1 for unlinked candidates")
        return links.astype(np.int64, copy=False), sources

    links = np.full(count, -1, dtype=np.int64)
    protected = np.flatnonzero(base["labels"] != 3)
    for j in np.flatnonzero(incoming["labels"] == 3):
        mask = incoming["masks"][j]
        if mask.any():
            links[j] = next(
                (i for i in protected if np.array_equal(mask, base["masks"][i])),
                -1,
            )
    return links, sources


def _mask_iou(mask: np.ndarray, area: int, other: np.ndarray, other_area: int) -> float:
    intersection = np.count_nonzero(mask & other)
    return intersection / (area + other_area - intersection)


def append_dress_supplements(
    baseline: Mapping[str, np.ndarray],
    candidates: Mapping[str, np.ndarray],
    *,
    source: str | Sequence[str] = "region_verifier",
    linked_baseline_indices: Sequence[int] | np.ndarray | None = None,
    max_supplements: int = 2,
    dress_mask_iou_threshold: float = 0.65,
) -> dict[str, np.ndarray]:
    """Append native dress masks after all v4 rows, with stable, dress-only dedup.

    Candidate rows already passed the dress verifier. We keep at most two
    nonempty masks, highest score first and source row order on ties. Only
    existing dresses and previously selected additions participate in duplicate
    suppression; a protected upper/lower mask may carry a linked dress
    hypothesis. `source_indices` indexes the supplied baseline or candidate
    prediction as appropriate, and
    `region_indices` groups hypotheses that share a v4 region. When links are
    omitted, exact matching of nonempty masks infers a v4 region link.
    """
    if isinstance(max_supplements, bool) or not isinstance(max_supplements, (int, np.integer)):
        raise ValueError("The supplement quota must be 0, 1, or 2")
    if not 0 <= max_supplements <= 2:
        raise ValueError("The supplement quota must be 0, 1, or 2")
    if not 0 < dress_mask_iou_threshold <= 1:
        raise ValueError("The duplicate mask IoU threshold must lie in (0, 1]")
    base, incoming = _canonical(baseline), _canonical(candidates)
    if base["masks"].shape[1:] != incoming["masks"].shape[1:]:
        raise ValueError("The baseline and dress masks must share the same image dimensions")
    links, sources = _links_and_sources(base, incoming, source, linked_baseline_indices)
    dresses = base["masks"][base["labels"] == 3] if max_supplements else ()
    dress_masks = [(mask, int(np.count_nonzero(mask))) for mask in dresses]
    selected = []
    used_regions = set()
    dress_rows = np.flatnonzero(incoming["labels"] == 3)
    scores = incoming["scores"][dress_rows].astype(np.float64, copy=False)
    for j in dress_rows[np.argsort(-scores, kind="stable")]:
        if len(selected) == max_supplements:
            break
        link = links[j]
        if link >= 0 and link in used_regions:
            continue
        mask = incoming["masks"][j]
        area = int(np.count_nonzero(mask))
        if area == 0 or any(
            _mask_iou(mask, area, existing, existing_area) >= dress_mask_iou_threshold
            for existing, existing_area in dress_masks
        ):
            continue
        selected.append(j)
        dress_masks.append((mask, area))
        if link >= 0:
            used_regions.add(link)

    result = _merge(base, incoming, np.arange(len(base["labels"]), dtype=np.int64),
                    np.asarray(selected, dtype=np.int64), sources, links)
    for key in FIELDS:
        if not _same_bytes(base[key], result[key][:len(base["labels"])]):
            raise ValueError(f"Baseline predictions changed on append: {key}")
    return result


def splice_dress_control(
    baseline: Mapping[str, np.ndarray], dress_prediction: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Historical positive control with v4 upper/lower and all alternate dresses.

    This control does not apply the verifier or supplement quota. It measures
    the class isolation above with the original whole-image dress predictions.
    """
    base, incoming = _canonical(baseline), _canonical(dress_prediction)
    links, sources = _links_and_sources(base, incoming, "dress_control", None)
    return _merge(base, incoming, np.flatnonzero(base["labels"] != 3),
                  np.flatnonzero(incoming["labels"] == 3), sources, links)
