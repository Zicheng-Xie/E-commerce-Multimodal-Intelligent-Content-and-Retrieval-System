"""Append isolated dress detections after the frozen Module 3 predictions."""

import numpy as np

from multimodal_ecommerce.dress_guard_model import CONTAINMENT
from multimodal_ecommerce.dress_protected_output import FIELDS, append_dress_supplements
from multimodal_ecommerce.grounded_segmentation import validate_prediction

PHRASE_VOTE_CUTOFF = 0.25


def _peers(current, ids):
    return [
        (int(i), current["masks"][i], np.count_nonzero(current["masks"][i]))
        for i in ids
    ]


def _duplicate(mask, area, peers, threshold, *, dress):
    for index, peer, peer_area in peers:
        intersection = np.count_nonzero(mask & peer)
        if dress and intersection / area >= CONTAINMENT:
            return dict(reason="dress_containment", duplicate_of=index)
        if intersection / (area + peer_area - intersection) >= threshold:
            reason = "dress_mask_iou" if dress else "native_mask_iou_gate"
            return dict(reason=reason, duplicate_of=index)
    return None


def _validate_inputs(current, prediction, max_supplements):
    count = len(current["labels"])
    flags = np.asarray(current["is_supplement"])
    flags_valid = flags.shape == (count,) and flags.dtype == np.bool_
    occupied = int(np.count_nonzero(flags))
    if (
        not flags_valid
        or occupied > max_supplements
        or np.any(flags & (current["labels"] != 3))
        or np.any(flags[:-1] & ~flags[1:])
    ):
        raise ValueError("Expected all native rows before the frozen dress supplements")
    validate_prediction(prediction, current["masks"].shape[1:])
    labels = prediction["labels"]
    lookups = np.asarray(prediction["phrases"])
    alias_scores = np.asarray(prediction["alias_scores"])
    if np.any(labels != 3) or prediction["masks"].dtype != np.bool_:
        raise ValueError(
            "Isolated prompt proposals require dress labels and Boolean masks"
        )
    if (
        lookups.shape != labels.shape
        or lookups.dtype.kind != "U"
        or np.any(np.char.strip(lookups) == "")
    ):
        raise ValueError("Expected one nonempty winning phrase per prompt proposal")
    if (
        alias_scores.shape != (len(labels), 3)
        or not np.isfinite(alias_scores).all()
        or np.any((alias_scores < 0) | (alias_scores > 1))
    ):
        raise ValueError("Expected three aligned prompt confidence scores per proposal")
    return flags, occupied


def append_prompt_supplements(
    current,
    prediction,
    *,
    min_confidence=0.25,
    novel_only=False,
    min_phrase_votes=1,
    max_supplements=2,
    dress_dedup_iou=0.65,
):
    """Keep the exact frozen prefix and append up to the unused dress quota.

    Each proposal retains its detector score and winning phrase. With
    `novel_only`, a near-identical original upper or lower mask can veto the
    new proposal as well. Prompt rows stay unlinked even when their geometry
    resembles an existing non-dress row. Trace follows the capture row order.
    """
    if (
        isinstance(max_supplements, bool)
        or not isinstance(max_supplements, (int, np.integer))
        or max_supplements not in (0, 1, 2)
    ):
        raise ValueError("The supplement quota must be 0, 1, or 2")
    if (
        isinstance(min_phrase_votes, bool)
        or not isinstance(min_phrase_votes, (int, np.integer))
        or min_phrase_votes not in (1, 2, 3)
    ):
        raise ValueError("The minimum phrase vote count must be 1, 2, or 3")
    if not 0 <= min_confidence <= 1 or not 0 < dress_dedup_iou <= 1:
        raise ValueError("Invalid prompt confidence or dedup cutoff")
    flags, occupied = _validate_inputs(current, prediction, max_supplements)
    scores = prediction["scores"]
    votes = (prediction["alias_scores"] >= PHRASE_VOTE_CUTOFF).sum(axis=1)
    available = max_supplements - occupied
    count = len(current["labels"])
    native = (
        _peers(current, np.flatnonzero(~flags & (current["labels"] != 3)))
        if novel_only
        else []
    )
    dress = _peers(current, np.flatnonzero(current["labels"] == 3))
    trace = [
        dict(
            prompt_index=i,
            phrase=str(phrase),
            prompt_score=float(scores[i]),
            phrase_votes=int(votes[i]),
            accepted=False,
        )
        for i, phrase in enumerate(prediction["phrases"])
    ]
    confidence_ok = scores >= min_confidence
    selected = []
    for i in np.argsort(-scores.astype(np.float64, copy=False), kind="stable"):
        entry = trace[i]
        if not confidence_ok[i]:
            entry["reason"] = "below_confidence"
            continue
        if votes[i] < min_phrase_votes:
            entry["reason"] = "insufficient_phrase_votes"
            continue
        mask = prediction["masks"][i]
        area = np.count_nonzero(mask)
        if not area:
            entry["reason"] = "empty_mask"
            continue
        duplicate = _duplicate(mask, area, dress, dress_dedup_iou, dress=True)
        if duplicate is None and novel_only:
            duplicate = _duplicate(mask, area, native, dress_dedup_iou, dress=False)
        if duplicate is not None:
            entry.update(duplicate)
        elif len(selected) == available:
            entry["reason"] = "quota"
        else:
            output_index = count + len(selected)
            entry.update(
                reason="prompt_admitted", accepted=True, output_index=output_index
            )
            selected.append(i)
            dress.append((output_index, mask, area))

    if not selected:
        return current, trace
    chosen = np.asarray(selected, dtype=np.int64)
    incoming = {key: prediction[key][chosen] for key in FIELDS}
    appended = append_dress_supplements(
        current,
        incoming,
        source=prediction["phrases"][chosen].tolist(),
        linked_baseline_indices=np.full(len(chosen), -1, dtype=np.int64),
        max_supplements=available,
        dress_mask_iou_threshold=dress_dedup_iou,
    )
    if not np.array_equal(appended["source_indices"][count:], np.arange(len(chosen))):
        raise ValueError("Prompt selection differs from the emitted row order")
    appended["source_indices"][count:] = chosen
    start_region = int(np.max(current["region_indices"], initial=-1)) + 1
    appended["region_indices"][count:] = start_region + np.arange(len(chosen))
    for key in appended.keys() - set(FIELDS):
        appended[key] = np.concatenate((current[key], appended[key][count:]))
    return dict(current, **appended), trace
