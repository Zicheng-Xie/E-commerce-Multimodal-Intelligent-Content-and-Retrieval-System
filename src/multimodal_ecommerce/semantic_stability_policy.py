"""Append-only dress review with explicit, image-derived completeness evidence."""

import numpy as np

from multimodal_ecommerce.semantic_tier_policy import partition

GATES = ("type_only", "complete", "connected", "type_only_tail", "complete_tail")


def evidence_gate(verdict, gate):
    """Accept a region using fixed visual responses, never evaluation metadata."""
    if gate not in GATES:
        raise ValueError("Unknown fixed completeness gate")
    gate = gate.removesuffix("_tail")
    if not isinstance(verdict, dict) or verdict.get("label") != "dress":
        return False
    responses = verdict.get("responses", [])
    if len(responses) != 2 or any(r.get("garment_type") != "one_piece_dress" for r in responses):
        return False
    if gate in ("complete", "connected") and any(r.get("region_complete") != "yes" for r in responses):
        return False
    if gate == "connected" and any(r.get("waist_connection") != "continuous" for r in responses):
        return False
    return True


def stable_partition(current, candidate_ids, margins, verdicts, raw_scores, gate):
    """Preserve every parent row; gate only new hypotheses, then reuse mask NMS.

    Inputs are image-model outputs only. All masks, boxes, scores and ordering of
    existing native/dual/hard predictions remain unchanged. No thresholds vary
    with image identity, dataset role, or ground-truth data.
    """
    if gate not in GATES:
        raise ValueError("Unknown fixed completeness gate")
    existing = set(map(int, current["linked_baseline_indices"][current["is_supplement"]]))
    tail = gate.endswith("_tail")
    # The frozen parent scores are .5*detector(>=.25)+.5*quality(>=0).
    # Keep all new hypotheses below that global .125 score floor. If a future
    # input violates the bound, abstain from new additions instead of pretending
    # a per-image minimum guarantees a dataset-wide ranking relationship.
    parent_bound_ok = bool(np.all(current["scores"][current["labels"] == 3] >= .125))
    labels = {}
    for i in map(int, candidate_ids):
        labels[i] = "uncertain" if i in existing else ("dress" if evidence_gate(verdicts.get(i), gate) and (not tail or parent_bound_ok) else "uncertain")
    formal, side, audit = partition(current, candidate_ids, margins, labels, raw_scores,
                                     0.0, cap=2, allow_new=True)
    count = len(current["labels"])
    if tail:
        formal["scores"][count:] *= .1
    final_added_scores = dict(zip(map(int, formal["linked_baseline_indices"][count:]),
                                  map(float, formal["scores"][count:]), strict=True))
    for event in audit:
        index = event["native_index"]
        if event["kind"] == "existing":
            event["stability_reason"] = "preserve_parent_prediction"
        elif not evidence_gate(verdicts.get(index), gate):
            event["stability_reason"] = "insufficient_visual_" + gate
        elif tail and not parent_bound_ok:
            event["stability_reason"] = "parent_score_floor_violated_defer_new"
        else:
            event["stability_reason"] = "passed_visual_" + gate
        event["raw_score"] = event["final_score"]
        if tail and event["kind"] == "new" and event["decision"] == "formal":
            event["final_score"] = final_added_scores[index]
    for key, old in current.items():
        if isinstance(old, np.ndarray) and old.ndim and len(old) == count:
            if not np.array_equal(formal[key][:count], old):
                raise ValueError("Append-only rule changed a parent prediction")
    return formal, side, audit
