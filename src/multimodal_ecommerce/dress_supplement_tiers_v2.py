"""Route frozen dress supplements using conditional multiview evidence."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from multimodal_ecommerce.dress_supplement_tiers import _select_rows

DIRECT_THRESHOLD = 0.90
PENALTIES = (0.0, 0.25)
CUTOFFS = (0.35, 0.50)


def _probabilities(values, shape, name):
    result = np.asarray(values, dtype=np.float64)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(name + " has invalid shape or nonfinite probabilities")
    if np.any((result < 0) | (result > 1)):
        raise ValueError(name + " probabilities must be in [0, 1]")
    return result


def needs_review(
    probabilities: np.ndarray,
    visual_probabilities: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    """Identify mid-confidence and unsupported high-confidence supplements.

    Args:
        probabilities: One frozen hard-verifier probability per candidate.
        visual_probabilities: The two frozen visual-head probabilities per candidate.
        thresholds: The two previously frozen visual-head admission thresholds.

    Returns:
        A boolean vector requesting review below 0.90 or when neither visual head
        reaches its own admission threshold.
    """
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("Hard-verifier probabilities must be a vector")
    values = _probabilities(values, values.shape, "Hard verifier")
    visual = _probabilities(visual_probabilities, (len(values), 2), "Visual heads")
    thresholds = _probabilities(thresholds, (2,), "Visual thresholds")
    return (values < DIRECT_THRESHOLD) | ~(visual >= thresholds).any(axis=1)


def review_score(three_scores: Sequence[float], penalty: float) -> float:
    """Compute the fixed three-view median with an optional disagreement penalty.

    Args:
        three_scores: Frozen probabilities in V0, V1, V2 order.
        penalty: Nonnegative multiplier applied to the view-score range.

    Returns:
        A finite score clipped to [0, 1].
    """
    values = _probabilities(three_scores, (3,), "Review views")
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError("Review penalty must be finite and nonnegative")
    spread = float(values.max() - values.min())
    return float(np.clip(np.median(values) - penalty * spread, 0, 1))


def validate_review_policy(policy: Mapping[str, Any]) -> dict[str, float]:
    """Validate one of the four frozen review-policy combinations.

    Args:
        policy: Exactly the disagreement penalty and formal-admission cutoff.

    Returns:
        The validated numeric policy.
    """
    if not isinstance(policy, Mapping) or set(policy) != {"penalty", "cutoff"}:
        raise ValueError("Review policy must specify exactly penalty and cutoff")
    try:
        penalty, cutoff = float(policy["penalty"]), float(policy["cutoff"])
    except (TypeError, ValueError) as error:
        raise ValueError("Invalid review policy values") from error
    if penalty not in PENALTIES or cutoff not in CUTOFFS:
        raise ValueError("Review policy differs from the four frozen combinations")
    return dict(penalty=penalty, cutoff=cutoff)


def partition_reviewed(
    prediction: dict[str, Any],
    original_probabilities: Mapping[int, float],
    visual_support: Mapping[int, bool],
    review_scores: Mapping[int, Sequence[float] | Mapping[str, Any] | None],
    policy: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Partition existing hard supplements while preserving native predictions.

    Args:
        prediction: Already selected original-image instances with their provenance.
        original_probabilities: Frozen hard-head scores indexed by native source.
        visual_support: Whether either original visual head passed its frozen line.
        review_scores: V0/V1/V2 scores indexed by source, or a recorded review error.
        policy: A frozen disagreement penalty and formal cutoff.

    Returns:
        Formal predictions, supplemental predictions and JSON-safe row decisions.
        Missing or invalid new-view evidence retains the current formal decision
        and records ``review_failed`` for later retry.
    """
    policy = validate_review_policy(policy)
    required = {"labels", "masks", "source", "is_supplement", "linked_baseline_indices"}
    if not required.issubset(prediction):
        raise ValueError("Review partition is missing prediction provenance")
    labels = np.asarray(prediction["labels"])
    count = len(labels)
    masks = np.asarray(prediction["masks"])
    if masks.ndim != 3 or masks.shape[0] != count or min(masks.shape[1:]) <= 0:
        raise ValueError("Review masks must have original-image dimensions")
    if any(np.shape(prediction[name]) != (count,) for name in required - {"masks"}):
        raise ValueError("Review provenance lengths differ")
    supplements = np.asarray(prediction["is_supplement"], dtype=bool)
    rows = np.flatnonzero(np.asarray(prediction["source"]) == "hard_verifier")
    if np.any(~supplements[rows]) or np.any(labels[rows] != 3):
        raise ValueError("Hard-verifier rows must be dress supplements")

    formal = np.ones(count, dtype=bool)
    supplemental = np.zeros(count, dtype=bool)
    audit = []
    for row in rows:
        source = int(prediction["linked_baseline_indices"][row])
        if not 0 <= source < count or supplements[source]:
            raise ValueError("Review source must reference a native instance")
        try:
            original = float(original_probabilities[source])
            support = visual_support[source]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Missing original review evidence") from error
        _probabilities([original], (1,), "Original hard verifier")
        if not isinstance(support, (bool, np.bool_)):
            raise ValueError("Original visual support must be boolean")

        review = original < DIRECT_THRESHOLD or not support
        event = dict(
            row_index=int(row),
            native_index=source,
            p0=original,
            reviewed=bool(review),
            view_scores=None,
            review_score=None,
            decision="formal",
            reason="high_confidence_supported",
        )
        if review:
            values = review_scores.get(source)
            try:
                score = review_score(values, policy["penalty"])
                view_values = _probabilities(values, (3,), "Review views")
                if not np.isclose(view_values[0], original, rtol=0, atol=1e-6):
                    raise ValueError("V0 score differs from the original frozen score")
            except (TypeError, ValueError) as error:
                detail = values.get("error") if isinstance(values, Mapping) else None
                event.update(reason="review_failed", review_error=str(detail or error))
            else:
                accepted = score >= policy["cutoff"]
                event.update(
                    view_scores=view_values.tolist(),
                    review_score=score,
                    view_range=float(view_values.max() - view_values.min()),
                    decision="formal" if accepted else "supplemental",
                    reason="review_passed" if accepted else "review_below_cutoff",
                )
                formal[row] = accepted
                supplemental[row] = not accepted
        audit.append(event)

    return (
        _select_rows(prediction, formal, count),
        _select_rows(prediction, supplemental, count),
        audit,
    )
