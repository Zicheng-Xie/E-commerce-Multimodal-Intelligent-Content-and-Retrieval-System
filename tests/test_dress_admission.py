import numpy as np
import pytest

from multimodal_ecommerce.dress_admission import (
    SOURCE,
    admit_supplements,
    fragment_flags,
    weighted_margins,
)
from multimodal_ecommerce.dress_protected_output import FIELDS, append_dress_supplements


def _predictions(labels, positions):
    height, width = 40, 72
    masks = np.zeros((len(labels), height, width), dtype=bool)
    for mask, (y1, y2, x1, x2) in zip(masks, positions, strict=True):
        mask[y1:y2, x1:x2] = True
    return dict(
        labels=np.asarray(labels, dtype=np.int64),
        masks=masks,
        scores=np.full(len(labels), 0.5, dtype=np.float32),
        boxes=np.tile([0.0, 0.0, width, height], (len(labels), 1)).astype(np.float32),
    )


def _current(raw, retained):
    extra = {key: raw[key][retained].copy() for key in FIELDS}
    extra["labels"][:] = 3
    extra["scores"][:] = 0.77
    return append_dress_supplements(
        raw, extra, linked_baseline_indices=retained, source="dual_clip_agreement"
    )


def test_weighted_margins_combine_distances_from_distinct_frozen_cutoffs():
    np.testing.assert_allclose(
        weighted_margins([[0.8, 0.6], [1.0, 0.3], [0.4, 1.0], [0.0, 0.0]], [0.8, 0.6]),
        [0.0, 0.25, 0.25, -1.0],
    )
    with pytest.raises(ValueError, match="two finite probabilities"):
        weighted_margins([[0.8, np.nan]], [0.8, 0.6])
    with pytest.raises(ValueError, match="cutoffs"):
        weighted_margins([[0.8, 0.6]], [0.0, 0.6])


def test_weighted_admission_is_additive_and_protects_quota_and_dedup():
    raw = _predictions(
        [1, 2, 3, 1, 1, 2],
        [
            (2, 30, 0, 10),
            (2, 30, 12, 22),
            (2, 32, 24, 40),
            (4, 26, 28, 38),
            (2, 32, 42, 54),
            (2, 32, 60, 70),
        ],
    )
    prior = dict(
        _current(raw, [0]),
        verifier_probabilities=np.array([[0.91, 0.85]]),
        verifier_thresholds=np.array([0.7, 0.7]),
    )
    result, decisions = admit_supplements(
        prior,
        raw,
        [4, 5, 3, 0, 1],
        [[0.9, 0.7], [0.69, 0.69], [0.98, 0.8], [0.91, 0.85], [0.99, 0.6]],
        [0.7, 0.7],
        [0.98, 0.99, 0.99, 0.1, 0.74],
        cutoff=0.1,
    )
    assert [decision["reason"] for decision in decisions] == [
        "quota",
        "both_verifiers_below_threshold",
        "containment",
        "previously_admitted",
        "weighted_admitted",
    ]
    assert decisions[-1]["verifier_passed"] == [True, False]
    assert decisions[-1]["accepted"] is True
    assert result["linked_baseline_indices"].tolist() == [-1] * 6 + [0, 1]
    assert result["source"][-1] == SOURCE
    assert result["source_indices"][-1] == 1
    for key in prior.keys() - {"verifier_thresholds"}:
        np.testing.assert_array_equal(result[key][: len(prior[key])], prior[key])
    for key in FIELDS:
        assert result[key][: len(prior[key])].tobytes() == prior[key].tobytes()
    np.testing.assert_array_equal(result["verifier_probabilities"][-1], [0.99, 0.6])
    assert result["scores"][-1] == np.float32(0.74)


def test_geometry_veto_is_limited_to_borderline_fragments():
    raw = _predictions([1, 2, 1], [(0, 8, 0, 15), (0, 8, 19, 34), (5, 33, 40, 50)])
    prior = _current(raw, [])
    raw["masks"][2, 15:21] = False
    prior["masks"][2, 15:21] = False
    assert fragment_flags(raw["masks"][0]) == ["short_and_squat"]
    assert fragment_flags(raw["masks"][2]) == ["waist_gap"]
    _, decisions = admit_supplements(
        prior,
        raw,
        [0, 1, 2],
        [[0.56, 0.52], [0.9, 0.95], [0.52, 0.56]],
        [0.5, 0.5],
        [0.85, 0.7, 0.8],
        geometry_guard=True,
    )
    assert [entry["reason"] for entry in decisions] == [
        "geometry_guard",
        "weighted_admitted",
        "geometry_guard",
    ]
    assert decisions[2]["geometry_flags"] == ["waist_gap"]
    result, decisions = admit_supplements(
        prior,
        raw,
        [0, 1, 2],
        [[0.56, 0.52], [0.9, 0.95], [0.52, 0.56]],
        [0.5, 0.5],
        [0.85, 0.7, 0.8],
    )
    assert [entry["reason"] for entry in decisions] == [
        "weighted_admitted",
        "weighted_admitted",
        "quota",
    ]
    assert result["linked_baseline_indices"][-2:].tolist() == [0, 1]


def test_admission_handles_empty_pool_and_iou_only_duplicates():
    raw = _predictions([1, 3], [(2, 32, 2, 12), (2, 32, 4, 13)])
    prior = _current(raw, [])
    unchanged, empty = admit_supplements(
        prior, raw, [], np.empty((0, 2)), [0.7, 0.7], []
    )
    assert unchanged is prior
    assert empty == []
    # The dress is contained in the wider proposal. The reverse containment
    # stays below 80%, while the mask IoU exceeds the duplicate cutoff.
    raw = _predictions([1, 3], [(2, 32, 2, 20), (2, 32, 3, 16)])
    prior = _current(raw, [])
    unchanged, decisions = admit_supplements(
        prior, raw, [0], [[0.99, 0.99]], [0.7, 0.7], [0.7]
    )
    assert unchanged is prior
    assert decisions[0]["reason"] == "mask_iou_dedup"
