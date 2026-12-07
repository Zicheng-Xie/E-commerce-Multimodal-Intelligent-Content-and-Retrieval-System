"""Protect adopted instances while routing conditional three-view evidence."""

import json

import numpy as np
import pytest

from multimodal_ecommerce.dress_supplement_tiers_v2 import (
    needs_review,
    partition_reviewed,
    review_score,
    validate_review_policy,
)


def _prediction():
    masks = np.zeros((5, 8, 8), dtype=bool)
    masks[0, :4, :4] = masks[3, :4, :4] = True
    masks[1, 4:, 4:] = masks[2, 4:, 4:] = masks[4, 4:, 4:] = True
    return dict(
        labels=np.array([1, 2, 3, 3, 3]),
        masks=masks,
        boxes=np.tile(np.array([0, 0, 8, 8], np.float32), (5, 1)),
        scores=np.array([0.9, 0.8, 0.7, 0.6, 0.5], np.float32),
        is_supplement=np.array([False, False, True, True, True]),
        source=np.array(["native", "native", "dual", "hard_verifier", "hard_verifier"]),
        linked_baseline_indices=np.array([-1, -1, 1, 0, 1]),
        region_indices=np.array([0, 1, 1, 0, 1]),
        image_id="fixture",
    )


def test_route_boundaries_and_original_visual_thresholds():
    values = np.array([0.899, 0.90, 0.95, 1.0])
    visual = np.array([[0.9, 0.9], [0.8, 0.0], [0.79, 0.69], [0.0, 0.7]])
    np.testing.assert_array_equal(
        needs_review(values, visual, np.array([0.8, 0.7])),
        [True, False, True, False],
    )
    assert needs_review(np.empty(0), np.empty((0, 2)), np.array([0.8, 0.7])).shape == (
        0,
    )


@pytest.mark.parametrize(
    "values,visual,thresholds",
    [
        ([0.8], [[0.8]], [0.5, 0.5]),
        ([np.nan], [[0.8, 0.8]], [0.5, 0.5]),
        ([0.8], [[1.1, 0.8]], [0.5, 0.5]),
        ([0.8], [[0.8, 0.8]], [0.5, np.inf]),
    ],
)
def test_invalid_original_route_evidence_is_rejected(values, visual, thresholds):
    with pytest.raises(ValueError):
        needs_review(np.asarray(values), np.asarray(visual), np.asarray(thresholds))


def test_median_range_penalty_and_score_clipping():
    assert review_score([0.1, 0.5, 0.9], 0) == 0.5
    assert review_score([0.1, 0.5, 0.9], 0.25) == pytest.approx(0.3)
    assert review_score([0.0, 0.01, 1.0], 0.25) == 0
    with pytest.raises(ValueError):
        review_score([0.5, 0.6], 0.25)
    with pytest.raises(ValueError):
        review_score([0.5, np.nan, 0.6], 0)
    with pytest.raises(ValueError):
        review_score([0.5, 0.6, 0.7], -1)


def test_review_partition_keeps_geometry_scores_and_formal_boundary():
    original = _prediction()
    snapshots = {k: v.copy() for k, v in original.items() if isinstance(v, np.ndarray)}
    formal, sidecar, audit = partition_reviewed(
        original,
        {0: 0.51, 1: 0.70},
        {0: True, 1: True},
        {0: [0.51, 0.50, 0.10], 1: [0.70, 0.20, 0.30]},
        dict(penalty=0.0, cutoff=0.50),
    )
    for name, array in snapshots.items():
        np.testing.assert_array_equal(original[name], array)
        np.testing.assert_array_equal(formal[name], array[:4])
        np.testing.assert_array_equal(sidecar[name], array[4:])
        assert not np.shares_memory(formal[name], array)
    assert formal["image_id"] == sidecar["image_id"] == "fixture"
    assert [a["decision"] for a in audit] == ["formal", "supplemental"]
    assert audit[0]["review_score"] == 0.50
    assert json.loads(json.dumps(audit)) == audit


def test_high_supported_is_kept_but_high_conflict_is_reviewed():
    original = _prediction()
    formal, sidecar, audit = partition_reviewed(
        original,
        {0: 0.90, 1: 0.99},
        {0: True, 1: False},
        {1: [0.99, 0.05, 0.10]},
        dict(penalty=0.0, cutoff=0.35),
    )
    assert [a["reviewed"] for a in audit] == [False, True]
    assert audit[0]["reason"] == "high_confidence_supported"
    assert audit[1]["reason"] == "review_below_cutoff"
    assert len(formal["labels"]) == 4
    assert len(sidecar["labels"]) == 1


@pytest.mark.parametrize(
    "evidence",
    [
        {},
        {0: None},
        {0: [0.6, np.nan, 0.8]},
        {0: [0.9, 0.7, 0.8]},
        {0: {"error": "encoder failed"}},
    ],
)
def test_missing_or_bad_new_views_preserve_current_decision_for_retry(evidence):
    original = _prediction()
    formal, sidecar, audit = partition_reviewed(
        original,
        {0: 0.6, 1: 0.95},
        {0: True, 1: True},
        evidence,
        dict(penalty=0.25, cutoff=0.50),
    )
    for name, array in original.items():
        if isinstance(array, np.ndarray):
            np.testing.assert_array_equal(formal[name], array)
    assert len(sidecar["labels"]) == 0
    assert audit[0]["reason"] == "review_failed"
    assert audit[0]["decision"] == "formal"
    assert audit[1]["reason"] == "high_confidence_supported"


def test_invalid_original_scores_support_and_source_fail_explicitly():
    with pytest.raises(ValueError, match="nonfinite"):
        partition_reviewed(
            _prediction(),
            {0: np.nan, 1: 0.95},
            {0: True, 1: True},
            {},
            dict(penalty=0, cutoff=0.5),
        )
    with pytest.raises(ValueError, match="boolean"):
        partition_reviewed(
            _prediction(),
            {0: 0.6, 1: 0.95},
            {0: 1, 1: True},
            {},
            dict(penalty=0, cutoff=0.5),
        )
    bad = _prediction()
    bad["linked_baseline_indices"][3] = 2
    with pytest.raises(ValueError, match="native"):
        partition_reviewed(
            bad, {0: 0.6, 1: 0.95}, {0: True, 1: True}, {}, dict(penalty=0, cutoff=0.5)
        )
    with pytest.raises(ValueError, match="frozen"):
        validate_review_policy(dict(penalty=0.1, cutoff=0.5))


def test_empty_prediction_keeps_mask_dimensions():
    original = {
        name: value[:0] if isinstance(value, np.ndarray) else value
        for name, value in _prediction().items()
    }
    formal, sidecar, audit = partition_reviewed(
        original, {}, {}, {}, dict(penalty=0.0, cutoff=0.35)
    )
    assert formal["masks"].shape == sidecar["masks"].shape == (0, 8, 8)
    assert audit == []
