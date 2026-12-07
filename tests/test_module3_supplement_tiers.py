"""Keep protected outputs and own-source masks safe during supplement triage."""

import json

import numpy as np
import pytest

from multimodal_ecommerce.dress_supplement_tiers import (
    partition_supplements,
    validate_policy,
)


def prediction():
    masks = np.zeros((6, 10, 10), dtype=bool)
    masks[0, :5, :5] = True
    masks[1, 5:, 5:] = True
    masks[2, :5, :5] = True
    masks[3] = masks[1]
    masks[4] = masks[0]
    masks[5] = masks[1]
    return dict(
        labels=np.array([1, 2, 1, 3, 3, 3]),
        masks=masks,
        boxes=np.tile(np.array([0, 0, 10, 10], np.float32), (6, 1)),
        scores=np.array([0.9, 0.8, 0.7, 0.6, 0.55, 0.54], np.float32),
        source=np.array(
            ["native", "native", "native", "dual", "hard_verifier", "hard_verifier"]
        ),
        is_supplement=np.array([False, False, False, True, True, True]),
        linked_baseline_indices=np.array([-1, -1, -1, 1, 0, 1]),
        region_indices=np.array([0, 1, 0, 1, 0, 1]),
        image_id="test-image",
    )


def policy(**changes):
    return dict(
        high_confidence=0.55, min_area_fraction=0, max_independent_iou=None, **changes
    )


def test_confidence_partition_preserves_scores_order_and_protected_rows():
    original = prediction()
    formal, supplemental, audit = partition_supplements(
        original, {0: 0.55, 1: 0.54}, policy()
    )

    for name, array in original.items():
        if isinstance(array, np.ndarray):
            np.testing.assert_array_equal(formal[name], array[:5])
            np.testing.assert_array_equal(supplemental[name], array[5:])
            assert not np.shares_memory(formal[name], array)
        else:
            assert formal[name] == supplemental[name] == array
    assert [row["decision"] for row in audit] == ["formal", "supplemental"]
    assert [row["native_index"] for row in audit] == [0, 1]
    assert json.loads(json.dumps(audit)) == audit


def test_own_source_and_same_region_are_excluded_from_overlap_filter():
    original = prediction()
    settings = dict(high_confidence=0.5, min_area_fraction=0, max_independent_iou=0.9)
    formal, supplemental, audit = partition_supplements(
        original, {0: 0.8, 1: 0.9}, settings
    )

    for name, array in original.items():
        if isinstance(array, np.ndarray):
            np.testing.assert_array_equal(formal[name], array)
    assert len(supplemental["labels"]) == 0
    assert [row["independent_iou"] for row in audit] == [0, 0]


def test_independent_native_overlap_filters_only_the_affected_hard_addition():
    original = prediction()
    original["region_indices"][2] = 2
    settings = dict(high_confidence=0.5, min_area_fraction=0, max_independent_iou=1)
    formal, supplemental, audit = partition_supplements(
        original, {0: 0.8, 1: 0.9}, settings
    )

    assert [row["decision"] for row in audit] == ["filtered", "formal"]
    assert audit[0]["reason"] == "independent_upper_lower_overlap"
    assert audit[0]["independent_iou"] == 1
    np.testing.assert_array_equal(formal["scores"], original["scores"][[0, 1, 2, 3, 5]])
    assert len(supplemental["labels"]) == 0


def test_area_boundary_uses_image_area_and_empty_masks_are_filtered():
    original = prediction()
    original["masks"][5] = False
    settings = dict(
        high_confidence=0.5, min_area_fraction=0.25, max_independent_iou=None
    )
    formal, _, audit = partition_supplements(original, {0: 0.8, 1: 0.9}, settings)

    assert audit[0]["area_fraction"] == 0.25
    assert audit[0]["decision"] == "formal"
    assert audit[1]["reason"] == "empty_mask"
    assert len(formal["labels"]) == 5

    settings["min_area_fraction"] = 0.25001
    formal, _, audit = partition_supplements(original, {0: 0.8, 1: 0.9}, settings)
    assert audit[0]["reason"] == "small_area"
    assert len(formal["labels"]) == 4


@pytest.mark.parametrize(
    "probabilities", [{1: 0.8}, {0: np.nan, 1: 0.8}, {0: 1.1, 1: 0.8}]
)
def test_missing_and_invalid_verifier_probabilities_are_rejected(probabilities):
    with pytest.raises(ValueError, match="probability"):
        partition_supplements(prediction(), probabilities, policy())


@pytest.mark.parametrize(
    "changes",
    [
        dict(high_confidence=np.nan),
        dict(min_area_fraction=-0.1),
        dict(max_independent_iou=1.1),
    ],
)
def test_invalid_policy_values_are_rejected(changes):
    settings = policy()
    settings.update(changes)
    with pytest.raises(ValueError, match="finite"):
        validate_policy(settings)


def test_policy_keys_and_bad_native_source_are_rejected():
    with pytest.raises(ValueError, match="exactly"):
        validate_policy(dict(high_confidence=0.5))
    original = prediction()
    original["linked_baseline_indices"][4] = 5
    with pytest.raises(ValueError, match="native instance"):
        partition_supplements(original, {0: 0.8, 1: 0.9}, policy())


def test_empty_prediction_retains_original_mask_dimensions():
    original = prediction()
    empty = {
        name: value[:0] if isinstance(value, np.ndarray) else value
        for name, value in original.items()
    }
    formal, supplemental, audit = partition_supplements(empty, {}, policy())
    assert formal["masks"].shape == supplemental["masks"].shape == (0, 10, 10)
    assert audit == []
