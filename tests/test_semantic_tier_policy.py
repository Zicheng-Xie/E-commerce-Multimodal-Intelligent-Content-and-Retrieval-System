"""Explicit semantic agreement, protected predictions and candidate expansion."""

import numpy as np
import pytest

from multimodal_ecommerce.semantic_tier_policy import partition


def current_prediction():
    masks = np.zeros((7, 12, 12), bool)
    masks[0, :, :2] = True
    masks[1, :, 3:5] = True
    masks[2, :, 6:8] = True
    masks[3, :, 9:] = True
    masks[4] = masks[0]
    masks[5] = masks[1]
    masks[6] = masks[2]
    return dict(
        labels=np.array([1, 2, 1, 2, 3, 3, 3]),
        masks=masks,
        boxes=np.tile(np.array([0.0, 0.0, 12.0, 12.0], np.float32), (7, 1)),
        scores=np.array([0.9, 0.8, 0.7, 0.6, 0.55, 0.54, 0.53], np.float32),
        source=np.array(["native"] * 4 + ["native_dress", "dual", "hard_verifier"]),
        is_supplement=np.array([False] * 5 + [True, True]),
        source_indices=np.array([0, 1, 2, 3, 4, 1, 2]),
        linked_baseline_indices=np.array([-1] * 5 + [1, 2]),
        region_indices=np.array([0, 1, 2, 3, 4, 1, 2]),
        image_id="fixture",
    )


def test_only_existing_hard_addition_can_be_demoted():
    current = current_prediction()
    formal, side, audit = partition(
        current,
        np.array([0, 1, 2, 3]),
        {0: -0.8, 1: -0.8, 2: -0.8, 3: -0.8},
        {i: "non_dress" for i in range(4)},
        {i: 0.6 for i in range(4)},
        0.03,
        allow_new=False,
    )
    for key, values in current.items():
        if isinstance(values, np.ndarray):
            np.testing.assert_array_equal(formal[key], values[:6])
            np.testing.assert_array_equal(side[key], values[6:])
    assert audit[0]["decision"] == "supplemental"
    assert audit[0]["reason"] == "semantic_non_dress"


@pytest.mark.parametrize(
    "margin,teacher",
    [(-0.03, "non_dress"), (-0.9, "uncertain"), (0.9, "non_dress"), (-0.9, "dress")],
)
def test_existing_decision_retained_at_boundary_or_when_evidence_conflicts(
    margin, teacher
):
    current = current_prediction()
    formal, side, _ = partition(
        current, np.array([2]), [margin], [teacher], [0.5], 0.03, allow_new=False
    )
    for key, values in current.items():
        if isinstance(values, np.ndarray):
            np.testing.assert_array_equal(formal[key], values)
    assert len(side["labels"]) == 0


def test_new_hypotheses_use_own_source_geometry_but_deduplicate_existing_dresses():
    current = current_prediction()
    formal, side, audit = partition(
        current,
        np.array([0, 1, 2, 3]),
        [0.8, 0.9, 0.4, 0.7],
        ["dress"] * 4,
        [0.51, 0.52, 0.53, 0.54],
        0.03,
        cap=4,
    )
    # Candidate 0 duplicates a native dress; candidate 3 is independent of all dresses.
    assert len(formal["labels"]) == 8
    assert formal["linked_baseline_indices"][-1] == 3
    assert formal["source"][-1] == "semantic_v3"
    assert formal["scores"][-1] == np.float32(0.54)
    np.testing.assert_array_equal(formal["masks"][-1], current["masks"][3])
    assert {e["native_index"]: e["reason"] for e in audit}[0] == "duplicate_dress_mask"
    assert side["linked_baseline_indices"].tolist() == [0]
    assert side["labels"].tolist() == [3]
    for key, values in current.items():
        if isinstance(values, np.ndarray):
            np.testing.assert_array_equal(formal[key][:-1], values)


def test_caps_and_uncertain_new_candidates_do_not_replace_existing_predictions():
    current = current_prediction()
    formal, side, audit = partition(
        current,
        np.array([2, 3]),
        [0.6, 0.7],
        ["dress", "dress"],
        [0.53, 0.54],
        0.03,
        cap=2,
    )
    assert len(formal["labels"]) == len(current["labels"])
    assert side["linked_baseline_indices"].tolist() == [3]
    assert audit[-1]["reason"] == "supplement_cap"
    formal, side, audit = partition(
        current,
        np.array([2, 3]),
        [0.6, 0.7],
        ["dress", "uncertain"],
        [0.53, 0.54],
        0.03,
        cap=4,
    )
    assert len(formal["labels"]) == len(current["labels"])
    assert side["linked_baseline_indices"].tolist() == [3]
    assert audit[-1]["reason"] == "teacher_uncertain"


def test_strict_admission_boundary_and_evidence_failure_are_auditable():
    current = current_prediction()
    formal, side, audit = partition(
        current,
        np.array([2, 3]),
        {2: np.nan, 3: 0.03},
        {2: "broken", 3: "dress"},
        {2: 0.5, 3: 0.6},
        0.03,
        cap=4,
    )
    assert len(formal["labels"]) == len(current["labels"])
    assert audit[0]["evidence_failed"]
    assert side["linked_baseline_indices"].tolist() == [3]
    assert audit[-1]["reason"] == "semantic_not_confirmed"


def test_candidate_sorting_uses_margin_score_then_source_index():
    current = current_prediction()
    current["masks"][0] = False
    current["masks"][0, :2, :2] = True
    current["masks"][4] = False
    current["masks"][4, 10:, 10:] = True
    # Two independent new masks, only one slot after demoting the old hard row.
    formal, side, audit = partition(
        current,
        np.array([0, 2, 3]),
        [0.8, -0.8, 0.8],
        ["dress", "non_dress", "dress"],
        [0.6, 0.5, 0.7],
        0.03,
        cap=2,
    )
    assert formal["linked_baseline_indices"][-1] == 3
    assert {e["native_index"]: e["reason"] for e in audit}[0] == "supplement_cap"
    assert set(side["linked_baseline_indices"].tolist()) == {0, 2}


@pytest.mark.parametrize(
    "ids,cap",
    [
        (np.array([1, 1]), 2),
        (np.array([4]), 2),
        (np.array([99]), 2),
        (np.array([2]), 3),
    ],
)
def test_invalid_native_indices_or_caps_are_rejected(ids, cap):
    with pytest.raises(ValueError):
        partition(
            current_prediction(),
            ids,
            np.ones(len(ids)),
            ["dress"] * len(ids),
            np.ones(len(ids)),
            0.03,
            cap=cap,
        )
