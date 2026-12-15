"""Prediction protection, quality selection, and honest rejected hypotheses."""

import inspect

import numpy as np
import pytest

from multimodal_ecommerce.dress_joint_runtime import apply_quality


def current():
    masks = np.zeros((5, 10, 12), bool)
    masks[0, :4, :3] = True
    masks[1, 5:, :3] = True
    masks[2, :, 4:7] = True
    masks[3, :4, 9:] = True
    masks[4] = masks[1]
    return dict(
        labels=np.array([1, 2, 3, 1, 3]),
        boxes=np.tile(np.array([0.0, 0.0, 12.0, 10.0], np.float32), (5, 1)),
        masks=masks,
        scores=np.array([0.8, 0.7, 0.6, 0.5, 0.4], np.float32),
        is_supplement=np.array([False, False, False, False, True]),
        source=np.array(["native"] * 4 + ["hard_verifier"]),
        source_indices=np.array([0, 1, 2, 3, 1]),
        linked_baseline_indices=np.array([-1, -1, -1, -1, 1]),
        region_indices=np.array([10, 11, 12, 13, 11]),
        extra_vector=np.arange(10).reshape(5, 2),
        image_id="not-used-for-selection",
        metadata=np.array([14, 16, 18]),
    )


def pool(pred, ids=(0, 1, 2, 3), branches=None):
    ids = np.array(ids, np.int64)
    return dict(
        ids=ids,
        branches=np.array(branches if branches is not None else ["G0"] * len(ids)),
        masks=pred["masks"][ids].copy(),
        boxes=pred["boxes"][ids].copy(),
        raw_supplement_scores={0: 0.4, 1: 0.3, 2: 0.2, 3: 0.6},
    )


def evidence():
    return {0: "dress", 1: "non_dress", 2: "dress", 3: "dress"}, {
        0: 0.1,
        1: -0.2,
        2: 0.2,
        3: 0.3,
    }


def compare_preserved(before, after):
    n = len(before["labels"])
    for key, value in before.items():
        if isinstance(value, np.ndarray):
            expected = value.copy()
            actual = after[key][:n] if value.ndim and len(value) == n else after[key]
            if key == "scores":
                expected[before["labels"] == 3] = actual[before["labels"] == 3]
            np.testing.assert_array_equal(actual, expected)
        else:
            assert after[key] == value


def test_only_parent_dress_scores_change_and_inputs_remain_unchanged():
    pred = current()
    before = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in pred.items()}
    p = pool(pred)
    q = np.array([[0.9, 0.9, 0.8], [0.6, 0.8, 0.5], [0.8, 0.9, 0.7], [0.4, 0.6, 0.3]])
    teachers, margins = evidence()
    formal, side, audit = apply_quality(pred, p, q, 0.7, teachers, margins)
    compare_preserved(before, formal)
    for key, value in pred.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(value, before[key])
    assert formal["scores"][2] == np.float32(0.5 * 0.6 + 0.5 * 0.8)
    assert formal["scores"][4] == np.float32(0.5 * 0.4 + 0.5 * 0.6)
    assert formal["linked_baseline_indices"][-1] == 0
    assert formal["labels"][-1] == 3
    assert formal["source"][-1] == "joint_quality"
    assert formal["region_indices"][-1] == 10
    np.testing.assert_array_equal(formal["extra_vector"][-1], pred["extra_vector"][0])
    assert side["linked_baseline_indices"].tolist() == [3]
    assert (
        next(a for a in audit if a["kind"] == "new" and a["native_index"] == 3)[
            "reason"
        ]
        == "mask_quality_below_threshold"
    )


def test_quality_can_rescore_all_parent_dresses_without_new_admission():
    pred = current()
    p = pool(pred, (1, 2))
    q = np.array([[0.2, 0.3, 0.1], [0.4, 0.5, 0.3]])
    formal, side, audit = apply_quality(pred, p, q, 0.99, {}, {})
    assert len(formal["labels"]) == len(pred["labels"])
    assert len(side["labels"]) == 0
    assert formal["scores"][2] == np.float32(0.5 * float(pred["scores"][2]) + 0.2)
    assert formal["scores"][4] == np.float32(0.5 * float(pred["scores"][4]) + 0.1)
    assert [a["reason"] for a in audit] == ["quality_rescore", "quality_rescore"]


def test_best_refined_mask_selected_but_original_detector_box_and_metadata_stay():
    pred = current()
    p = pool(pred, (0, 0, 0), ("R2", "G0", "R1"))
    p["masks"][0] = False
    p["masks"][0, :4, :4] = True
    p["masks"][2] = False
    p["masks"][2, :5, :3] = True
    q = np.array([[0.85, 0.9, 0.8], [0.7, 0.8, 0.6], [0.8, 0.9, 0.7]])
    formal, side, audit = apply_quality(pred, p, q, 0.85, {0: "dress"}, {0: 0.01})
    assert len(formal["labels"]) == 6 and len(side["labels"]) == 0
    np.testing.assert_array_equal(formal["masks"][-1], p["masks"][0])
    np.testing.assert_array_equal(formal["boxes"][-1], pred["boxes"][0])
    assert formal["scores"][-1] == np.float32(0.5 * 0.4 + 0.5 * 0.85)
    assert audit[-1]["mask_branch"] == "R2"
    assert audit[-1]["refined_mask_new_teacher_review"] is False


@pytest.mark.parametrize("order", [("G0", "R1", "R2"), ("R2", "R1", "G0")])
def test_equal_predicted_iou_prefers_simpler_branch_independent_of_pool_order(order):
    pred = current()
    p = pool(pred, (0, 0, 0), order)
    # Different R1/R2 masks make a branch tie visible in output.
    p["masks"][np.flatnonzero(p["branches"] == "R1")[0], 4, 0] = True
    p["masks"][np.flatnonzero(p["branches"] == "R2")[0], 4:6, 0] = True
    q = np.tile([0.7, 0.8, 0.6], (3, 1))
    formal, _, audit = apply_quality(pred, p, q, 0.8, {0: "dress"}, {0: 0.01})
    assert audit[-1]["mask_branch"] == "G0"
    np.testing.assert_array_equal(formal["masks"][-1], pred["masks"][0])


def test_missing_parent_g0_keeps_score_and_reports_it():
    pred = current()
    p = pool(pred, (0,))
    formal, _, audit = apply_quality(
        pred, p, np.array([[0.5, 0.7, 0.4]]), 0.7, {0: "dress"}, {0: 0.01}
    )
    np.testing.assert_array_equal(formal["scores"][:5], pred["scores"])
    assert [a["reason"] for a in audit[:2]] == ["missing_g0_keep_parent_score"] * 2


def test_parent_supplement_never_removed_even_when_teacher_disagrees():
    pred = current()
    formal, _, audit = apply_quality(
        pred,
        pool(pred),
        np.tile([0.1, 0.2, 0.1], (4, 1)),
        0.99,
        {i: "non_dress" for i in range(4)},
        {i: -1 for i in range(4)},
    )
    assert len(formal["labels"]) == 5
    assert formal["linked_baseline_indices"][4] == 1
    assert all(a["decision"] == "formal" for a in audit if a["kind"] == "existing")
    compare_preserved(pred, formal)


@pytest.mark.parametrize("kind", ["containment", "iou"])
def test_new_mask_duplicate_suppression(kind):
    pred = current()
    p = pool(pred, (0, 0), ("G0", "R1"))
    p["masks"][1] = False
    if kind == "containment":
        p["masks"][1, :2, 4:6] = True
    else:
        # IoU=.5 yet only 2/3 of the candidate is contained in parent mask.
        p["masks"][1, :, 3:7] = True
        p["masks"][1, :5, 3] = False
    q = np.array([[0.2, 0.3, 0.1], [0.9, 0.95, 0.8]])
    formal, side, audit = apply_quality(pred, p, q, 0.7, {0: "dress"}, {0: 1})
    assert len(formal["labels"]) == 5
    assert side["linked_baseline_indices"].tolist() == [0]
    assert audit[-1]["reason"] == "duplicate_dress_mask"
    assert audit[-1]["duplicate_of"] == 2


def test_new_score_order_determines_the_last_free_slot_then_native_id_breaks_ties():
    pred = current()
    p = pool(pred, (0, 3))
    q = np.tile([0.7, 0.8, 0.6], (2, 1))
    formal, side, audit = apply_quality(
        pred, p, q, 0.7, {0: "dress", 3: "dress"}, {0: 0.01, 3: 1}
    )
    assert formal["linked_baseline_indices"][-1] == 3
    assert side["linked_baseline_indices"].tolist() == [0]
    assert audit[-1]["reason"] == "supplement_cap"
    p["raw_supplement_scores"][0] = 0.6
    formal, side, _ = apply_quality(
        pred, p, q, 0.7, {0: "dress", 3: "dress"}, {0: 0.01, 3: 1}
    )
    assert formal["linked_baseline_indices"][-1] == 0
    assert side["linked_baseline_indices"].tolist() == [3]


def test_repeated_new_masks_deduplicate_one_another():
    pred = current()
    pred = {
        k: v[:4] if isinstance(v, np.ndarray) and v.ndim and len(v) == 5 else v
        for k, v in pred.items()
    }
    p = pool(pred, (0, 3, 3), ("G0", "G0", "R1"))
    p["raw_supplement_scores"][0] = 0.8
    p["masks"][2] = pred["masks"][0]
    q = np.array([[0.9, 0.95, 0.8], [0.2, 0.3, 0.1], [0.8, 0.9, 0.7]])
    formal, side, audit = apply_quality(
        pred, p, q, 0.7, {0: "dress", 3: "dress"}, {0: 1, 3: 1}
    )
    assert len(formal["labels"]) == 5
    assert side["linked_baseline_indices"].tolist() == [3]
    assert audit[-1]["reason"] == "duplicate_dress_mask"
    assert audit[-1]["duplicate_of"] == 4


@pytest.mark.parametrize(
    "teacher,margin,reason",
    [
        ("uncertain", 0.1, "original_region_not_verified_dress"),
        ("non_dress", 0.1, "original_region_not_verified_dress"),
        (None, 0.1, "missing_or_invalid_source_evidence"),
        ("dress", None, "missing_or_invalid_source_evidence"),
        ("dress", np.nan, "missing_or_invalid_source_evidence"),
        ("dress", 0, "semantic_margin_not_positive"),
        ("dress", -0.1, "semantic_margin_not_positive"),
    ],
)
def test_evidence_failure_does_not_silently_admit(teacher, margin, reason):
    pred = current()
    formal, side, audit = apply_quality(
        pred,
        pool(pred, (0,)),
        np.array([[0.8, 0.9, 0.7]]),
        0.7,
        {0: teacher},
        {0: margin},
    )
    assert len(formal["labels"]) == 5 and len(side["labels"]) == 1
    assert audit[-1]["reason"] == reason


@pytest.mark.parametrize("raw", [None, np.nan, 1.1, -0.1, True])
def test_invalid_raw_score_uses_auditable_side_fallback(raw):
    pred = current()
    p = pool(pred, (0,))
    p["raw_supplement_scores"][0] = raw
    formal, side, audit = apply_quality(
        pred, p, np.array([[0.8, 0.9, 0.7]]), 0.7, {0: "dress"}, {0: 0.1}
    )
    assert len(formal["labels"]) == 5
    assert side["scores"][0] == pred["scores"][0]
    assert audit[-1]["reason"] == "missing_or_invalid_source_evidence"


def test_empty_mask_is_retained_only_as_supplemental_hypothesis():
    pred = current()
    p = pool(pred, (0, 0), ("G0", "R1"))
    p["masks"][1] = False
    formal, side, audit = apply_quality(
        pred,
        p,
        np.array([[0.1, 0.1, 0.1], [0.8, 0.9, 0.7]]),
        0.7,
        {0: "dress"},
        {0: 0.1},
    )
    assert len(formal["labels"]) == 5 and len(side["labels"]) == 1
    assert audit[-1]["reason"] == "empty_mask"


def test_byte_string_source_values_are_preserved_without_truncation():
    pred = current()
    pred["source"] = pred["source"].astype("S13")
    formal, _, _ = apply_quality(
        pred, pool(pred, (0,)), np.array([[0.8, 0.9, 0.7]]), 0.7, {0: "dress"}, {0: 0.1}
    )
    compare_preserved(pred, formal)
    assert formal["source"][-1] == b"joint_quality"


def test_empty_image_and_empty_pool_have_consistent_shapes():
    pred = current()
    pred = {
        k: v[:0] if isinstance(v, np.ndarray) and v.ndim and len(v) == 5 else v
        for k, v in pred.items()
    }
    p = pool(pred, ())
    formal, side, audit = apply_quality(pred, p, np.empty((0, 3)), 0.7, {}, {})
    assert formal["masks"].shape == side["masks"].shape == (0, 10, 12)
    assert audit == []


def test_empty_pool_keeps_every_parent_row_and_emits_missing_quality_records():
    pred = current()
    formal, side, audit = apply_quality(
        pred, pool(pred, ()), np.empty((0, 3)), 0.7, {}, {}
    )
    compare_preserved(pred, formal)
    np.testing.assert_array_equal(formal["scores"], pred["scores"])
    assert len(side["labels"]) == 0
    assert all(a["reason"] == "missing_g0_keep_parent_score" for a in audit)


@pytest.mark.parametrize(
    "change",
    [
        lambda p, q: q.__setitem__((0, 0), np.nan),
        lambda p, q: q.__setitem__((0, 1), 1.1),
        lambda p, q: q.__setitem__((0, 2), 0.95),
        lambda p, q: p.__setitem__("ids", np.array([99])),
        lambda p, q: p.__setitem__("ids", np.array([0.0])),
        lambda p, q: p.__setitem__("branches", np.array(["unknown"])),
        lambda p, q: p.__setitem__("masks", p["masks"].astype(np.uint8)),
        lambda p, q: p["boxes"].__setitem__((0, 2), 11),
        lambda p, q: p["masks"].__setitem__((0, 4, 1), True),
    ],
)
def test_misaligned_pool_quality_or_geometry_is_rejected(change):
    pred = current()
    p, q = pool(pred, (0,)), np.array([[0.8, 0.9, 0.7]])
    change(p, q)
    with pytest.raises(ValueError):
        apply_quality(pred, p, q, 0.7, {0: "dress"}, {0: 0.1})


def test_duplicate_native_branch_identity_rejected():
    pred = current()
    with pytest.raises(ValueError):
        apply_quality(
            pred,
            pool(pred, (0, 0)),
            np.tile([0.8, 0.9, 0.7], (2, 1)),
            0.7,
            {0: "dress"},
            {0: 0.1},
        )


@pytest.mark.parametrize("threshold", [None, np.nan, -0.1, 1.1, True])
def test_invalid_admission_threshold_rejected(threshold):
    pred = current()
    with pytest.raises(ValueError):
        apply_quality(pred, pool(pred, ()), np.empty((0, 3)), threshold, {}, {})


def test_gt_and_dataset_roles_are_absent_from_prediction_interface():
    assert tuple(inspect.signature(apply_quality).parameters) == (
        "current",
        "pool",
        "quality",
        "threshold",
        "teacher_labels",
        "margins",
    )
    pred = current()
    with pytest.raises(TypeError):
        apply_quality(
            pred, pool(pred, ()), np.empty((0, 3)), 0.7, {}, {}, gt_labels=[3]
        )
