"""Discriminating checks for AP replay and isolated GT-assisted diagnostics."""

import numpy as np
import pytest

from module3_class_regression import _mask_overlaps
from module3_quality_audit import _correlation, _ranks
from multimodal_ecommerce.instance_accumulator import InstanceAccumulator
from multimodal_ecommerce.regression_metrics import evaluate_curves, prediction_errors


def _row(labels=(1,), scores=(0.9,), ious=((1,),)):
    return dict(
        image_id="validation/a",
        gt_labels=[1],
        labels=list(labels),
        scores=list(scores),
        mask_ious=list(map(list, ious)),
        box_ious=list(map(list, ious)),
    )


def test_gt_replay_and_empty_predictions() -> None:
    """Perfect and empty predictions retain their expected AP."""
    assert evaluate_curves([_row()], "mask_ious")["ap50"] == 1
    assert evaluate_curves([_row((), (), ())], "mask_ious")["ap50"] == 0


def test_wrong_class_fixed_only_by_label_oracle() -> None:
    """Class repair uses GT only in an isolated copied diagnostic."""
    rows = [_row((2,))]
    assert evaluate_curves(rows, "mask_ious")["ap50"] == 0
    result = evaluate_curves(rows, "mask_ious", "label_oracle")
    assert result["ap50"] == 1 and result["gt_assisted"]
    assert rows[0]["labels"] == [2]
    assert evaluate_curves(rows, "mask_ious", "rank_oracle")["ap50"] == 0


def test_rank_fix_keeps_geometry_and_does_not_remove_fp() -> None:
    """Oracle ordering fixes rank without discarding false positives."""
    rows = [_row((1, 1), (0.9, 0.8), ((0,), (1,)))]
    assert evaluate_curves(rows, "mask_ious")["ap50"] == 0.5
    result = evaluate_curves(rows, "mask_ious", "rank_oracle")
    assert result["ap50"] == 1
    assert result["per_class"]["1"]["predictions"] == 2


def test_duplicate_fix_removes_only_duplicate() -> None:
    """Duplicate removal keeps unrelated false positives."""
    rows = [_row((1, 1, 1), (0.9, 0.8, 0.7), ((0,), (1,), (1,)))]
    result = evaluate_curves(rows, "mask_ious", "duplicate_oracle")
    assert result["ap50"] == 0.5
    assert result["per_class"]["1"]["predictions"] == 2
    errors = prediction_errors(rows)["1"]["counts"]
    assert errors == dict(other_unmatched=1, matched=1, duplicate=1)


def test_mask_and_box_evaluation_separate_and_missing_class_not_zero() -> None:
    """Box and mask matching differ; absent classes remain undefined."""
    row = _row(ious=((0.7,),))
    row["box_ious"] = [[1]]
    value = evaluate_curves([row], "mask_ious")
    assert value["per_class"]["1"]["ap75"] == 0
    assert value["per_class"]["2"]["ap"] is None
    assert evaluate_curves([row], "box_ious")["per_class"]["1"]["ap75"] == 1


def test_matches_existing_accumulator_with_ties_and_multiple_gt() -> None:
    """Baseline matches the historical evaluator including stable ties."""
    rng = np.random.default_rng(42)
    acc = InstanceAccumulator()
    rows = []
    for i in range(8):
        gt = rng.integers(1, 4, size=3)
        labels = rng.integers(1, 4, size=7)
        scores = rng.choice([0.5, 0.7, 0.9], size=7)
        overlaps = rng.random((7, 3))
        acc.images.append(
            dict(gt_labels=gt, labels=labels, scores=scores, overlaps=overlaps)
        )
        rows.append(
            dict(
                image_id=str(i),
                gt_labels=gt,
                labels=labels,
                scores=scores,
                mask_ious=overlaps,
            )
        )
    actual = evaluate_curves(rows, "mask_ious")
    expected = acc.compute()
    for c in ("1", "2", "3"):
        assert actual["per_class"][c]["ap"] == pytest.approx(
            expected["per_class"][c]["ap"], abs=1e-15
        )
        assert actual["per_class"][c]["ap50"] == expected["per_class"][c]["ap50"]


def test_bitpacked_overlap_matches_dense_with_padding_and_empty() -> None:
    """Lossless bit counting matches dense IoU with partial bytes."""
    rng = np.random.default_rng(7)
    pred = rng.random((4, 13, 9)) > 0.5
    gt = rng.random((3, 13, 9)) > 0.5
    actual = _mask_overlaps(pred, gt)
    expected = np.array(
        [
            [np.logical_and(p, g).sum() / np.logical_or(p, g).sum() for g in gt]
            for p in pred
        ]
    )
    assert np.array_equal(actual, expected)
    assert _mask_overlaps(pred[:0], gt).shape == (0, 3)


def test_invalid_geometry_and_category_rejected() -> None:
    """Corrupt overlaps and unmapped classes fail explicitly."""
    row = _row()
    row["mask_ious"] = [[float("nan")]]
    with pytest.raises(ValueError):
        evaluate_curves([row], "mask_ious")
    with pytest.raises(ValueError):
        evaluate_curves([_row((13,))], "mask_ious")


def test_quality_audit_ties_and_constant_scores() -> None:
    """Quality correlations use average tied ranks and reject undefined variance."""
    assert np.array_equal(_ranks(np.array([1, 1, 3, 2])), [1.5, 1.5, 4, 3])
    assert _correlation(np.array([1, 1]), np.array([2, 3])) is None
    assert _correlation(np.array([1, 2, 3]), np.array([3, 2, 1])) == -1
