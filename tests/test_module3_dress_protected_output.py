import numpy as np
import pytest

from multimodal_ecommerce.dress_protected_output import (
    FIELDS,
    append_dress_supplements,
    assert_protected_output,
    splice_dress_control,
)
from multimodal_ecommerce.grounded_segmentation import load_prediction, save_prediction
from multimodal_ecommerce.regression_metrics import evaluate_curves


def prediction(labels, scores, marks, shape=(6, 6)):
    masks = np.zeros((len(labels), *shape), dtype=bool)
    for mask, points in zip(masks, marks):
        for row, col in points:
            mask[row, col] = True
    return {
        "labels": np.asarray(labels, dtype=np.int64),
        "scores": np.asarray(scores, dtype=np.float32),
        "masks": masks,
        "boxes": np.tile(np.array([0., 0., shape[1], shape[0]], dtype=np.float32),
                         (len(labels), 1)),
    }


def test_append_preserves_all_base_rows_and_only_dedups_dress(tmp_path):
    old = prediction([2, 3, 1], [.2, .3, .4], [[(1, 1)], [(2, 2)], [(3, 3)]])
    candidate = prediction(
        [3, 3, 3, 3, 3, 3, 2],
        [.99, .98, .91, .90, .90, .8, .99],
        [[(2, 2)], [], [(3, 3)], [(3, 3)], [(4, 4)], [(5, 5)], [(5, 4)]],
    )
    result = append_dress_supplements(
        old, candidate, source=["region", "region", "region", "query", "query", "query", "region"]
    )
    assert result["labels"].tolist() == [2, 3, 1, 3, 3]
    for key in FIELDS:
        np.testing.assert_array_equal(result[key][:3], old[key])
        np.testing.assert_array_equal(result[key][3:], candidate[key][[2, 4]])
    assert result["source"].tolist() == ["v4", "v4", "v4", "region", "query"]
    assert result["source_indices"].tolist() == [0, 1, 2, 2, 4]
    assert result["linked_baseline_indices"].tolist() == [-1, -1, -1, 2, -1]
    assert result["region_indices"].tolist() == [0, 1, 2, 2, 4]
    assert result["is_supplement"].tolist() == [False, False, False, True, True]
    destination = tmp_path / "out.npz"
    save_prediction(destination, result, (6, 6))
    persisted = load_prediction(destination)
    for key in result:
        np.testing.assert_array_equal(persisted[key], result[key])
    assert_protected_output(old, persisted)


def test_supplement_quota_and_explicit_region_links():
    old = prediction([1], [.5], [[(0, 0)]])
    candidate = prediction([3, 3, 3], [.5, .5, .4], [[(0, 0)], [(0, 1)], [(0, 2)]])
    result = append_dress_supplements(old, candidate, linked_baseline_indices=[0, 0, -1])
    assert result["source_indices"].tolist() == [0, 0, 2]
    assert result["region_indices"].tolist() == [0, 0, 2]
    for quota in (0, 1):
        bounded = append_dress_supplements(old, candidate, max_supplements=quota)
        assert len(bounded["labels"]) == 1 + quota
    with pytest.raises(ValueError, match="quota"):
        append_dress_supplements(old, candidate, max_supplements=3)
    with pytest.raises(ValueError, match="valid v4 indices"):
        append_dress_supplements(old, candidate, linked_baseline_indices=[0, 0, 1])


def test_empty_arrays_and_protected_mutation_guard():
    empty = prediction([], [], [])
    result = append_dress_supplements(empty, empty, source=[], linked_baseline_indices=[])
    assert result["labels"].shape == result["scores"].shape == (0,)
    assert result["boxes"].shape == (0, 4)
    assert result["masks"].shape == (0, 6, 6)
    with pytest.raises(ValueError, match="image dimensions"):
        append_dress_supplements(empty, prediction([], [], [], (6, 7)))

    old = prediction([1, 2], [.4, .4], [[(1, 1)], [(2, 2)]])
    changed = append_dress_supplements(old, empty)
    changed["scores"] = changed["scores"].astype(np.float64)
    with pytest.raises(ValueError, match="Protected.*scores"):
        assert_protected_output(old, changed)
    changed = splice_dress_control(old, empty)
    changed["masks"] = changed["masks"][::-1].copy()
    with pytest.raises(ValueError, match="Protected.*masks"):
        assert_protected_output(old, changed)


def test_protected_evaluator_metrics_and_positive_control():
    old = prediction(
        [2, 1, 3], [.1, .2, .3], [[(1, 1)], [(2, 2)], [(3, 3)]]
    )
    other = prediction(
        [3, 1, 3, 3], [.9, .4, .8, .7], [[(4, 4)], [(5, 0)], [(5, 5)], [(5, 1)]]
    )
    control = splice_dress_control(old, other)
    assert control["source_indices"].tolist() == [0, 1, 0, 2, 3]
    assert control["scores"][2:].tolist() == other["scores"][[0, 2, 3]].tolist()
    assert_protected_output(old, control)

    true = prediction([1, 2, 3], [.8, .7, .6], [[(2, 2)], [(0, 0)], [(4, 4)]])

    def scores(pred):
        overlaps = np.all(pred["masks"][:, None] == true["masks"][None], axis=(2, 3))
        return evaluate_curves([dict(
            image_id="validation/example", gt_labels=true["labels"].tolist(),
            labels=pred["labels"].tolist(), scores=pred["scores"].tolist(),
            mask_ious=overlaps.astype(float).tolist(),
        )], "mask_ious")["per_class"]

    old_metrics, new_metrics = scores(old), scores(control)
    assert all(new_metrics[str(c)] == old_metrics[str(c)] for c in (1, 2))
    for metric in ("ap", "ap50", "ap75"):
        assert new_metrics["3"][metric] > old_metrics["3"][metric]
