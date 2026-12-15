"""Prevent cross-class AP changes when swapping one or both scoring branches."""

import numpy as np
import pytest

from module3_classwise_boundary import band_features
from multimodal_ecommerce.classwise_quality import apply_scores
from multimodal_ecommerce.regression_metrics import evaluate_curves


def test_combining_two_score_updates_preserves_protected_curves():
    row = dict(
        image_id="validation/example",
        gt_labels=[1, 2, 3],
        labels=[1, 2, 3, 1, 2],
        scores=[0.3, 0.4, 0.7, 0.55, 0.6],
        mask_ious=[
            [0.92, 0.95, 0],
            [0.86, 0.93, 0],
            [0, 0, 0.88],
            [0.20, 0.90, 0],
            [0.80, 0.12, 0],
        ],
    )
    upper = apply_scores(row, 1, [0, 3], [0.99, 0.01], 0.5)
    lower = apply_scores(row, 2, [1, 4], [0.99, 0.01], 0.5)
    joint = apply_scores(upper, 2, [1, 4], [0.99, 0.01], 0.5)

    def curves(prediction):
        return evaluate_curves([prediction], "mask_ious")["per_class"]

    reference, both = curves(row), curves(joint)
    for cat, branch in (("1", upper), ("2", lower)):
        assert both[cat] == curves(branch)[cat]
        assert both[cat]["ap"] > reference[cat]["ap"]
    assert both["3"] == reference["3"]
    assert joint["mask_ious"] is row["mask_ious"]
    with pytest.raises(ValueError, match="slots"):
        apply_scores(row, 1, [0, 2], [0.99, 0.01], 0.5)


def test_boundary_features_stay_near_original_mask_in_box_space():
    mask = np.zeros((30, 25), bool)
    mask[6:24, 7:21] = True
    img = np.zeros((30, 25, 3), np.uint8)
    where, features = band_features(img, mask, np.array([8, 7, 20, 23]))
    y, x = where
    assert len(y) == len(x) == len(features)
    assert len(y) > 0
    assert np.all((y >= 5) & (y < 25) & (x >= 6) & (x < 22))
    assert not np.any((x == 14) & (y == 15))
    np.testing.assert_array_equal(features[:, 7], mask[where])
    assert np.abs(features[:, 6]).max() <= 1
