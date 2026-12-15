import numpy as np
import pytest

from module3_lower_confirmation_evaluation import replace_lower_overlaps


@pytest.mark.parametrize("predictions,targets", [(0, 1), (0, 0), (2, 0), (2, 3)])
def test_empty_and_nonempty_axes(predictions, targets):
    original = np.zeros((predictions, targets))
    row = dict(
        labels=[2] * predictions, gt_labels=[2] * targets, mask_ious=original.tolist()
    )
    ids = np.arange(predictions)
    after = np.ones((predictions, targets))
    actual = replace_lower_overlaps(row, ids, after)
    assert actual.shape == (predictions, targets)
    np.testing.assert_array_equal(actual, after)
    assert row["mask_ious"] == original.tolist()


def test_replace_only_selected_lower_candidates():
    row = dict(
        labels=[1, 2, 3],
        gt_labels=[1, 2],
        mask_ious=[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
    )
    actual = replace_lower_overlaps(row, [1], [[0.7, 0.8]])
    np.testing.assert_array_equal(actual, [[0.1, 0.2], [0.7, 0.8], [0.5, 0.6]])
