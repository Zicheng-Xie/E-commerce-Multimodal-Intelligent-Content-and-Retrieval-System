import numpy as np
import pytest
from PIL import Image

from multimodal_ecommerce.dress_visual_verifier import (
    NEUTRAL_RGB, Verifier, _group_folds, choose_threshold, fit_verifier, proposal_views,
)


def test_masked_view_removes_background_but_preserves_context():
    pixels = np.full((50, 30, 3), (210, 20, 20), dtype=np.uint8)
    mask = np.zeros(pixels.shape[:2], dtype=bool)
    mask[5:45, 8:22] = True
    mask[18:32, 12:18] = False
    pixels[mask] = (10, 220, 20)
    foreground, context = proposal_views(Image.fromarray(pixels), mask, [8, 5, 22, 45], size=40)
    assert foreground.size == context.size == (40, 40)
    assert foreground.getpixel((20, 22)) == NEUTRAL_RGB
    assert context.getpixel((20, 22)) == (210, 20, 20)
    assert foreground.getpixel((20, 36)) == (10, 220, 20)
    tight_foreground, tight_context = proposal_views(pixels, mask, [8, 5, 22, 19], size=40)
    np.testing.assert_array_equal(tight_foreground, foreground)
    np.testing.assert_array_equal(tight_context, context)
    with pytest.raises(ValueError, match="nonempty"):
        proposal_views(pixels, np.zeros_like(mask), [8, 5, 22, 45])


def test_threshold_keeps_ties_and_respects_hard_negative_gate():
    scores = np.array([.98, .95, .93, .80, .80, .70])
    targets = np.array([1, 1, 0, 1, 0, 1])
    hard = targets == 0
    first = choose_threshold(scores, targets, min_precision=.8, min_accepts=2)
    assert first["threshold"] == .95
    assert first["accepted"] == 2
    no_cutoff = choose_threshold(scores, targets, min_precision=.6, min_accepts=3,
                                 hard_negative=hard, max_hard_negative_fpr=0.)
    assert no_cutoff["threshold"] is None
    assert no_cutoff["hard_negative_total"] == 2


def test_oof_train_groups_do_not_cross_folds():
    keys = np.array([f"train/{i // 2}" for i in range(40)])
    y = np.array([0, 0, 0, 1] * 10)
    assignments = _group_folds(keys, y, 5, 42)
    assert set(assignments) == set(range(5))
    for key in np.unique(keys):
        assert np.unique(assignments[keys == key]).size == 1


def test_train_only_calibration_round_trip(tmp_path):
    import torch

    keys = np.array([f"train/{i // 2}" for i in range(40)])
    y = np.array([0, 0, 0, 1] * 10)
    x = np.column_stack([y, 1-y]).astype(np.float32)
    n_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        verifier, receipt = fit_verifier(x, y, keys, min_precision=.9, min_accepts=5)
    finally:
        torch.set_num_threads(n_threads)
    assert receipt["operating_point"]["precision"] == 1.
    assert verifier.accept(x).sum() == y.sum()
    path = tmp_path / "verifier.npz"
    verifier.save(path)
    loaded = Verifier.load(path)
    np.testing.assert_array_equal(verifier.predict_proba(x), loaded.predict_proba(x))
    keys[0] = "test/001"
    with pytest.raises(ValueError, match="official train"):
        fit_verifier(x, y, keys)
