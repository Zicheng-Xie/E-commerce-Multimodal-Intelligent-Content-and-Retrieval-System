import numpy as np
import pytest

from multimodal_ecommerce.dress_rank_calibration import fit_platt, margin_scores, platt_scores


def test_margin_uses_each_heads_cutoff_and_caps_changes():
    thresholds = [0.3, 0.65]
    original = [0.3, 0.3, 0.3, 0.97]
    confidence = [[0.3, 0.65], [1.0, 1.0], [0.0, 0.0], [1.0, 1.0]]

    assert margin_scores(original, confidence, thresholds) == pytest.approx([0.3, 0.4, 0.2, 1.0])


def test_platt_transfers_scores_to_native_scale_and_leaves_outliers_alone():
    thresholds = [0.3, 0.65]
    supplements = np.linspace(0.30, 0.75, 20)
    native = supplements + 0.07
    targets = np.linspace(0.03, 0.92, len(supplements))
    confidence = np.tile(thresholds, (len(supplements), 1))
    fitted = fit_platt(native, targets, supplements, confidence, targets, thresholds)

    assert fitted["status"] == "fitted"
    observed = platt_scores([0.20, 0.43, 0.67, 0.85], [thresholds] * 4, thresholds, fitted)
    assert observed == pytest.approx([0.20, 0.50, 0.74, 0.85])


def test_platt_refuses_to_fit_with_low_support():
    thresholds = [0.3, 0.65]
    native = np.linspace(0.30, 0.75, 20)
    targets = np.linspace(0.03, 0.92, len(native))
    fitted = fit_platt(native, targets, [0.45], [thresholds], [0.5], thresholds)

    assert fitted["status"] == "unavailable"
    assert fitted["supplement"]["status"] == "insufficient_support"
    assert platt_scores([0.53], [[0.7, 0.9]], thresholds, fitted) == pytest.approx([0.53])
