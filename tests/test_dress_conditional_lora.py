import numpy as np
import pytest

from multimodal_ecommerce.dress_conditional_lora import (
    LOOSE_CUTOFFS,
    apply_triggered_masks,
    hem_roi,
    hem_stability,
    trigger_mask,
)


def test_hem_stability_uses_padded_lower_third_and_ignores_distant_pixels():
    logits = np.full((20, 20), -2.0)
    logits[2:14, 4:12] = 2.0
    logits[14, 4:12] = -0.5
    logits[:5, 15:19] = -0.1
    assert hem_roi(logits) == (2, 8, 14, 16)
    assert hem_stability(logits) == pytest.approx(48 / 56)

    logits = np.full((20, 20), -2.0)
    logits[-4:, -4:] = 2.0
    assert hem_roi(logits) == (14, 16, 20, 20)
    assert hem_stability(logits) == 1.0


def test_missing_signals_and_precommitted_threshold_boundaries():
    assert np.isnan(hem_stability(np.full((10, 10), -2.0)))
    assert np.isnan(hem_stability(np.array([[2.0, np.nan]])))
    quality = [0.84, 0.85, 0.94, np.nan, 1.05, 0.80]
    stability = [0.89, 0.70, 0.94, 0.30, 0.40, np.nan]
    assert trigger_mask(quality, stability, "and").tolist() == [
        True,
        False,
        False,
        False,
        False,
        False,
    ]
    assert trigger_mask(
        quality,
        stability,
        "and",
        quality_cutoff=LOOSE_CUTOFFS[0],
        stability_cutoff=LOOSE_CUTOFFS[1],
    ).tolist() == [True, True, True, False, False, False]
    assert trigger_mask(quality, stability, "quality").tolist() == [
        True,
        False,
        False,
        False,
        False,
        True,
    ]
    assert trigger_mask(quality, stability, "stability").tolist() == [
        True,
        True,
        False,
        True,
        True,
        False,
    ]


def test_conditional_lora_preserves_rows_and_exact_frozen_adapter_fallback():
    original = np.zeros((6, 4, 4), dtype=bool)
    original[:, :, :2] = True
    baseline = dict(
        labels=np.array([1, 3, 3, 3, 3, 3]),
        masks=original,
        scores=np.array([0.8, 0.7, 0.6, 0.55, 0.72, 0.9], dtype=np.float32),
        boxes=np.tile([[0.0, 0.0, 4.0, 4.0]], (6, 1)),
        source=np.full(6, "v4"),
    )
    proposals = ~original[1:].copy()
    proposals[2] = False
    proposals[4] = original[5]
    result, trace = apply_triggered_masks(
        baseline,
        [1, 2, 3, 4, 5],
        proposals,
        [True, True, True, False, True],
        adapted_valid=[True, False, True, True, True],
    )
    assert [item["reason"] for item in trace] == [
        "adapted",
        "invalid_adapter_mask",
        "invalid_adapter_mask",
        "not_triggered",
        "same_mask",
    ]
    assert trace[0]["applied"]
    np.testing.assert_array_equal(result["masks"][1], proposals[0])
    np.testing.assert_array_equal(
        result["masks"][[0, 2, 3, 4, 5]], original[[0, 2, 3, 4, 5]]
    )
    for key in baseline.keys() - {"masks"}:
        assert result[key] is baseline[key]
    with pytest.raises(ValueError, match="only replace existing dress rows"):
        apply_triggered_masks(baseline, [0], proposals[:1], [True])
