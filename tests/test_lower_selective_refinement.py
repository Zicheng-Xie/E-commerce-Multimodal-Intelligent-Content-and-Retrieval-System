"""Boundary containment and protection do not depend on ground-truth labels."""

import inspect

import numpy as np
import pytest

from multimodal_ecommerce.lower_selective_refinement import (
    acceptance,
    apply_lower,
    boundary_mask,
    pair_features,
)


def test_only_original_boundary_band_can_change():
    old = np.zeros((100, 120), bool)
    old[20:80, 30:90] = True
    new = np.zeros_like(old)
    new[10:90, 20:100] = True
    new[45:55, 55:65] = False
    candidate, receipt = boundary_mask(old, new)
    assert receipt["radius"] == 2
    np.testing.assert_array_equal(candidate[40:60, 45:75], old[40:60, 45:75])
    assert not candidate[:17].any() and not candidate[83:].any()
    assert receipt["changed_pixels"] > 0
    same, _ = boundary_mask(old, np.zeros_like(old))
    np.testing.assert_array_equal(same, old)
    empty, _ = boundary_mask(np.zeros_like(old), new)
    assert not empty.any()


def test_lower_changes_cannot_modify_upper_dress_or_ranking():
    p = dict(
        labels=np.array([1, 2, 3, 3]),
        masks=np.ones((4, 10, 10), bool),
        scores=np.array([0.7, 0.8, 0.9, 0.3]),
        boxes=np.array([[0, 0, 10, 10]] * 4),
    )
    m = np.zeros((1, 10, 10), bool)
    m[:, 3:7, 3:7] = True
    out = apply_lower(p, np.array([1]), m)
    np.testing.assert_array_equal(out["masks"][[0, 2, 3]], p["masks"][[0, 2, 3]])
    for k in p:
        if k != "masks":
            assert out[k] is p[k]
    keep = apply_lower(p, np.array([1]), m, np.array([False]))
    np.testing.assert_array_equal(keep["masks"], p["masks"])
    for index in (0, 2, 3):
        with pytest.raises(ValueError):
            apply_lower(p, np.array([index]), m)


def test_pair_features_are_finite_image_geometry_only():
    a = np.zeros((2, 10, 12), bool)
    b = a.copy()
    a[1, 2:7, 2:7] = True
    b[1, 2:8, 2:7] = True
    result = pair_features(a, b)
    assert result.shape == (2, 10) and np.isfinite(result).all()
    assert tuple(inspect.signature(pair_features).parameters) == (
        "original",
        "candidate",
    )
    assert pair_features(a[:0], b[:0]).shape == (0, 10)


def test_acceptance_requires_real_changes_and_each_metric_protection():
    base = dict(
        per_class={c: dict(ap=0.5, ap50=0.7, ap75=0.5) for c in ("1", "2", "3")}
    )
    result = dict(
        per_class={**base["per_class"], "2": dict(ap=0.51, ap50=0.7, ap75=0.51)}
    )
    geo = dict(best_mask_iou=0.7, dice=0.8, boundary_f1=0.6)
    assert acceptance(result, base, geo, geo, 5)["passed"]
    assert not acceptance(result, base, geo, geo, 0)["passed"]
    assert not acceptance(result, base, dict(geo, boundary_f1=0.59), geo, 5)["passed"]
    result["per_class"]["2"]["ap50"] = 0.69
    assert not acceptance(result, base, geo, geo, 5)["passed"]
