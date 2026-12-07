"""Semantic memory numerics, identity deduplication and repeatable key fitting."""

import numpy as np
import pytest

from multimodal_ecommerce.semantic_tier_adapter import (
    SETTINGS,
    TipCacheAdapter,
    build_cache,
    fit,
)


def training_rows():
    x = np.array(
        [
            [1, 0, 0.1],
            [0.9, 0.1, 0],
            [1, 0.1, 0.1],
            [0, 1, 0.1],
            [0.1, 0.9, 0],
            [0.1, 1, 0.1],
        ],
        np.float32,
    )
    labels = np.array([1, 1, 1, 0, 0, 0])
    groups = np.array(["a", "a", "b", "c", "d", "d"])
    images = np.array(["a1", "a2", "b1", "c1", "d1", "d2"])
    return x, labels, groups, images


def test_cache_balances_classes_and_uses_one_example_per_group_class():
    x, labels, groups, images = training_rows()
    cache = build_cache(x, labels, groups, images, seed=42)
    again = build_cache(x, labels, groups, images, seed=42)
    assert np.bincount(cache.labels).tolist() == [2, 2]
    assert len(set(zip(cache.labels, cache.cache_groups))) == len(cache.labels)
    np.testing.assert_array_equal(cache.keys, again.keys)
    np.testing.assert_array_equal(cache.cache_image_ids, again.cache_image_ids)
    np.testing.assert_allclose(np.linalg.norm(cache.keys, axis=1), 1, atol=1e-6)


def test_affinities_use_dress_other_column_order_and_do_not_mutate_inputs():
    cache = TipCacheAdapter(
        np.eye(2, dtype=np.float32),
        np.array([1, 0]),
        np.array(["a", "b"]),
        np.array(["a1", "b1"]),
        {},
    )
    query = np.array([[2.0, 0.0]], np.float32)
    base = np.array([[0.4, 0.2]], np.float32)
    actual = cache.predict_logits(query, base, alpha=2.0, beta=3.0)
    np.testing.assert_allclose(actual, [[2.4, 0.2 + 2 * np.exp(-3)]], atol=1e-6)
    np.testing.assert_array_equal(query, [[2, 0]])
    np.testing.assert_array_equal(base, np.array([[0.4, 0.2]], np.float32))
    np.testing.assert_array_equal(cache.predict_logits(query, base, alpha=0), base)


def test_fit_trains_only_memory_and_is_repeatable_with_paired_masks(tmp_path):
    x, labels, groups, images = training_rows()
    original = x.copy()
    base = np.zeros((len(x), 2), np.float32)
    hard = labels == 0
    paired = x.copy()
    paired[-1] = np.nan
    paired_logits = base.copy()
    paired_logits[-1] = np.nan
    args = dict(
        base_logits=base,
        paired_gt_features=paired,
        paired_gt_logits=paired_logits,
        seed=42,
    )
    model, receipt = fit(x, labels, groups, images, hard, **args)
    again, other = fit(x, labels, groups, images, hard, **args)
    assert receipt["updates"] == SETTINGS["epochs"]
    assert receipt["hard_negatives"] == 3 and receipt["paired_rows"] == 5
    assert np.isfinite(receipt["losses"]).all()
    np.testing.assert_array_equal(model.keys, again.keys)
    assert receipt["checkpoint_key_sha256"] == other["checkpoint_key_sha256"]
    np.testing.assert_array_equal(x, original)
    path = tmp_path / "memory.npz"
    model.save(path)
    loaded = TipCacheAdapter.load(path)
    assert loaded.metadata == model.metadata
    np.testing.assert_array_equal(
        loaded.predict_logits(x, base), model.predict_logits(x, base)
    )


def test_missing_gt_logits_and_corrupted_cache_are_rejected(tmp_path):
    x, labels, groups, images = training_rows()
    with pytest.raises(ValueError, match="required together"):
        fit(
            x,
            labels,
            groups,
            images,
            np.zeros(len(x), bool),
            base_logits=np.zeros((len(x), 2)),
            paired_gt_features=x,
        )
    model = build_cache(x, labels, groups, images)
    path = tmp_path / "bad.npz"
    model.keys[0] *= 2
    model.save(path)
    with pytest.raises(ValueError, match="invalid"):
        TipCacheAdapter.load(path)


@pytest.mark.parametrize(
    "changes",
    [dict(labels=np.ones(6)), dict(groups=[""] * 6), dict(features=np.zeros((6, 3)))],
)
def test_invalid_training_inputs_fail_before_fitting(changes):
    x, labels, groups, images = training_rows()
    data = dict(features=x, labels=labels, groups=groups, image_ids=images)
    data.update(changes)
    with pytest.raises(ValueError):
        build_cache(**data)
