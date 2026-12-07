"""Preserve the selected study policy in the image-only runtime."""

from types import SimpleNamespace

import numpy as np

from multimodal_ecommerce.module3_hard_runtime import append_verified


def baseline(labels, masks, links=()):
    n = len(labels)
    count = n - len(links)
    regions = np.r_[np.arange(count), np.asarray(links, dtype=int)]
    return dict(labels=np.array(labels), masks=np.asarray(masks), scores=np.full(n, .42, dtype=np.float32),
                boxes=np.tile(np.array([0, 0, 8, 8], np.float32), (n, 1)),
                is_supplement=np.arange(n) >= count, source=np.full(n, "dual_clip_agreement"),
                source_indices=regions.copy(), linked_baseline_indices=np.r_[np.full(count, -1), regions[count:]],
                region_indices=regions)


def test_hard_verifier_keeps_existing_rows_and_uses_only_remaining_quota():
    masks = np.eye(8, dtype=bool)[:, None, :] & np.ones((1, 8, 1), dtype=bool)
    old = baseline([1, 2, 1, 3], masks[[0, 1, 2, 0]], (0,))
    head = SimpleNamespace(predict_proba=lambda _: np.array([.8, .51, .95]))
    result, trace = append_verified(old, np.arange(3), np.zeros((3, 2), np.float32),
                                    np.array([.9, .95, .2]), head, .5, .65)

    assert {i: t[0] for i, t in trace.items()} == {0: "retained", 2: "added", 1: "quota"}
    for key, values in old.items():
        np.testing.assert_array_equal(result[key][:-1], values)
    assert result["source"][-1] == "hard_verifier"
    assert result["linked_baseline_indices"][-1] == result["region_indices"][-1] == 2
    assert result["scores"][-1] == np.float32(.2)
    np.testing.assert_array_equal(result["masks"][-1], masks[2])


def test_hard_verifier_deduplicates_against_final_native_dress_and_handles_no_candidates():
    full = np.ones((8, 8), dtype=bool)
    old = baseline([1, 3], [np.tri(8, dtype=bool), full])
    head = SimpleNamespace(predict_proba=lambda _: np.array([.5]))
    result, trace = append_verified(old, np.array([0]), np.zeros((1, 2), np.float32),
                                    np.array([.9]), head, .5, .65)

    assert trace == {0: ("duplicate_mask", .5)}
    assert result is old
    assert append_verified(old, [], None, [], None, .5, .65) == (old, {})
