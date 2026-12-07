import numpy as np

from multimodal_ecommerce.dress_protected_output import append_dress_supplements
from multimodal_ecommerce.dress_protected_study import (
    advancement, compact_with_delta, local_candidate_indices, summarize_records,
)
from multimodal_ecommerce.regression_metrics import evaluate_curves


def test_recovery_uses_gt_only_for_evaluation_and_counts_redundancy():
    masks = np.zeros((3, 6, 9), dtype=bool)
    masks[0, :4, :3] = True
    masks[1, :2, 5:] = True
    masks[2, 4:, 5:] = True
    base = {
        "masks": masks,
        "labels": np.array([1, 1, 2]),
        "boxes": np.array([[0, 0, 3, 4], [5, 0, 9, 2], [5, 4, 9, 6]], dtype=np.float32),
        "scores": np.array([.6, .8, .5], dtype=np.float32),
    }
    assert local_candidate_indices(base).tolist() == [0, 1, 2]
    additions = {k: v[:2].copy() for k, v in base.items()}
    additions["labels"][:] = 3
    output = append_dress_supplements(base, additions, linked_baseline_indices=np.array([0, 1]))
    gt = (np.array([3, 1, 2]), masks, base["boxes"])
    compact, edits = compact_with_delta("validation/123", base, output, gt)
    before, _ = compact_with_delta("validation/123", base, base, gt)
    counts = summarize_records(edits)
    assert counts == {
        "added": 2, "recovered": 1, "incremental_precision": .5,
        "counts": {"recovered_wrong_class": 1, "real_upper_or_lower": 1},
    }
    old, new = (evaluate_curves([v], "mask_ious") for v in (before, compact))
    assert all(old["per_class"][c] == new["per_class"][c] for c in ("1", "2"))
    gate = advancement(old, new, counts, dict(min_dress_ap_gain=.005, min_dress_ap50_gain=.005,
                                              min_added_precision=.8), 1)
    assert gate["checks"]["protected_exact"] and not gate["checks"]["repair_precision"]
    assert not gate["passed"]
