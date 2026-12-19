"""An isolated lower branch may only add rows after the complete mainline."""

import numpy as np

from multimodal_ecommerce.lower_prompt_supplement import RULES, append_lower, screening
from multimodal_ecommerce.regression_metrics import evaluate_curves


def prediction(labels, masks):
    labels = np.array(labels, dtype=int)
    count = len(labels)
    boxes = np.array(
        [
            [xx.min(), yy.min(), xx.max() + 1, yy.max() + 1]
            for yy, xx in (np.nonzero(mask) for mask in masks)
        ],
        dtype=np.float32,
    )
    return dict(
        labels=labels,
        masks=np.stack(masks),
        boxes=boxes,
        scores=np.array([0.8] * count, np.float32),
        source=np.full(count, "joint_quality"),
        is_supplement=np.array([i > 1 for i in range(count)]),
        source_indices=np.arange(count),
        linked_baseline_indices=np.array([-1, -1, 0])[:count],
        region_indices=np.arange(count),
    )


def test_dedup_and_independent_quota_preserve_all_mainline_rows():
    shape = (60, 60)

    def rectangle(y, x):
        mask = np.zeros(shape, bool)
        mask[y : y + 10, x : x + 9] = True
        return mask

    original = [rectangle(0, 0), rectangle(0, 18), rectangle(0, 36)]
    base = prediction([1, 2, 3], original)
    new = prediction(
        [2, 2, 2, 2],
        [original[1], rectangle(22, 4), rectangle(22, 22), rectangle(22, 40)],
    )
    new.update(
        scores=np.array([0.85, 0.8, 0.75, 0.7], np.float32),
        alias_scores=np.column_stack(
            (np.array([0.85, 0.8, 0.75, 0.7]), np.full((4, 5), 0.1))
        ),
        query_ids=np.arange(4) + 10,
        alias_indices=np.zeros(4, int),
    )
    ids, audit = screening(base, new, RULES[-1])
    assert ids.tolist() == [1, 2]
    assert [r["reason"] for r in audit] == [
        "existing_lower_duplicate",
        "accepted",
        "accepted",
        "separate_lower_cap",
    ]
    variant = append_lower(base, new, ids, RULES[-1])
    for k, v in base.items():
        np.testing.assert_array_equal(variant[k][: len(v)], v)
    assert variant["labels"].tolist() == [1, 2, 3, 2, 2]
    assert variant["linked_baseline_indices"].tolist() == [-1, -1, 0, -1, -1]
    stable = dict(
        gt_labels=[1, 2, 3],
        labels=base["labels"],
        scores=base["scores"],
        mask_ious=np.eye(3),
    )
    changed = dict(
        gt_labels=stable["gt_labels"],
        labels=variant["labels"],
        scores=variant["scores"],
        mask_ious=np.vstack((np.eye(3), np.zeros((2, 3)))),
    )
    p0 = evaluate_curves([stable], "mask_ious")
    p1 = evaluate_curves([changed], "mask_ious")
    assert all(p0["per_class"][k] == p1["per_class"][k] for k in ("1", "3"))
