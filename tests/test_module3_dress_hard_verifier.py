import numpy as np

from multimodal_ecommerce.dress_hard_verifier import Example, choose, compact, evaluate, intersections, relations


def item():
    # One original dress and three protected upper/lower masks. The second
    # and fourth rows are different, real dresses with the wrong native class.
    return Example(
        image_id="validation/100", labels=np.array([3, 1, 2, 1]),
        scores=np.array([.9, .8, .7, .6], dtype=np.float32),
        ids=np.array([1, 2, 3]), supplement_scores=np.array([.5, .4, .3], dtype=np.float32),
        probabilities=np.ones((3, 2)), thresholds=np.array([.3, .4]),
        old_links=(1, 2), old_scores=(.5, .4), dedup=np.eye(4, dtype=bool),
        gt_labels=np.array([3, 3, 2, 3]), mask_ious=np.eye(4), class_targets=np.array([3, 2, 3]),
        x=np.ones((3, 2)), relation=np.zeros((3, 8)), hard=np.array([False, True, False]),
    )


def test_reviewer_replaces_only_false_supplement_and_preserves_native_rows():
    row = item()
    pred = choose(row, np.array([.9, .03, .95]), .8, .10)
    assert pred[0][0] == (1, .5)
    assert [i for i, _ in pred[0]] == [1, 3]
    assert compact(row, pred[0])["labels"] == [3, 1, 2, 1, 3, 3]
    outcome = evaluate([row], [pred], metrics=True)
    assert outcome["withdrawn_false"] == 1 and outcome["added_correct"] == 1
    assert outcome["precision"] == 1 and outcome["checks"]["protected_exact"]
    assert outcome["checks"]["old_correct_preserved"]


def test_append_only_respects_quota_and_counters_lost_true_target():
    row = item()
    assert [j for j, _ in choose(row, np.array([.9, .03, .95]), .8, None)[0]] == [1, 2]
    wrong = choose(row, np.array([.03, .03, .95]), .8, .10)
    result = evaluate([row], [wrong], metrics=False)
    assert result["old_correct_targets_lost"] == 1 and result["withdrawn_correct"] == 1


def test_relation_uses_two_other_regions_and_marks_missing_category():
    mask = np.zeros((4, 6, 4), dtype=bool)
    mask[0, :, 1:3] = True
    mask[1, :3, 1:3] = True
    mask[2, 3:, 1:3] = True
    mask[3, :, 0] = True
    area, overlap = intersections(mask)
    rows = relations(np.array([1, 1, 2, 2]), mask, [0, 3], area, overlap)
    assert rows[0, 6] == rows[0, 7] == 1
    assert rows[1, 0] == rows[1, 3] == 1
