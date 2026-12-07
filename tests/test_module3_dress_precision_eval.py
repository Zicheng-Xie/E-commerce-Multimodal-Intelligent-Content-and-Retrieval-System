import numpy as np

from multimodal_ecommerce.dress_hard_verifier import Example, choose
from multimodal_ecommerce.dress_precision_eval import bootstrap, evaluate, select_threshold


def example(image_id="validation/1"):
    return Example(
        image_id=image_id, labels=np.array([1, 2, 1, 1]), scores=np.array([.9, .8, .7, .6]),
        ids=np.arange(4), supplement_scores=np.array([.97, .70, .82, .89]), probabilities=np.zeros((4, 2)),
        thresholds=np.zeros(2), old_links=(0,), old_scores=(.97,), dedup=np.eye(4, dtype=bool),
        gt_labels=np.array([3, 2, 3, 3]), mask_ious=np.eye(4), class_targets=np.array([3, 2, 3, 3]),
        x=np.ones((4, 2)), relation=np.zeros((4, 8)), hard=np.zeros(4, dtype=bool),
    )


def test_threshold_is_inclusive_and_largely_improves_without_removing_a_dual_prediction():
    row = example()
    baseline = choose(row, np.array([.5, .99, .49, .45]), .5, None)
    p = np.array([.05, .1, .75, .2])
    selected, grid = select_threshold([row], [baseline], [p])
    assert selected["threshold"] == .75 and selected["eligible"]
    assert len(grid) == 14
    candidate = choose(row, p, selected["threshold"], None)
    result = evaluate([row], [baseline], [candidate], probabilities=[p])
    assert result["passed"] and result["checks"]["protected_exact"]
    assert result["removed_false"] == result["added_correct"] == 1
    assert result["precision"] == 1.0 and result["baseline_precision"] == .5
    audits = {r["native_index"]: r for r in result["audit"]}
    assert audits[0]["action"] == "retained" and audits[0]["source"] == "dual"
    assert audits[1]["action"] == "removed" and audits[1]["baseline_error_type"] == "clear_upper_lower"
    assert audits[2]["action"] == "added" and audits[2]["candidate_target"] == 2
    assert audits[3]["decision"] == "below_threshold" and audits[3]["verifier_score"] == .2


def test_target_retention_credits_a_different_proposal_for_the_same_dress():
    row = example()
    row.mask_ious[3] = [.05, .03, .85, 0.]
    baseline = choose(row, np.array([.5, .1, .9, .3]), .5, None)
    candidate = choose(row, np.array([.5, .1, .3, .9]), .5, None)
    result = evaluate([row], [baseline], [candidate], metrics=False)

    assert result["hard_correct_retained"] == result["baseline_hard_correct"] == 1
    assert result["hard_correct_lost"] == result["hard_correct_new"] == result["added_correct"] == 0
    assert result["added"] == result["removed"] == 1
    assert result["unmatched_clear_upper_lower"] == 0
    removed_parent = ([(3, .89)], {})
    assert not evaluate([row], [baseline], [removed_parent])["checks"]["protected_exact"]


def test_group_bootstrap_resamples_paired_groups_and_handles_zero_supplements():
    a, b, c = [example(f"validation/{i}") for i in range(3)]
    p = np.array([.5, .9, .1, .1])
    q = np.array([.5, .1, .9, .1])
    old = [choose(i, p, .5, None) for i in [a, b, c]]
    new = [choose(i, q, .5, None) for i in [a, b]] + [old[-1]]
    data = ([a, b, c], old, new, ["group1", "group1", "group2"])
    result = bootstrap(*data, repetitions=12, seed=11)
    assert result == bootstrap(*data, repetitions=12, seed=11)
    assert result["groups"] == 2 and result["affected_groups"] == 1
    assert result["delta_pp"]["ap"]["valid_repetitions"] == 12
    blank = example()
    blank.old_links, blank.old_scores = (), ()
    no_predictions = choose(blank, np.zeros(4), .5, None)
    summary = evaluate([blank], [no_predictions], [no_predictions])
    assert summary["precision"] == 0 and summary["retention"] == 1
    assert not summary["passed"]
