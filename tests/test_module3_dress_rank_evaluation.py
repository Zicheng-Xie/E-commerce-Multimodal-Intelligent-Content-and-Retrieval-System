import numpy as np
import pytest

from multimodal_ecommerce.dress_rank_evaluation import apply_rank_scores, assert_score_only, evaluate


def test_raw_score_change_only_applies_to_retained_dress_supplement():
    prediction = dict(
        labels=np.array([1, 2, 3, 3]),
        scores=np.array([.2, .3, .6, .5], np.float32),
        boxes=np.zeros((4, 4), np.float32),
        masks=np.zeros((4, 4, 4), bool),
        is_supplement=np.array([False, False, False, True]),
        linked_baseline_indices=np.array([-1, -1, -1, 1]),
    )
    rescored = apply_rank_scores(prediction, [.8])
    np.testing.assert_array_equal(rescored["scores"], np.array([.2, .3, .6, .8], np.float32))
    assert prediction["scores"][-1] == .5
    changed = dict(rescored, scores=np.array([.2, .3, .9, .8], np.float32))
    with pytest.raises(ValueError, match="native prediction score changed"):
        assert_score_only(prediction, changed)
    changed = dict(rescored, linked_baseline_indices=np.array([-1, -1, -1, 0]))
    with pytest.raises(ValueError, match="linked_baseline_indices changed"):
        assert_score_only(prediction, changed)


def _row(image, *, target, rows, scores, overlaps, new, outcomes):
    return dict(image_id=image, gt_labels=target, labels=rows,
                scores=np.array(scores, np.float32).tolist(), mask_ious=overlaps,
                supplement_indices=new,
                additions=[dict(image_id=image, instance=i, outcome=outcome)
                           for i, outcome in zip(new, outcomes, strict=True)])


def test_evaluation_rescores_global_dress_rank_with_frozen_recovery():
    false = _row("z", target=[2], rows=[2, 3], scores=[.9, .8], overlaps=[[1], [1]],
                 new=[1], outcomes=["real_upper_or_lower"])
    true = _row("a", target=[1, 3], rows=[1, 3], scores=[.9, .4], overlaps=[[1, 0], [0, 1]],
                 new=[1], outcomes=["recovered_wrong_class"])
    result = evaluate([false, true], {"ranked": [[.8], [.8]]}, top_ks=(1, 2))
    before, after = result["baseline"], result["ranked"]
    assert before["recovery"] == after["recovery"] and before["recovery"]["recovered"] == 1
    assert before["ranking"]["top1"]["false_positives"] == 1
    assert after["ranking"]["top1"]["false_positives"] == 0
    assert after["ranking"]["correct_supplement_ranks"][0]["rank"] == 1
    assert after["gate"]["passed"] and after["delta_pp"]["ap"] > 0
