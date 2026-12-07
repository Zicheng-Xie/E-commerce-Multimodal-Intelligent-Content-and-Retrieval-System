import numpy as np

from multimodal_ecommerce.dress_prompt_supplement_evaluation import (
    evaluate_prompt_supplements,
    prompt_supplement_row,
)


def _prediction(labels, masks, sources=None):
    count = len(labels)
    prediction = dict(
        labels=np.array(labels, dtype=np.int64),
        masks=np.asarray(masks, dtype=bool).reshape(count, 8, 8),
        boxes=np.tile(np.asarray([0, 0, 8, 8], dtype=np.float32), (count, 1)),
        scores=np.full(count, .7, dtype=np.float32),
    )
    if sources is not None:
        prediction.update(
            is_supplement=np.array([source != "v4" for source in sources], dtype=bool),
            source=np.array(sources, dtype="U19"),
            linked_baseline_indices=np.full(count, -1, dtype=np.int64),
        )
    return prediction


def _pair(*, original_whole=False, already_covered=False, append=True):
    target = np.zeros((8, 8), bool)
    target[:, 1:6] = True
    upper = target.copy()
    upper[3:] = False
    lower = target.copy()
    lower[:5] = False
    labels = [1] if original_whole else [1, 2]
    masks = [target] if original_whole else [upper, lower]
    native = _prediction(labels, masks)
    sources = ["v4"] * len(labels)
    if already_covered:
        labels = [*labels, 3]
        masks = [*masks, target]
        sources = [*sources, "dual_clip_agreement"]
    baseline = _prediction(labels, masks, sources)
    candidate = _prediction([*labels, 3], [*masks, target], [*sources, "one-piece dress"]) if append else baseline
    gt = (np.array([3]), np.stack([target]), np.array([[0, 0, 8, 8]], dtype=np.float32))
    proposals = _prediction([3], [target])
    return prompt_supplement_row("validation/000001", native, baseline, candidate, gt, proposals=proposals)


def test_prompt_recovers_distinct_whole_dress_from_existing_partial_masks():
    result = evaluate_prompt_supplements([_pair()])
    d = result["proposal_coverage"]["counts"]
    assert d["missed_without_original_whole"] == 1
    assert d["genuinely_missing_with_raw_mask_at_50"] == 1
    assert d["missing_whole_recovered"] == 1
    assert result["additional"]["by_source"]["one-piece dress"]["recovered"] == 1
    assert result["gate"]["passed"]


def test_existing_whole_wrong_class_repair_does_not_count_as_new_whole():
    result = evaluate_prompt_supplements([_pair(original_whole=True)])
    assert result["additional"]["recovery"]["counts"] == {"recovered_wrong_class": 1}
    assert result["proposal_coverage"]["counts"]["original_whole_wrong_class_recovered"] == 1
    assert result["gate"]["checks"]["dress_ap_improved"]
    assert not result["gate"]["checks"]["genuinely_missing_whole_recovered"]
    assert not result["gate"]["passed"]


def test_raw_proposal_ceiling_is_measured_independently_from_admission():
    result = evaluate_prompt_supplements([_pair(append=False)])
    coverage = result["proposal_coverage"]
    assert coverage["counts"]["genuinely_missing_with_raw_box_at_50"] == 1
    assert coverage["counts"]["genuinely_missing_with_retained_mask_at_50"] == 0
    assert coverage["details"][0]["recovery"] is None
    assert not result["gate"]["passed"]


def test_prompt_duplicate_of_stage1_supplement_is_identified():
    result = evaluate_prompt_supplements([_pair(original_whole=True, already_covered=True)])
    assert result["additional"]["recovery"]["counts"] == {"redundant": 1}
    assert result["additional"]["additions"][0]["baseline_covered"]
    assert result["proposal_coverage"]["counts"]["stage1_missed_dress_targets"] == 0
    assert not result["gate"]["passed"]
