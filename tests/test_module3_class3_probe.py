"""Trace parity, geometry and empty-candidate contracts."""

import torch
import pytest
from module3_instances import build
from multimodal_ecommerce.segmentation_probe import (
    filter_trace,
    resize_boxes,
    probe_pixels,
    state_digest,
    match_gt,
    score_fixed_proposals,
)


def test_resize_round_trip_and_empty_boxes():
    boxes = torch.tensor([[4.0, 2.0, 24.0, 12.0]])
    scaled = resize_boxes(boxes, (20, 40), (40, 80))
    assert scaled.tolist() == [[8.0, 4.0, 48.0, 24.0]]
    torch.testing.assert_close(resize_boxes(scaled, (40, 80), (20, 40)), boxes)
    assert resize_boxes(torch.empty(0, 4), (20, 40), (40, 80)).shape == (0, 4)


def test_filter_order_classwise_nms_score_and_topk():
    decoded = torch.tensor(
        [
            [[0.0, 0.0, 10.0, 10.0]] * 4,
            [[0.0, 0.0, 10.0, 10.0]] * 4,
            [[5.0, 5.0, 5.0, 5.0]] * 4,
        ]
    )
    logits = torch.tensor(
        [[0.0, 6.0, 5.0, -10.0], [0.0, 5.0, -10.0, -10.0], [0.0, 6.0, -10.0, -10.0]]
    )
    stages = filter_trace(decoded, logits, (20, 20), 0.05, 0.5, 1)
    assert len(stages["decoded"]["scores"]) == 9
    assert 3 not in stages["score"]["labels"].tolist()
    assert 2 not in stages["size"]["proposal_ids"].tolist()
    assert sorted(stages["nms"]["labels"].tolist()) == [1, 2]
    assert len(stages["final"]["labels"]) == 1
    none = filter_trace(decoded, logits, (20, 20), 1.0, 0.5, 20)
    assert len(none["final"]["labels"]) == 0
    empty = filter_trace(
        torch.empty(0, 4, 4), torch.empty(0, 4), (20, 20), 0.05, 0.5, 20
    )
    assert empty["final"]["boxes"].shape == (0, 4)


def test_trace_matches_real_pixels_only_forward_without_state_changes():
    torch.set_num_threads(2)
    torch.manual_seed(9)
    model = build(freeze_policy="eval", min_size=64, max_size=96)
    before = state_digest(model)
    pixels = torch.rand(3, 64, 80)
    probe = probe_pixels(model, pixels)
    assert probe["standard_forward_matches"]
    fixed_logits, fixed_scores = score_fixed_proposals(
        model, pixels, probe["proposals"], probe["resized_hw"]
    )
    torch.testing.assert_close(fixed_logits, probe["logits"])
    torch.testing.assert_close(fixed_scores, probe["scores"])
    with pytest.raises(ValueError, match="resize identity"):
        score_fixed_proposals(model, pixels, probe["proposals"], (32, 32))
    assert before == state_digest(model)
    gt = dict(
        boxes=torch.tensor([[0.0, 0.0, 50.0, 50.0]]),
        labels=torch.tensor([3]),
        masks=torch.ones(1, 64, 80, dtype=torch.uint8),
    )
    assert len(match_gt(probe, gt)) == 1


def test_empty_proposals_and_predictions_are_explicit():
    probe = dict(
        original_hw=(10, 20),
        resized_hw=(20, 40),
        proposals=torch.empty(0, 4),
        scores=torch.empty(0, 4),
        logits=torch.empty(0, 4),
        stages=filter_trace(
            torch.empty(0, 4, 4), torch.empty(0, 4), (20, 40), 0.05, 0.5, 20
        ),
        prediction=dict(
            boxes=torch.empty(0, 4),
            labels=torch.empty(0, dtype=torch.long),
            masks=torch.empty(0, 1, 10, 20),
        ),
    )
    gt = dict(
        boxes=torch.tensor([[0.0, 0.0, 5.0, 5.0]]),
        labels=torch.tensor([3]),
        masks=torch.ones(1, 10, 20, dtype=torch.uint8),
    )
    record = match_gt(probe, gt)[0]
    assert record["best_proposal_id"] is None and record["p3"] is None
    assert not record["rpn_recalled_50"] and record["final_target_mask_iou"] == 0.0
