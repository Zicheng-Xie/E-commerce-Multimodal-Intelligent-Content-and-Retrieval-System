"""Freeze policy, bounded AP equivalence and resume contract checks."""

import numpy as np
import pytest
import torch
from module3_instances import build
from module3_freeze_experiment import checkpoint, restore
from multimodal_ecommerce.backbone_freezing import (
    training_mode,
    batchnorm_snapshot,
    batchnorm_difference,
)
from multimodal_ecommerce.instance_accumulator import InstanceAccumulator
from multimodal_ecommerce.instance_metrics import instance_ap


def test_eval_backbone_stats_and_head_gradients():
    torch.set_num_threads(2)
    torch.manual_seed(1)
    model = build(freeze_policy="eval")
    before = batchnorm_snapshot(model)
    training_mode(model)
    assert not model.backbone.training
    assert model.rpn.training and model.roi_heads.training
    assert all(not p.requires_grad for p in model.backbone.parameters())
    gt = dict(
        boxes=torch.tensor([[10.0, 10.0, 60.0, 60.0]]),
        labels=torch.tensor([1]),
        masks=torch.ones((1, 80, 80), dtype=torch.uint8),
    )
    loss = sum(model([torch.rand(3, 80, 80)], [gt]).values())
    loss.backward()
    assert torch.isfinite(loss)
    assert model.roi_heads.box_predictor.cls_score.weight.grad.norm() > 0
    assert batchnorm_difference(before, model)["unchanged"]
    model.eval()
    training_mode(model)
    assert not any(
        m.training
        for m in model.backbone.modules()
        if isinstance(m, torch.nn.BatchNorm2d)
    )


def test_legacy_preserved():
    model = build(freeze_policy="legacy")
    training_mode(model)
    assert all(
        m.training
        for m in model.backbone.modules()
        if isinstance(m, torch.nn.BatchNorm2d)
    )
    with pytest.raises(ValueError):
        build(freeze_policy="other")


def test_bounded_ap_equals_reference():
    rng = np.random.default_rng(42)
    rows = []
    for _ in range(5):
        masks = rng.random((3, 6, 6)) > 0.5
        rows.append(
            dict(
                gt_labels=[1, 2, 2],
                gt_masks=masks,
                labels=[2, 1, 2, 3],
                masks=[masks[1], masks[0], masks[2], np.zeros((6, 6))],
                scores=[0.8, 0.7, 0.5, 0.4],
            )
        )
    rows.append(
        dict(gt_labels=[4], gt_masks=[np.ones((6, 6))], labels=[], masks=[], scores=[])
    )
    acc = InstanceAccumulator()
    for row in rows:
        acc.update(row)
    assert acc.compute() == instance_ap(rows)
    assert all("masks" not in row and "gt_masks" not in row for row in acc.images)
    with pytest.raises(ValueError):
        acc.update(dict(gt_labels=[1], gt_masks=[], labels=[], masks=[], scores=[]))


def test_restore_rejects_changed_policy_or_subset(tmp_path):
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    config = {"freeze_policy": "eval"}
    identity = {"subset": "hash"}
    p = tmp_path / "c.pt"
    checkpoint(p, model, opt, 100, 25, config, identity)
    assert restore(p, model, opt, config, identity)["step"] == 100
    with pytest.raises(ValueError):
        restore(p, model, opt, {"freeze_policy": "legacy"}, identity)
    with pytest.raises(ValueError):
        restore(p, model, opt, config, {"subset": "other"})
