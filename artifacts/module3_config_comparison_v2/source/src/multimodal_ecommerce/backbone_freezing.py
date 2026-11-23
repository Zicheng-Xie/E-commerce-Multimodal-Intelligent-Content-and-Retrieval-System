"""Separate frozen parameter gradients from BatchNorm state updates."""

import torch

POLICIES = ("legacy", "eval")


def training_mode(model):
    """Keep detection heads training, explicitly enforce configured backbone mode."""
    model.train()
    if getattr(model, "freeze_policy", "legacy") == "eval":
        model.backbone.eval()
    return model


def batchnorm_snapshot(model):
    return {
        name: value.detach().cpu().clone()
        for name, value in model.backbone.named_buffers()
        if name.endswith(("running_mean", "running_var", "num_batches_tracked"))
    }


def batchnorm_difference(before, model):
    after = batchnorm_snapshot(model)
    changed = [name for name in before if not torch.equal(before[name], after[name])]
    return dict(buffers=len(before), changed_buffers=changed, unchanged=not changed)
