"""Train-only fusion of frozen G0 features and OpenCLIP dress crop embeddings."""

from __future__ import annotations

import math

import numpy as np

from multimodal_ecommerce.ap50_head import FEATURE_NAMES
from multimodal_ecommerce.dress_visual_verifier import (
    Verifier,
    _group_folds,
    choose_threshold,
)

GEOMETRY_DIM = 36
VISUAL_DIM = 1024
L2 = 0.03
HARD_NEGATIVE_WEIGHT = 2.0


def _fit_linear(features, targets, hard, visual_weight):
    import torch
    import torch.nn.functional as F

    prior = targets.mean()
    if not 0 < prior < 1:
        raise ValueError("Each training fold needs both classes")
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale = np.where(scale < 1e-6, 1.0, scale).astype(np.float32)
    factors = np.ones(features.shape[1], dtype=np.float32)
    factors[GEOMETRY_DIM:] = visual_weight
    x = torch.from_numpy((features - mean) / scale * factors)
    y = torch.from_numpy(targets.astype(np.float32))
    sample_weights = torch.from_numpy(
        np.where(hard, HARD_NEGATIVE_WEIGHT, 1.0).astype(np.float32)
    )
    weight = torch.zeros(x.shape[1], requires_grad=True)
    bias = torch.tensor(
        float(np.log(prior / (1 - prior))), dtype=torch.float32, requires_grad=True
    )
    optimizer = torch.optim.LBFGS(
        [weight, bias], max_iter=70, line_search_fn="strong_wolfe"
    )

    def objective():
        optimizer.zero_grad()
        loss = (
            F.binary_cross_entropy_with_logits(
                x @ weight + bias, y, weight=sample_weights, reduction="sum"
            )
            / sample_weights.sum()
            + L2 / 2 * weight.square().sum()
        )
        loss.backward()
        return loss

    optimizer.step(objective)
    if not torch.isfinite(weight).all() or not torch.isfinite(bias):
        raise ValueError("The fusion verifier fit produced nonfinite parameters")
    # Store effective coefficients for the ordinary Verifier prediction interface.
    return Verifier(
        mean, scale, weight.detach().numpy() * factors, float(bias.detach()), None
    )


def fit_fusion(
    features,
    targets,
    image_keys,
    *,
    hard_negative,
    visual_weight,
    seed,
    folds,
    min_precision,
    min_accepts,
) -> tuple[Verifier, dict]:
    """Fit and calibrate the fixed 36+1024 layout on image-grouped train only.

    Each fold fits its own feature normalization. Visual scaling is applied
    inside the regularized objective so it cannot be canceled by normalization.
    Columns are FEATURE_NAMES, 512 masked crop features, and 512 context crop
    features from frozen OpenCLIP.
    """
    x = np.asarray(features, dtype=np.float32)
    y, keys, hard = map(np.asarray, (targets, image_keys, hard_negative))
    if (
        len(FEATURE_NAMES) != GEOMETRY_DIM
        or x.ndim != 2
        or x.shape[1] != GEOMETRY_DIM + VISUAL_DIM
        or y.shape != (len(x),)
        or keys.shape != y.shape
        or hard.shape != y.shape
        or hard.dtype != bool
    ):
        raise ValueError("Expected the fixed 36 G0 + 1,024 OpenCLIP feature layout")
    if (
        not math.isfinite(visual_weight)
        or not 0 < visual_weight <= 1
        or folds < 2
        or not np.isfinite(x).all()
        or not np.isin(y, [-1, 0, 1]).all()
        or np.any(hard & (y != 0))
        or any(
            not isinstance(k, str) or not k.startswith("train/") or len(k) <= 6
            for k in keys
        )
    ):
        raise ValueError("Invalid train-only fusion input")
    chosen = y >= 0
    x, y, keys, hard = x[chosen], y[chosen].astype(np.int64), keys[chosen], hard[chosen]
    assignments = _group_folds(keys, y, folds, seed)
    oof = np.full(len(y), np.nan)
    fold_records = []
    for fold in range(folds):
        valid = assignments == fold
        if not valid.any() or np.intersect1d(keys[valid], keys[~valid]).size:
            raise ValueError("Image groups crossed a fold or left a fold empty")
        fitted = _fit_linear(x[~valid], y[~valid], hard[~valid], visual_weight)
        oof[valid] = fitted.predict_proba(x[valid])
        fold_records.append(
            dict(
                fold=fold,
                heldout_images=len(set(keys[valid])),
                candidates=int(valid.sum()),
                positives=int(y[valid].sum()),
            )
        )
    op = choose_threshold(
        oof, y, min_precision=min_precision, min_accepts=min_accepts, hard_negative=hard
    )
    model = _fit_linear(x, y, hard, visual_weight)
    model = Verifier(model.mean, model.scale, model.weight, model.bias, op["threshold"])
    receipt = dict(
        method="regularized_geometry_openclip_grouped_train_oof",
        seed=seed,
        folds=fold_records,
        geometry_dim=GEOMETRY_DIM,
        visual_dim=VISUAL_DIM,
        visual_weight=float(visual_weight),
        train_images=len(set(keys)),
        positives=int(y.sum()),
        negatives=int((y == 0).sum()),
        ignored=int((~chosen).sum()),
        hard_negatives=int(hard.sum()),
        l2=L2,
        hard_negative_weight=HARD_NEGATIVE_WEIGHT,
        min_precision=min_precision,
        min_accepts=min_accepts,
        operating_point=op,
    )
    return model, receipt
