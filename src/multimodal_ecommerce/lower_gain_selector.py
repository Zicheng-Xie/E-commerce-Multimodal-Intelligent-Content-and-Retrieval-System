"""One train-standardized L2 logistic decision head; no segmentation labels at runtime."""

import numpy as np


def fit(x, y, harm, settings, seed, path, identity, guard):
    import torch
    from multimodal_ecommerce.grounded_segmentation import digest
    from multimodal_ecommerce.segmentation import sha256_file
    from multimodal_ecommerce.upper_lower_quality import array_hash

    x = np.asarray(x, np.float32)
    y = np.asarray(y, np.float32)
    harm = np.asarray(harm, bool)
    if (
        x.ndim != 2
        or len(x) == 0
        or y.shape != (len(x),)
        or harm.shape != y.shape
        or not np.isfinite(x).all()
        or not np.isin(y, [0, 1]).all()
        or len(np.unique(y)) < 2
    ):
        raise ValueError(
            "Nonempty finite train features and two decision classes are required"
        )
    binding = dict(
        identity=identity,
        settings=settings,
        seed=seed,
        arrays=[array_hash(v) for v in (x, y, harm)],
    )
    receipt = path.with_suffix(".json")
    if receipt.exists():
        from multimodal_ecommerce.dress_inference import read

        saved = read(receipt)
        if (
            saved["binding_sha256"] != digest(binding)
            or sha256_file(path) != saved["sha256"]
        ):
            raise ValueError("Gain selector identity changed")
        return saved
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    mean = x.mean(0, dtype=np.float64).astype(np.float32)
    scale = x.std(0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1
    tx = torch.from_numpy((x - mean) / scale)
    ty = torch.from_numpy(y)
    weights = torch.from_numpy(
        np.where(harm, settings["harm_weight"], 1).astype(np.float32)
    )
    model = torch.nn.Linear(x.shape[1], 1)
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=1,
        max_iter=settings["max_iterations"],
        tolerance_grad=1e-7,
        tolerance_change=1e-9,
        line_search_fn="strong_wolfe",
    )
    losses = []

    def closure():
        optimizer.zero_grad(set_to_none=True)
        logits = model(tx)[:, 0]
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(
                logits, ty, reduction="none"
            )
            * weights
        ).sum() / weights.sum()
        loss = loss + settings["l2"] * model.weight.square().sum() / 2
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite gain loss")
        loss.backward()
        losses.append(float(loss.detach()))
        return loss

    optimizer.step(closure)
    value = dict(
        kind="lower_gain_linear",
        model=model.state_dict(),
        input_dim=x.shape[1],
        mean=torch.from_numpy(mean),
        scale=torch.from_numpy(scale),
        binding=binding,
        normalization="train_only",
        status="complete",
    )
    guard.atomic_torch(path, value)
    result = dict(
        binding_sha256=digest(binding),
        sha256=sha256_file(path),
        seed=seed,
        rows=len(x),
        positives=int(y.sum()),
        harmful=int(harm.sum()),
        iterations=len(losses),
        loss=losses[-1],
        normalization="train_only",
        settings=settings,
    )
    guard.atomic_json(receipt, result)
    return result


def predict(checkpoint, x):
    import torch
    from pathlib import Path

    saved = (
        torch.load(checkpoint, map_location="cpu", weights_only=False)
        if isinstance(checkpoint, (str, Path))
        else checkpoint
    )
    x = np.asarray(x, np.float32)
    if saved.get("kind") != "lower_gain_linear" or saved.get("status") != "complete":
        raise ValueError("A fitted gain selector is required")
    if x.ndim != 2 or x.shape[1] != saved["input_dim"] or not np.isfinite(x).all():
        raise ValueError("Invalid image-only decision features")
    with torch.inference_mode():
        values = (torch.from_numpy(x) - saved["mean"]) / saved["scale"]
        return (
            torch.nn.functional.linear(
                values, saved["model"]["weight"], saved["model"]["bias"]
            )
            .sigmoid()
            .numpy()[:, 0]
        )
