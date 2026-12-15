"""One controlled addition to the U2 objective: rank separated training pairs."""

import numpy as np

from multimodal_ecommerce.dress_joint_quality import _network, _outputs
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.upper_lower_quality import array_hash


def train_rank(x, y, hard, cx, cy, settings, seed, protocol_id, path, guard):
    import torch
    from torch.nn import functional as F

    torch.set_num_threads(settings["threads"])
    torch.manual_seed(seed)
    identity = dict(
        protocol_id=protocol_id,
        settings=settings,
        seed=seed,
        arrays=[array_hash(a) for a in (x, y, hard, cx, cy)],
    )
    progress = path.with_suffix(".last.pt")
    receipt = path.with_suffix(".json")
    mean = x.mean(0, dtype=np.float64).astype(np.float32)
    scale = x.std(0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1
    tx, tcx = (torch.from_numpy((a - mean) / scale) for a in (x, cx))
    ty, tcy = (torch.from_numpy(a) for a in (y, cy))
    weights = torch.from_numpy(np.where(hard, 2.0, 1.0).astype(np.float32))
    net = _network(x.shape[1], settings["hidden_dim"])
    optim = torch.optim.AdamW(
        net.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
    )
    generator = torch.Generator().manual_seed(seed)
    history = []
    best = float("inf")
    if progress.exists():
        saved = torch.load(progress, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError("Rank training inputs changed")
        net.load_state_dict(saved["model"])
        optim.load_state_dict(saved["optim"])
        generator.set_state(saved["rng"])
        history, best = saved["history"], saved["best"]
    if receipt.exists():
        result = read(receipt)
        if len(history) != settings["epochs"] or result[
            "checkpoint_sha256"
        ] != sha256_file(path):
            raise ValueError("Rank checkpoint changed")
        return result

    def pointwise(pred, target):
        return (pred[:, 0] - target[:, 0]).square() + F.binary_cross_entropy(
            pred[:, 1:], target[:, 1:], reduction="none"
        ).sum(1)

    for epoch in range(len(history), settings["epochs"]):
        pairs = 0
        net.train()
        for batch in torch.randperm(len(x), generator=generator).split(
            settings["batch_size"]
        ):
            logits = net(tx[batch])
            target = ty[batch]
            w = weights[batch]
            loss = (pointwise(_outputs(logits), target) * w).sum() / w.sum()
            iou = target[:, 0]
            better, worse = torch.where(
                (iou[:, None] - iou[None, :] >= 0.2) & (iou[:, None] >= 0.5)
            )
            if len(better):
                loss = (
                    loss
                    + 0.25 * F.softplus(logits[worse, 0] - logits[better, 0]).mean()
                )
                pairs += len(better)
            if not torch.isfinite(loss):
                raise ValueError("Rank training produced a nonfinite loss")
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        net.eval()
        with torch.inference_mode():
            val = float(pointwise(_outputs(net(tcx)), tcy).mean())
        if not np.isfinite(val):
            raise ValueError("Rank calibration produced a nonfinite loss")
        if val < best:
            best = val
            guard.atomic_torch(
                path,
                dict(
                    model=net.state_dict(),
                    mean=torch.from_numpy(mean),
                    scale=torch.from_numpy(scale),
                    input_dim=x.shape[1],
                    config=settings,
                    binding=identity,
                    status="complete",
                    kind="upper_lower_quality",
                ),
            )
        history.append(dict(epoch=epoch + 1, calibration_loss=val, pairs=pairs))
        guard.atomic_torch(
            progress,
            dict(
                identity=identity,
                model=net.state_dict(),
                optim=optim.state_dict(),
                rng=generator.get_state(),
                history=history,
                best=best,
            ),
        )
    result = dict(
        history=history,
        best_calibration_loss=best,
        epochs=len(history),
        checkpoint_sha256=sha256_file(path),
        seed=seed,
        train_examples=len(x),
    )
    guard.atomic_json(receipt, result)
    return result
