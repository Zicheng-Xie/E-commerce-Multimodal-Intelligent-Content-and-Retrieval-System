"""Class-specific quality fitting and score-only updates after the frozen C chain."""

from __future__ import annotations

from pathlib import Path
import hashlib

import numpy as np

from multimodal_ecommerce.dress_joint_quality import _network, _outputs
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.segmentation import sha256_file


def targets(mask_ious, gt_labels, category):
    if category not in (1, 2):
        raise ValueError("Only upper/lower categories may be fitted")
    values, labels = np.asarray(mask_ious, float), np.asarray(gt_labels, int)
    if (
        values.ndim != 2
        or values.shape[1] != len(labels)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Unaligned finite overlaps required")
    if np.any((values < 0) | (values > 1)) or not np.isin(labels, [1, 2, 3]).all():
        raise ValueError("Unknown category or overlap")
    own = values[:, labels == category].max(axis=1, initial=0.0)
    other = values[:, labels != category].max(axis=1, initial=0.0)
    y = np.column_stack((own, own >= 0.5, own >= 0.75)).astype(np.float32)
    hard = (own < 0.5) & ((own >= 0.1) | (other >= 0.5))
    return y, hard


def array_hash(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(str((a.shape, a.dtype.str)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def fit(
    x,
    y,
    hard,
    cx,
    cy,
    path,
    settings,
    seed,
    hard_weight,
    identity,
    guard,
    *,
    stop_after_updates=None,
):
    """Train with exact train-only weights, unweighted calibration and CPU resume."""
    import torch
    import torch.nn.functional as F

    x, y, cx, cy = [np.asarray(v, np.float32) for v in (x, y, cx, cy)]
    hard = np.asarray(hard, bool)
    if (
        x.ndim != 2
        or cx.ndim != 2
        or not len(x)
        or not len(cx)
        or x.shape[1] != cx.shape[1]
        or y.shape != (len(x), 3)
        or cy.shape != (len(cx), 3)
        or hard.shape != (len(x),)
        or any(not np.isfinite(v).all() for v in (x, y, cx, cy))
    ):
        raise ValueError("Invalid nonempty quality arrays")
    if any(np.any((v < 0) | (v > 1)) for v in (y, cy)):
        raise ValueError("Targets must be quality values")
    if hard_weight not in (1.0, 2.0):
        raise ValueError("Undeclared hard weighting")
    torch.set_num_threads(settings["threads"])
    torch.manual_seed(seed)
    path = Path(path)
    last, receipt = path.with_suffix(".last.pt"), path.with_suffix(".json")
    binding = dict(
        identity=identity,
        settings=settings,
        seed=seed,
        hard_weight=hard_weight,
        arrays={str(i): array_hash(a) for i, a in enumerate((x, y, hard, cx, cy))},
        source_sha256=sha256_file(Path(__file__)),
    )
    mean = x.mean(0, dtype=np.float64).astype(np.float32)
    scale = x.std(0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1
    model = _network(x.shape[1], settings["hidden_dim"])
    optim = torch.optim.AdamW(
        model.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
    )
    generator = torch.Generator().manual_seed(seed)
    epoch = updates = offset = 0
    permutation = None
    history = []
    best_loss, best_epoch = float("inf"), None
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=False)
        if saved["binding"] != binding:
            raise ValueError("Quality resume protocol/data/source changed")
        if saved["status"] == "complete":
            if receipt.exists():
                value = __import__("json").loads(receipt.read_text())
                if sha256_file(path) != value["checkpoint_sha256"]:
                    raise ValueError("Best checkpoint changed")
                return value
        model.load_state_dict(saved["model"])
        optim.load_state_dict(saved["optimizer"])
        generator.set_state(saved["generator_rng"])
        torch.set_rng_state(saved["torch_rng"])
        epoch, offset, updates = saved["epoch"], saved["offset"], saved["updates"]
        permutation, history = saved["permutation"], saved["history"]
        best_loss, best_epoch = saved["best_loss"], saved["best_epoch"]
    tx, tcx = torch.from_numpy((x - mean) / scale), torch.from_numpy(
        (cx - mean) / scale
    )
    ty, tcy = torch.from_numpy(y), torch.from_numpy(cy)
    weights = torch.from_numpy(np.where(hard, hard_weight, 1.0).astype(np.float32))

    def losses(pred, target):
        return (pred[:, 0] - target[:, 0]).square() + F.binary_cross_entropy(
            pred[:, 1:], target[:, 1:], reduction="none"
        ).sum(1)

    def checkpoint(status):
        guard.atomic_torch(
            last,
            dict(
                binding=binding,
                model=model.state_dict(),
                optimizer=optim.state_dict(),
                epoch=epoch,
                offset=offset,
                updates=updates,
                permutation=permutation,
                generator_rng=generator.get_state(),
                torch_rng=torch.get_rng_state(),
                history=history,
                best_loss=best_loss,
                best_epoch=best_epoch,
                status=status,
            ),
        )

    while epoch < settings["epochs"]:
        if permutation is None:
            permutation = torch.randperm(len(x), generator=generator)
        model.train()
        while offset < len(x):
            if stop_after_updates is not None and updates >= stop_after_updates:
                checkpoint("interrupted")
                return dict(status="interrupted", updates=updates)
            ids = permutation[offset : offset + settings["batch_size"]]
            optim.zero_grad(set_to_none=True)
            loss_rows = losses(_outputs(model(tx[ids])), ty[ids])
            loss = (loss_rows * weights[ids]).sum() / weights[ids].sum()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite quality loss")
            loss.backward()
            if any(
                p.grad is not None and not torch.isfinite(p.grad).all()
                for p in model.parameters()
            ):
                raise ValueError("Nonfinite quality gradient")
            optim.step()
            updates += 1
            offset += len(ids)
        model.eval()
        with torch.inference_mode():
            cal_loss = float(losses(_outputs(model(tcx)), tcy).mean())
        epoch += 1
        history.append(dict(epoch=epoch, calibration_loss=cal_loss))
        if cal_loss < best_loss:
            best_loss, best_epoch = cal_loss, epoch
            guard.atomic_torch(
                path,
                dict(
                    model=model.state_dict(),
                    mean=torch.from_numpy(mean),
                    scale=torch.from_numpy(scale),
                    input_dim=x.shape[1],
                    config=dict(settings),
                    binding=binding,
                    status="complete",
                    kind="upper_lower_quality",
                ),
            )
        permutation = None
        offset = 0
        checkpoint("complete" if epoch == settings["epochs"] else "running")
    result = dict(
        status="complete",
        seed=seed,
        updates=updates,
        epochs=epoch,
        best_epoch=best_epoch,
        best_calibration_loss=best_loss,
        train_examples=len(x),
        calibration_examples=len(cx),
        hard_examples=int(hard.sum()),
        hard_weight=hard_weight,
        normalization_fit="train_only",
        checkpoint=str(path),
        checkpoint_sha256=sha256_file(path),
        binding_sha256=digest(binding),
        history=history,
    )
    guard.atomic_json(receipt, result)
    return result


def predict(checkpoint, x):
    """Quality inference uses region features only, never labels or overlap targets."""
    import torch

    saved = (
        torch.load(checkpoint, map_location="cpu", weights_only=False)
        if isinstance(checkpoint, (str, Path))
        else checkpoint
    )
    if saved.get("kind") != "upper_lower_quality" or saved.get("status") != "complete":
        raise ValueError("A completed upper/lower quality model is required")
    x = np.asarray(x, np.float32)
    if x.ndim != 2 or x.shape[1] != saved["input_dim"] or not np.isfinite(x).all():
        raise ValueError("Invalid quality inference features")
    torch.set_num_threads(saved["config"]["threads"])
    model = _network(saved["input_dim"], saved["config"]["hidden_dim"])
    model.load_state_dict(saved["model"])
    model.eval()
    result = []
    with torch.inference_mode():
        for start in range(0, len(x), 1024):
            batch = (torch.from_numpy(x[start : start + 1024]) - saved["mean"]) / saved[
                "scale"
            ]
            result.append(_outputs(model(batch)).numpy())
    return np.concatenate(result) if result else np.empty((0, 3), np.float32)


def rescore(prediction, ids, iou, alphas):
    """Keep field identities, geometry, count, order and all dress bytes unchanged."""
    indices = np.asarray(ids)
    quality = np.asarray(iou)
    labels = np.asarray(prediction["labels"])
    if (
        indices.ndim != 1
        or quality.shape != indices.shape
        or not np.issubdtype(indices.dtype, np.integer)
        or len(set(indices.tolist())) != len(indices)
        or np.any(indices < 0)
        or np.any(indices >= len(labels))
        or not np.isin(labels[indices], [1, 2]).all()
        or not np.isfinite(quality).all()
        or np.any((quality < 0) | (quality > 1))
    ):
        raise ValueError("Rescoring accepts only unique upper/lower indices")
    score = np.asarray(prediction["scores"]).copy()
    for category in (1, 2):
        alpha = alphas[str(category)]
        if alpha not in (0.25, 0.5, 0.75):
            raise ValueError("Undeclared blend")
        chosen = labels[indices] == category
        selected = indices[chosen]
        score[selected] = (1 - alpha) * score[selected] + alpha * quality[chosen]
    result = dict(prediction, scores=score)
    if not np.array_equal(
        score[labels == 3], np.asarray(prediction["scores"])[labels == 3]
    ):
        raise AssertionError("Protected dress scores changed")
    return result


def metric_delta(result, baseline):
    return {
        c: {
            k: result["per_class"][c][k] - baseline["per_class"][c][k]
            for k in ("ap", "ap50", "ap75")
        }
        for c in ("1", "2")
    }


def protected_metrics(result, baseline):
    return result["per_class"]["3"] == baseline["per_class"]["3"]
