"""Small supervised mask-quality model, separate from dress type verification.

No image or language backbone is imported here. Targets and mask thumbnails can
be prepared without importing torch. Features are standardized on train only;
the calibration set selects an epoch and never contributes optimizer gradients.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np

DEFAULTS = dict(
    epochs=60,
    batch_size=128,
    learning_rate=0.001,
    weight_decay=0.0001,
    hidden_dim=32,
    hard_negative_weight=2.0,
    threads=2,
    device="cpu",
)
COLUMNS = ("mask_iou", "p50", "p75")


def make_targets(mask_ious, gt_labels):
    """Return [best dress IoU, IoU>=.50, IoU>=.75] for every proposal.

    Partly overlapping dress masks remain supervised low-quality examples, not
    ignored classification rows. All targets are zero when no dress GT exists.
    Ground truth belongs on this training/evaluation boundary, never prediction.
    """
    values = np.asarray(mask_ious, dtype=np.float64)
    labels = np.asarray(gt_labels)
    if labels.ndim != 1 or values.ndim != 2 or values.shape[1] != len(labels):
        raise ValueError("Mask IoU and ground-truth labels must align")
    if not np.isin(labels, (1, 2, 3)).all():
        raise ValueError("Unknown top-level ground-truth category")
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("Mask IoUs must be finite and within [0, 1]")
    best = values[:, labels == 3].max(axis=1, initial=0.0)
    return np.column_stack((best, best >= 0.5, best >= 0.75)).astype(np.float32)


def mask_thumbnail(masks):
    """Return deterministic 16x16 soft occupancy maps flattened in row order."""
    from PIL import Image

    values = np.asarray(masks)
    if values.ndim != 3 or min(values.shape[1:]) <= 0:
        raise ValueError("Masks must have shape N,H,W with positive image size")
    if not np.isfinite(values).all() or np.any((values != 0) & (values != 1)):
        raise ValueError("Mask thumbnails require binary masks")
    result = np.empty((len(values), 256), dtype=np.float32)
    for index, mask in enumerate(values):
        resized = Image.fromarray(mask.astype(np.float32)).resize(
            (16, 16), resample=Image.Resampling.BOX
        )
        result[index] = np.asarray(resized, dtype=np.float32).reshape(-1)
    return result


def build_inputs(semantic, geometry, masks):
    """Join FG-CLIP2 N,2304, geometry N,36, and 16x16 mask occupancy."""
    semantic = np.asarray(semantic, dtype=np.float32)
    geometry = np.asarray(geometry, dtype=np.float32)
    thumbnails = mask_thumbnail(masks)
    count = len(thumbnails)
    if semantic.shape != (count, 2304) or geometry.shape != (count, 36):
        raise ValueError("Expected aligned semantic N,2304 and geometry N,36")
    if not np.isfinite(semantic).all() or not np.isfinite(geometry).all():
        raise ValueError("Quality feature inputs must be finite")
    return np.concatenate((semantic, geometry, thumbnails), axis=1)


def _network(input_dim, hidden_dim=32):
    import torch

    return torch.nn.Sequential(
        torch.nn.Linear(input_dim, hidden_dim),
        torch.nn.GELU(),
        torch.nn.Linear(hidden_dim, 3),
    )


def _outputs(logits):
    import torch

    probability = logits.sigmoid()
    return torch.stack(
        (probability[:, 0], probability[:, 1], probability[:, 1] * probability[:, 2]),
        dim=1,
    )


def _loss(predicted, targets, hard_negative_weight):
    import torch

    weight = torch.where(
        (targets[:, 0] >= 0.1) & (targets[:, 0] < 0.5),
        hard_negative_weight,
        1.0,
    )
    iou = (predicted[:, 0] - targets[:, 0]).square()
    classification = torch.nn.functional.binary_cross_entropy(
        predicted[:, 1:], targets[:, 1:], reduction="none"
    ).sum(dim=1)
    return ((iou + classification) * weight).sum() / weight.sum()


def _arrays(features, targets, name):
    features = np.asarray(features, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.float32)
    if features.ndim != 2 or min(features.shape) < 1:
        raise ValueError(name + " requires nonempty N,D features")
    if targets.shape != (len(features), 3):
        raise ValueError(name + " quality targets must have shape N,3")
    if not np.isfinite(features).all() or not np.isfinite(targets).all():
        raise ValueError(name + " quality arrays must be finite")
    if np.any((targets < 0) | (targets > 1)):
        raise ValueError("Quality targets must lie within [0,1]")
    if np.any(~np.isin(targets[:, 1:], (0.0, 1.0))) or np.any(
        targets[:, 2] > targets[:, 1]
    ):
        raise ValueError("Threshold targets must be binary and p75<=p50")
    for index, threshold in ((1, 0.5), (2, 0.75)):
        inconsistent = ((targets[:, 0] < threshold) & (targets[:, index] != 0)) | (
            (targets[:, 0] > threshold) & (targets[:, index] != 1)
        )
        # A float64 IoU just below a threshold may round to that threshold in
        # float32, so do not reinterpret its original binary supervision.
        if inconsistent.any():
            raise ValueError("Threshold targets disagree with mask quality")
    return features, targets


def _array_hash(array):
    array = np.ascontiguousarray(array)
    hasher = hashlib.sha256()
    hasher.update(json.dumps([array.shape, array.dtype.str]).encode())
    hasher.update(array.tobytes())
    return hasher.hexdigest()


def _identity(value):
    if not isinstance(value, (dict, str)) or not value:
        raise ValueError("A nonempty frozen dataset/protocol identity is required")
    return json.loads(json.dumps(value, ensure_ascii=False, sort_keys=True))


def _configuration(config):
    config = dict(config)
    unknown = set(config) - DEFAULTS.keys()
    if unknown:
        raise ValueError(
            "Unknown quality training configuration: " + str(sorted(unknown))
        )
    settings = {**DEFAULTS, **config}
    for field in ("epochs", "batch_size", "hidden_dim", "threads"):
        if type(settings[field]) is not int or settings[field] <= 0:
            raise ValueError(field + " must be a positive integer")
    for field in ("learning_rate", "weight_decay", "hard_negative_weight"):
        number = settings[field]
        if isinstance(number, bool) or not np.isfinite(number) or number < 0:
            raise ValueError(field + " must be finite and nonnegative")
    if settings["learning_rate"] == 0 or settings["hard_negative_weight"] < 1:
        raise ValueError("Learning rate must be positive and hard weight at least one")
    if settings["device"] not in ("cpu", "cuda", "mps"):
        raise ValueError("Quality device must be explicitly cpu, cuda or mps")
    return settings


def _atomic_torch(path, value):
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".tmp", delete=False
    ) as tmp:
        temporary = Path(tmp.name)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path, value):
    from multimodal_ecommerce.dress_inference import atomic_json

    atomic_json(path, value)


def _state(model):
    return {
        name: value.detach().cpu().clone() for name, value in model.state_dict().items()
    }


def _paths(outpath):
    best = Path(outpath)
    if best.suffix != ".pt":
        raise ValueError("Quality checkpoint output must have a .pt suffix")
    return best, best.with_name(best.stem + ".last.pt"), best.with_suffix(".json")


def load_quality(checkpoint):
    """Load a local quality checkpoint; caller owns its external hash validation."""
    import torch

    if isinstance(checkpoint, dict):
        value = checkpoint
    else:
        value = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    if value.get("kind") != "dress_joint_quality" or value.get("schema_version") != 1:
        raise ValueError("Not a joint dress-quality checkpoint")
    if value.get("output_columns") != list(COLUMNS):
        raise ValueError("Quality checkpoint output columns changed")
    if value.get("normalization_fit") != "train_only":
        raise ValueError("Quality normalization must be fitted on train only")
    dimension = value.get("input_dim")
    mean, scale = value.get("mean"), value.get("scale")
    if (
        not isinstance(dimension, int)
        or dimension < 1
        or not isinstance(mean, torch.Tensor)
        or not isinstance(scale, torch.Tensor)
        or tuple(mean.shape) != (dimension,)
        or tuple(scale.shape) != (dimension,)
        or not torch.isfinite(mean).all()
        or not torch.isfinite(scale).all()
        or (scale <= 0).any()
    ):
        raise ValueError("Invalid train-only feature normalization")
    return value


def predict_quality(checkpoint, x):
    """Predict float32 N,3 [IoU,p50,p75] using only candidate features."""
    import torch

    value = load_quality(checkpoint)
    features = np.asarray(x, dtype=np.float32)
    if features.ndim != 2 or features.shape[1] != value["input_dim"]:
        raise ValueError("Quality inference feature dimension differs from training")
    if not np.isfinite(features).all():
        raise ValueError("Quality inference features must be finite")
    if not len(features):
        return np.empty((0, 3), dtype=np.float32)
    model = _network(value["input_dim"], value["config"]["hidden_dim"])
    model.load_state_dict(value["model"], strict=True)
    model.eval()
    tensor = (torch.from_numpy(features) - value["mean"]) / value["scale"]
    with torch.inference_mode():
        rows = [_outputs(model(batch)).numpy() for batch in tensor.split(1024)]
    return np.concatenate(rows, axis=0)


def fit_quality(
    train_x,
    train_y,
    cal_x,
    cal_y,
    config,
    outpath,
    seed,
    identity,
    resume=False,
    *,
    stop_after_updates=None,
):
    """Train quality MLP and save best/last checkpoints with exact CPU resume.

    ``outpath`` is the best .pt checkpoint; sibling .last.pt holds optimizer,
    RNG, epoch permutation and position. ``stop_after_updates`` is an absolute
    update count for an interrupted run, not a change to the frozen protocol.
    An unexpected interruption resumes the last saved epoch. Best checkpoint
    selection minimizes the same weighted loss on calibration; ties keep the
    earlier epoch. Completed matching runs are reused only with ``resume=True``.
    """
    import torch

    from multimodal_ecommerce.segmentation import sha256_file

    settings = _configuration(config)
    frozen = _identity(identity)
    if type(seed) is not int:
        raise ValueError("Quality seed must be an integer")
    if stop_after_updates is not None and (
        type(stop_after_updates) is not int or stop_after_updates < 1
    ):
        raise ValueError("stop_after_updates must be a positive absolute count")
    x, y = _arrays(train_x, train_y, "Train")
    cx, cy = _arrays(cal_x, cal_y, "Calibration")
    if x.shape[1] != cx.shape[1]:
        raise ValueError("Train and calibration feature dimensions differ")
    if settings["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA quality training but no CUDA device exists")
    if settings["device"] == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Requested MPS quality training but MPS is unavailable")
    device = torch.device(settings["device"])
    best_path, last_path, receipt_path = _paths(outpath)
    binding = dict(
        config=settings,
        seed=seed,
        identity=frozen,
        source_sha256=sha256_file(Path(__file__)),
        arrays_sha256={
            "train_x": _array_hash(x),
            "train_y": _array_hash(y),
            "cal_x": _array_hash(cx),
            "cal_y": _array_hash(cy),
        },
    )
    saved = None
    if last_path.exists():
        if not resume:
            raise FileExistsError(
                "Quality run exists; explicitly resume the matching protocol"
            )
        saved = load_quality(last_path)
        if saved["binding"] != binding:
            raise ValueError("Quality resume configuration, subset or protocol changed")
        if saved["status"] == "complete":
            if not best_path.exists() or not receipt_path.exists():
                raise ValueError(
                    "Completed run is missing its best checkpoint or receipt"
                )
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            if receipt["best_checkpoint_sha256"] != sha256_file(best_path):
                raise ValueError("Completed best checkpoint changed")
            return receipt
    elif best_path.exists() or receipt_path.exists():
        raise ValueError(
            "Quality run has outputs but lacks a resumable last checkpoint"
        )

    torch.set_num_threads(settings["threads"])
    torch.manual_seed(seed)
    random.seed(seed)
    numpy_rng = np.random.default_rng(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = x.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    model = _network(x.shape[1], settings["hidden_dim"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
    )
    history, updates, epoch, offset = [], 0, 0, 0
    permutation = None
    epoch_loss_sum, epoch_rows = 0.0, 0
    best_loss, best_epoch, best_model = float("inf"), None, None
    accumulated_seconds = 0.0
    if saved is not None:
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        mean, scale = saved["mean"].numpy(), saved["scale"].numpy()
        torch.set_rng_state(saved["torch_rng_state"])
        generator.set_state(saved["generator_state"])
        random.setstate(saved["python_rng_state"])
        numpy_rng.bit_generator.state = saved["numpy_rng_state"]
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(saved["cuda_rng_states"])
        history, updates, epoch, offset = (
            copy.deepcopy(saved["history"]),
            saved["updates"],
            saved["epoch"],
            saved["offset"],
        )
        permutation = saved["permutation"]
        epoch_loss_sum, epoch_rows = saved["epoch_loss_sum"], saved["epoch_rows"]
        best_loss, best_epoch = saved["best_loss"], saved["best_epoch"]
        best_model = saved["best_model"]
        accumulated_seconds = saved["seconds"]
    tx = torch.from_numpy((x - mean) / scale).to(device)
    ty = torch.from_numpy(y).to(device)
    tcx = torch.from_numpy((cx - mean) / scale).to(device)
    tcy = torch.from_numpy(cy).to(device)
    started = time.perf_counter()

    def checkpoint(status):
        return dict(
            schema_version=1,
            kind="dress_joint_quality",
            output_columns=list(COLUMNS),
            input_dim=x.shape[1],
            config=settings,
            binding=binding,
            normalization_fit="train_only",
            mean=torch.from_numpy(mean.copy()),
            scale=torch.from_numpy(scale.copy()),
            model=_state(model),
            optimizer=optimizer.state_dict(),
            torch_rng_state=torch.get_rng_state(),
            cuda_rng_states=(
                torch.cuda.get_rng_state_all() if device.type == "cuda" else []
            ),
            generator_state=generator.get_state(),
            numpy_rng_state=copy.deepcopy(numpy_rng.bit_generator.state),
            python_rng_state=random.getstate(),
            history=copy.deepcopy(history),
            updates=updates,
            epoch=epoch,
            offset=offset,
            permutation=permutation,
            epoch_loss_sum=epoch_loss_sum,
            epoch_rows=epoch_rows,
            best_loss=best_loss,
            best_epoch=best_epoch,
            best_model=best_model,
            seconds=accumulated_seconds + time.perf_counter() - started,
            status=status,
        )

    def write_receipt(status):
        result = dict(
            kind="dress_joint_quality_training",
            status=status,
            config=settings,
            seed=seed,
            identity=frozen,
            train_examples=len(x),
            calibration_examples=len(cx),
            partial_dress_train_examples=int(
                ((y[:, 0] >= 0.1) & (y[:, 0] < 0.5)).sum()
            ),
            updates=updates,
            completed_epochs=epoch,
            best_epoch=best_epoch,
            best_calibration_loss=None if best_epoch is None else best_loss,
            history=copy.deepcopy(history),
            best_checkpoint=str(best_path) if best_path.exists() else None,
            best_checkpoint_sha256=(
                sha256_file(best_path) if best_path.exists() else None
            ),
            last_checkpoint=str(last_path),
            last_checkpoint_sha256=sha256_file(last_path),
            normalization_fit="train_only",
            seconds=accumulated_seconds + time.perf_counter() - started,
            inference_gt_used=False,
        )
        _atomic_json(receipt_path, result)
        return result

    while epoch < settings["epochs"]:
        if stop_after_updates is not None and updates >= stop_after_updates:
            _atomic_torch(last_path, checkpoint("interrupted"))
            return write_receipt("interrupted")
        if permutation is None:
            permutation = torch.randperm(len(tx), generator=generator)
        model.train()
        while offset < len(tx):
            ids = permutation[offset : offset + settings["batch_size"]].to(device)
            optimizer.zero_grad(set_to_none=True)
            predicted = _outputs(model(tx[ids]))
            loss = _loss(predicted, ty[ids], settings["hard_negative_weight"])
            if not torch.isfinite(loss):
                raise RuntimeError("Quality training loss became nonfinite")
            loss.backward()
            if any(
                p.grad is None or not torch.isfinite(p.grad).all()
                for p in model.parameters()
            ):
                raise RuntimeError(
                    "Quality training gradients are missing or nonfinite"
                )
            optimizer.step()
            size = len(ids)
            epoch_loss_sum += float(loss.detach()) * size
            epoch_rows += size
            updates += 1
            offset += size
            if (
                stop_after_updates is not None
                and updates >= stop_after_updates
                and offset < len(tx)
            ):
                _atomic_torch(last_path, checkpoint("interrupted"))
                return write_receipt("interrupted")
        model.eval()
        with torch.inference_mode():
            calibration_loss = float(
                _loss(_outputs(model(tcx)), tcy, settings["hard_negative_weight"])
            )
        if not np.isfinite(calibration_loss):
            raise RuntimeError("Quality calibration loss became nonfinite")
        epoch += 1
        history.append(
            dict(
                epoch=epoch,
                train_loss=epoch_loss_sum / epoch_rows,
                calibration_loss=calibration_loss,
                updates=updates,
            )
        )
        if calibration_loss < best_loss:
            best_loss, best_epoch, best_model = calibration_loss, epoch, _state(model)
            best = checkpoint("best")
            best["model"] = best_model
            _atomic_torch(best_path, best)
        offset, permutation, epoch_loss_sum, epoch_rows = 0, None, 0.0, 0
        status = "complete" if epoch == settings["epochs"] else "running"
        _atomic_torch(last_path, checkpoint(status))
    return write_receipt("complete")
