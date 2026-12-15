"""Deterministic HQ-only prompt refinement and portable decoder LoRA training.

The prompt recipe is inspired by SAMRefiner; it is not a reproduction of its
modified SAM implementation. Original detector boxes are never expanded. Native
SAM's quality prediction is retained as evidence, not called an HQ mask IoU.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
from torch import nn
from torch.nn import functional as F


def _image(image):
    image = np.asarray(image)
    if (
        image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or min(image.shape[:2]) < 1
    ):
        raise ValueError("Expected a nonempty original-resolution uint8 RGB image")
    return image


def _mask_box(mask, box):
    mask, box = np.asarray(mask), np.asarray(box, dtype=np.float32)
    if mask.ndim != 2 or min(mask.shape) < 1 or not np.isin(mask, (0, 1)).all():
        raise ValueError("Expected a nonempty binary HxW mask array")
    h, w = mask.shape
    if (
        box.shape != (4,)
        or not np.isfinite(box).all()
        or box[2] <= box[0]
        or box[3] <= box[1]
        or np.any(box[:2] < 0)
        or box[2] > w
        or box[3] > h
    ):
        raise ValueError("Expected an unexpanded in-image XYXY detector box")
    return mask.astype(bool, copy=False), box


def construct_prompts(mask, box, predictor, *, gamma=4.0, strength=30.0):
    """Construct original-coordinate points and correctly resized padded logits.

    ``mask_input`` is 1x256x256 in SAM's padded image frame, whereas the points
    and ``originalbox`` stay in original pixels for ``predictor.predict``. Empty
    masks return no point prompts and are explicitly marked for abstention.
    """
    mask, box = _mask_box(mask, box)
    if not np.isfinite([gamma, strength]).all() or gamma <= 0 or strength <= 0:
        raise ValueError("Gaussian prompt parameters must be finite and positive")
    h, w = mask.shape
    side = int(predictor.model.image_encoder.img_size)
    size = tuple(predictor.transform.get_preprocess_shape(h, w, side))
    if min(size) < 1 or max(size) != side:
        raise ValueError("Unexpected native SAM resize geometry")
    coords, labels = [], []
    # Padding treats the image perimeter as background even for a full-image mask.
    inside = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    outside = distance_transform_edt(~mask)
    if mask.any():
        y, x = np.unravel_index(int(np.argmax(inside)), mask.shape)
        coords.append([float(x), float(y)])
        labels.append(1)
        ring = np.zeros_like(mask)
        x0, y0 = np.floor(box[:2]).astype(int)
        x1, y1 = np.ceil(box[2:]).astype(int)
        ring[y0:y1, x0:x1] = True
        ring &= ~mask
        if ring.any():
            distances = np.where(ring, outside, -1)
            y, x = np.unravel_index(int(np.argmax(distances)), mask.shape)
            coords.append([float(x), float(y)])
            labels.append(0)
        sigma = max(1.0, float(inside.max()) / float(gamma))
        distance = np.where(mask, inside, outside)
        magnitude = strength * (1 - np.exp(-0.5 * (distance / sigma) ** 2))
        logits = np.where(mask, magnitude, -magnitude).astype(np.float32)
    else:
        sigma = 1.0
        logits = np.full((h, w), -strength, dtype=np.float32)
    resized = F.interpolate(
        torch.from_numpy(logits)[None, None],
        size=size,
        mode="bilinear",
        align_corners=False,
    )
    # SAM pads bottom/right to a square before its 4x prompt downsampling.
    padded = F.pad(
        resized, (0, side - size[1], 0, side - size[0]), value=-float(strength)
    )
    low = F.interpolate(padded, size=(256, 256), mode="bilinear", align_corners=False)[
        0
    ].numpy()
    return dict(
        point_coords=np.asarray(coords, dtype=np.float32).reshape(-1, 2),
        point_labels=np.asarray(labels, dtype=np.int64),
        originalbox=box.copy(),
        mask_input=low,
        provenance=dict(
            recipe="distance_gaussian_hq_only_v1",
            gamma=float(gamma),
            strength=float(strength),
            sigma=sigma,
            original_size=[h, w],
            resized_size=list(size),
            padded_size=[side, side],
            empty=not bool(mask.any()),
            box_expanded=False,
            gt_used=False,
        ),
    )


def refine(predictor, image_rgb, masks, boxes, iterations=(1, 2), set_image=True):
    """Encode at most once, then truly decode each nonempty requested branch.

    Returns G0/R1/R2 branch dictionaries and a call-count receipt. G0 logits are
    synthetic *prompt* logits and quality is explicitly unavailable (stored 0);
    R1/R2 logits and native quality are genuine predictor outputs. No model is
    loaded or downloaded by this function.
    """
    image = _image(image_rgb)
    masks, boxes = np.asarray(masks), np.asarray(boxes, dtype=np.float32)
    requested = tuple(iterations)
    if (
        not requested
        or any(type(i) is not int or i not in (1, 2) for i in requested)
        or len(set(requested)) != len(requested)
    ):
        raise ValueError("Refinement supports unique fixed iterations 1 and/or 2")
    if (
        masks.ndim != 3
        or masks.shape[1:] != image.shape[:2]
        or boxes.shape != (len(masks), 4)
    ):
        raise ValueError(
            "Original-resolution masks and boxes must align with the RGB image"
        )
    for mask, box in zip(masks, boxes, strict=True):
        _mask_box(mask, box)
    masks = masks.astype(bool, copy=True)
    count, h, w = masks.shape
    receipt = dict(
        image_encoder_calls=0,
        mask_decoder_calls=0,
        requested_iterations=list(requested),
        nonempty_initial_masks=int(masks.reshape(count, h * w).any(axis=1).sum()),
        image_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
        hq_token_only=True,
        multimask_output=False,
        gt_used=False,
        prompts=[],
    )
    outputs = dict(
        G0=dict(
            masks=masks.copy(),
            quality=np.zeros(count, np.float32),
            logits=np.empty((count, 256, 256), np.float32),
            quality_kind="unavailable_use_original_capture",
            logits_kind="gaussian_prompt",
        )
    )
    for i in requested:
        outputs[f"R{i}"] = dict(
            masks=masks.copy(),
            quality=np.zeros(count, np.float32),
            logits=np.full((count, 256, 256), -30, np.float32),
            quality_kind="native_sam_quality_not_hq_iou",
            logits_kind="hq_decoder",
        )
    if not count:
        outputs["receipt"] = receipt
        return outputs
    if masks.any() and set_image:
        predictor.set_image(image)
        receipt["image_encoder_calls"] = 1
    if masks.any() and (
        not getattr(predictor, "is_image_set", False)
        or tuple(predictor.original_size) != (h, w)
    ):
        raise ValueError("An encoded image of matching dimensions is required")
    for index, (initial, box) in enumerate(zip(masks, boxes, strict=True)):
        current = initial
        for step in range(1, max(requested) + 1):
            prompts = construct_prompts(current, box, predictor)
            if step == 1:
                outputs["G0"]["logits"][index] = prompts["mask_input"][0]
            if not current.any():
                for branch in requested:
                    if branch >= step:
                        outputs[f"R{branch}"]["masks"][index] = False
                break
            prediction, quality, low = predictor.predict(
                point_coords=prompts["point_coords"],
                point_labels=prompts["point_labels"],
                box=prompts["originalbox"],
                mask_input=prompts["mask_input"],
                multimask_output=False,
                hq_token_only=True,
                return_logits=False,
            )
            prediction = np.asarray(prediction)
            quality, low = np.asarray(quality), np.asarray(low)
            if (
                prediction.shape != (1, h, w)
                or quality.size != 1
                or low.shape != (1, 256, 256)
                or not np.isfinite(quality).all()
                or not np.isfinite(low).all()
            ):
                raise ValueError(
                    "Native HQ-only decoder returned invalid aligned outputs"
                )
            receipt["mask_decoder_calls"] += 1
            receipt["prompts"].append(
                dict(
                    index=index,
                    iteration=step,
                    point_coords=prompts["point_coords"].tolist(),
                    point_labels=prompts["point_labels"].tolist(),
                    originalbox=box.tolist(),
                    provenance=prompts["provenance"],
                )
            )
            current = prediction[0].astype(bool)
            if step in requested:
                outputs[f"R{step}"]["masks"][index] = current
                outputs[f"R{step}"]["quality"][index] = float(quality.reshape(-1)[0])
                outputs[f"R{step}"]["logits"][index] = low[0]
    outputs["receipt"] = receipt
    return outputs


class LowRankLinear(nn.Module):
    """Zero-initialized residual; original projection is a frozen submodule."""

    def __init__(self, base, rank=8):
        super().__init__()
        if not isinstance(base, nn.Linear) or type(rank) is not int or rank < 1:
            raise ValueError("LoRA needs a linear projection and positive integer rank")
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(
            base.in_features,
            rank,
            bias=False,
            device=base.weight.device,
            dtype=base.weight.dtype,
        )
        self.up = nn.Linear(
            rank,
            base.out_features,
            bias=False,
            device=base.weight.device,
            dtype=base.weight.dtype,
        )
        nn.init.zeros_(self.up.weight)

    def forward(self, value):
        return self.base(value) + self.up(self.down(value))


def attach_lora(sam, rank=8):
    """Freeze the complete HQ model and inject only decoder-attention Q/V."""
    if any(isinstance(m, LowRankLinear) for m in sam.modules()):
        raise ValueError("LoRA is already attached; do not inject twice")
    sam.requires_grad_(False)
    transformer = sam.mask_decoder.transformer
    injected = []
    for name, module in list(transformer.named_modules()):
        if all(
            isinstance(getattr(module, attr, None), nn.Linear)
            for attr in ("q_proj", "v_proj")
        ):
            for attr in ("q_proj", "v_proj"):
                setattr(module, attr, LowRankLinear(getattr(module, attr), rank))
                injected.append(f"mask_decoder.transformer.{name}.{attr}")
    if not injected:
        raise ValueError("Native decoder Q/V projections were not found")
    return injected


def cache_image(predictor, image_rgb, *, store_device="cpu"):
    """Actually encode an RGB image and retain detached immutable embeddings."""
    image = _image(image_rgb)
    predictor.set_image(image)
    with torch.no_grad():
        result = dict(
            features=predictor.features.detach().to(store_device).clone(),
            intermediate=tuple(
                v.detach().to(store_device).clone() for v in predictor.interm_features
            ),
            input_size=tuple(predictor.input_size),
            original_size=tuple(predictor.original_size),
            image_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
            encoder_calls=1,
        )
    predictor.reset_image()
    return result


def decode_train(
    predictor,
    encoder_cache,
    boxes,
    mask_inputs=None,
    point_coords=None,
    point_labels=None,
):
    """Decode with gradients; never call native no-grad ``predict_torch`` here."""
    sam = predictor.model
    device = next(sam.parameters()).device
    original_size = tuple(encoder_cache["original_size"])
    boxes = torch.as_tensor(boxes, dtype=torch.float32, device=device).reshape(-1, 4)
    transformed = predictor.transform.apply_boxes_torch(boxes, original_size)
    points = None
    if point_coords is not None:
        if point_labels is None:
            raise ValueError("Point coordinates require matching point labels")
        coords = torch.as_tensor(point_coords, dtype=torch.float32, device=device)
        labels = torch.as_tensor(point_labels, dtype=torch.int64, device=device)
        if coords.ndim == 2:
            coords, labels = coords[None], labels[None]
        points = (predictor.transform.apply_coords_torch(coords, original_size), labels)
    elif point_labels is not None:
        raise ValueError("Point labels require point coordinates")
    dense_input = None
    if mask_inputs is not None:
        dense_input = torch.as_tensor(mask_inputs, dtype=torch.float32, device=device)
        if dense_input.ndim == 3:
            dense_input = dense_input[None]
        if (
            dense_input.shape != (len(boxes), 1, 256, 256)
            or not torch.isfinite(dense_input).all()
        ):
            raise ValueError("Mask prompts must be finite Bx1x256x256 logits")
    with torch.no_grad():
        sparse, dense = sam.prompt_encoder(
            points=points, boxes=transformed, masks=dense_input
        )
        pe = sam.prompt_encoder.get_dense_pe()
    logits, _ = sam.mask_decoder(
        image_embeddings=encoder_cache["features"].detach().to(device),
        image_pe=pe,
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        multimask_output=False,
        hq_token_only=True,
        interm_embeddings=tuple(
            v.detach().to(device) for v in encoder_cache["intermediate"]
        ),
    )
    return sam.postprocess_masks(
        logits, tuple(encoder_cache["input_size"]), original_size
    )[:, 0]


def segmentation_loss(logits, target):
    target = torch.as_tensor(target, dtype=logits.dtype, device=logits.device)
    if target.ndim == 2:
        target = target[None]
    if (
        target.shape != logits.shape
        or not torch.isfinite(target).all()
        or torch.any((target < 0) | (target > 1))
    ):
        raise ValueError("Original-resolution target must align with decoder logits")
    probability = logits.sigmoid()
    axes = tuple(range(1, logits.ndim))
    dice = 1 - (2 * (probability * target).sum(axes) + 1) / (
        probability.sum(axes) + target.sum(axes) + 1
    )
    return F.binary_cross_entropy_with_logits(logits, target) + dice.mean()


def _digest(value):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def _frozen_sha(sam):
    digest = hashlib.sha256()
    for name, value in sam.named_parameters():
        if not value.requires_grad:
            digest.update(name.encode())
            digest.update(str((tuple(value.shape), value.dtype)).encode())
            digest.update(
                value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            )
    return digest.hexdigest()


def _atomic_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def _budget_remaining(budget):
    if budget is None or isinstance(budget, (int, float)):
        return float("inf") if budget is None else float(budget)
    return float(budget.remaining_seconds())


def load_lora(sam, checkpoint):
    """Load a local adapter-only checkpoint onto its exact frozen HQ backbone."""
    path = Path(checkpoint)
    if path.is_dir():
        path = path / "last.pt"
    saved = torch.load(
        path, map_location=next(sam.parameters()).device, weights_only=False
    )
    signature = saved["signature"]
    rank = signature["config"]["rank"]
    if not any(isinstance(module, LowRankLinear) for module in sam.modules()):
        attach_lora(sam, rank)
    if any(
        module.down.out_features != rank
        for module in sam.modules()
        if isinstance(module, LowRankLinear)
    ):
        raise ValueError("Adapter checkpoint rank differs from attached projections")
    if _frozen_sha(sam) != signature["frozen_base_sha256"]:
        raise ValueError("Adapter checkpoint belongs to a different frozen HQ backbone")
    parameters = {
        name: value for name, value in sam.named_parameters() if value.requires_grad
    }
    if set(parameters) != set(saved["adapters"]):
        raise ValueError("Adapter checkpoint projection names differ")
    for name, value in parameters.items():
        stored = saved["adapters"][name]
        if (
            tuple(stored.shape) != tuple(value.shape)
            or not torch.isfinite(stored).all()
        ):
            raise ValueError("Adapter checkpoint contains invalid projection weights")
        value.data.copy_(stored)
    sam.eval()
    return dict(
        checkpoint=str(path),
        rank=rank,
        updates=saved["updates"],
        epochs_completed=saved["epoch"],
        status=saved["status"],
        signature_sha256=_digest(signature),
        frozen_backbone_verified=True,
    )


def train_lora(
    predictor, samples, output, config=None, identity=None, resume=False, budget=None
):
    """Train only decoder adapters with per-update resumable sampler and RNG.

    A sample contains ``split='train'``, ``encoder_cache``, original ``boxes``,
    ``target`` and optionally ``mask_input``/``point_coords``/``point_labels``.
    Caller binds verified cached-embedding hashes in ``identity``. No image or
    GT is ever read by the public inference functions above.

    ``budget`` may be seconds or an object implementing ``remaining_seconds``
    and ``consume(seconds, stage='lora_training')``. A budget stop is pending,
    never reported as a completed epoch or full experiment.
    """
    defaults = dict(
        rank=8,
        epochs=5,
        max_updates=1500,
        micro_batch=4,
        grad_accum=2,
        learning_rate=0.0001,
        weight_decay=0.0001,
        seed=42,
        max_seconds=None,
    )
    supplied = config or {}
    if set(supplied) - set(defaults):
        raise ValueError("Unknown decoder adaptation configuration")
    cfg = dict(defaults, **supplied)
    for key in ("rank", "epochs", "max_updates", "micro_batch", "grad_accum"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError("Positive integer LoRA configuration required")
    if not isinstance(identity, dict) or not identity:
        raise ValueError("A frozen data/model protocol identity is required")
    samples = list(samples)
    if not samples or any(s.get("split") != "train" for s in samples):
        raise ValueError("Only a nonempty official train sample list may fit LoRA")
    keys = []
    for index, sample in enumerate(samples):
        target = np.asarray(sample["target"], dtype=np.float32)
        boxes = np.asarray(sample["boxes"], dtype=np.float32)
        if (
            target.shape != tuple(sample["encoder_cache"]["original_size"])
            or not np.isfinite(target).all()
            or not np.isfinite(boxes).all()
        ):
            raise ValueError("Training target/box/cache geometry differs")
        keys.append(
            dict(
                sample_id=sample.get("sample_id", str(index)),
                target_sha256=hashlib.sha256(target.tobytes()).hexdigest(),
                boxes_sha256=hashlib.sha256(boxes.tobytes()).hexdigest(),
                cache_sha256=sample.get("cache_sha256"),
                image_sha256=sample["encoder_cache"].get("image_sha256"),
            )
        )
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    random.seed(cfg["seed"])
    sam = predictor.model
    if not any(isinstance(module, LowRankLinear) for module in sam.modules()):
        attach_lora(sam, cfg["rank"])
    adapters = {
        name: value for name, value in sam.named_parameters() if value.requires_grad
    }
    if not adapters or any(
        not name.endswith(("up.weight", "down.weight")) for name in adapters
    ):
        raise ValueError("Only decoder adapter weights may receive gradients")
    if any(
        module.down.out_features != cfg["rank"]
        for module in sam.modules()
        if isinstance(module, LowRankLinear)
    ):
        raise ValueError("Attached LoRA rank differs from frozen configuration")
    frozen_sha = _frozen_sha(sam)
    signature = dict(
        identity=identity,
        config=cfg,
        samples_sha256=_digest(keys),
        frozen_base_sha256=frozen_sha,
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    last = output / "last.pt"
    if last.exists() and not resume:
        raise ValueError(
            "Training output already exists; explicitly resume the frozen run"
        )
    optimizer = torch.optim.AdamW(
        adapters.values(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    generator = torch.Generator().manual_seed(cfg["seed"])
    epoch = position = updates = 0
    order, history = [], []
    prior_seconds = 0.0
    if resume:
        if not last.exists():
            raise ValueError("No complete optimizer checkpoint is available to resume")
        saved = torch.load(
            last, map_location=next(sam.parameters()).device, weights_only=False
        )
        if saved["signature"] != signature:
            raise ValueError("LoRA resume protocol/config/data/weights changed")
        for name, value in adapters.items():
            value.data.copy_(saved["adapters"][name])
        optimizer.load_state_dict(saved["optimizer"])
        epoch, position, updates = saved["epoch"], saved["position"], saved["updates"]
        order, history = saved["order"], saved["history"]
        generator.set_state(saved["generator_rng"].cpu())
        torch.set_rng_state(saved["torch_rng"].cpu())
        np.random.set_state(saved["numpy_rng"])
        random.setstate(saved["python_rng"])
        prior_seconds = saved["elapsed_seconds"]
        if epoch >= cfg["epochs"] or updates >= cfg["max_updates"]:
            # Feature caches bind last.pt by SHA. An already completed resume
            # must restore the model but never reserialize its optimizer/RNG
            # checkpoint or add a fictitious elapsed interval.
            receipt_path = output / "training.json"
            expected_status = (
                "complete" if epoch >= cfg["epochs"] else "update_limit_reached"
            )
            if not receipt_path.exists():
                raise ValueError("Completed LoRA checkpoint lacks its training receipt")
            result = json.loads(receipt_path.read_text(encoding="utf-8"))
            expected = dict(
                status=expected_status,
                epochs_completed=epoch,
                updates=updates,
                trainable_parameters=sum(v.numel() for v in adapters.values()),
                signature_sha256=_digest(signature),
                last_checkpoint=str(last),
                history=history,
                backbone_unchanged=True,
            )
            if any(result.get(key) != value for key, value in expected.items()):
                raise ValueError("Completed LoRA receipt differs from its checkpoint")
            sam.eval()
            return result
    started = time.perf_counter()
    limit = min(
        float(cfg["max_seconds"]) if cfg["max_seconds"] is not None else float("inf"),
        _budget_remaining(budget),
    )
    if limit < 0:
        raise ValueError("Training time budget cannot be negative")
    status = "complete"

    def checkpoint(state):
        _atomic_torch(
            last,
            dict(
                signature=signature,
                adapters={k: v.detach().cpu() for k, v in adapters.items()},
                optimizer=optimizer.state_dict(),
                epoch=epoch,
                position=position,
                updates=updates,
                order=order,
                history=history,
                generator_rng=generator.get_state(),
                torch_rng=torch.get_rng_state(),
                numpy_rng=np.random.get_state(),
                python_rng=random.getstate(),
                elapsed_seconds=prior_seconds + time.perf_counter() - started,
                status=state,
            ),
        )

    sam.eval()
    while epoch < cfg["epochs"] and updates < cfg["max_updates"]:
        if time.perf_counter() - started >= limit or (
            not isinstance(budget, (int, float, type(None)))
            and _budget_remaining(budget) <= 0
        ):
            status = "budget_exhausted"
            break
        if not order:
            order = torch.randperm(len(samples), generator=generator).tolist()
            position = 0
        selected = order[position : position + cfg["micro_batch"] * cfg["grad_accum"]]
        before = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for index in selected:
            sample = samples[index]
            logits = decode_train(
                predictor,
                sample["encoder_cache"],
                sample["boxes"],
                sample.get("mask_input"),
                sample.get("point_coords"),
                sample.get("point_labels"),
            )
            loss = segmentation_loss(logits, sample["target"])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite adapter loss")
            (loss / len(selected)).backward()
            losses.append(float(loss.detach().cpu()))
        if any(
            v.grad is None or not torch.isfinite(v.grad).all()
            for v in adapters.values()
        ):
            raise ValueError("Missing or nonfinite adapter gradients")
        if any(v.grad is not None for v in sam.parameters() if not v.requires_grad):
            raise ValueError("A frozen parameter received a gradient")
        optimizer.step()
        position += len(selected)
        updates += 1
        seconds = time.perf_counter() - before
        history.append(
            dict(
                update=updates,
                epoch=epoch + 1,
                samples=len(selected),
                loss=float(np.mean(losses)),
                seconds=seconds,
            )
        )
        if not isinstance(budget, (int, float, type(None))):
            budget.consume(seconds, stage="lora_training")
        if position == len(order):
            epoch += 1
            position, order = 0, []
        checkpoint("running")
    if updates >= cfg["max_updates"] and epoch < cfg["epochs"]:
        status = "update_limit_reached"
    if _frozen_sha(sam) != frozen_sha:
        raise ValueError("Frozen HQ backbone changed during adapter training")
    checkpoint(status)
    result = dict(
        status=status,
        epochs_completed=epoch,
        updates=updates,
        trainable_parameters=sum(v.numel() for v in adapters.values()),
        signature_sha256=_digest(signature),
        elapsed_this_resume_seconds=time.perf_counter() - started,
        last_checkpoint=str(last),
        history=history,
        backbone_unchanged=True,
    )
    temporary = output / "training.json.tmp"
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(output / "training.json")
    return result
