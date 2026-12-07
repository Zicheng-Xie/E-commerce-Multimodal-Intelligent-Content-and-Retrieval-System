"""Frozen visual features and train-only rejection for dress supplements."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math
import os
import tempfile

import numpy as np
from PIL import Image, ImageOps


LAION_REPOSITORY = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
LAION_REVISION = "1a25a446712ba5ee05982a381eed697ef9b435cf"
LAION_WEIGHTS_SHA256 = "74813fbcdc750f235c9784c367ca1394d2a5c25eb0aac92761752ac239db7cff"
LAION_CONFIG_BLOBS = {
    "config.json": "d26170f0026871b515cf2bd1107a3143f0530a65",
    "preprocessor_config.json": "5a12a1eb250987a4eee0e3e7d7338c4b22724be1",
}
FGCLIP2_REPOSITORY = "qihoo360/fg-clip2-base"
FGCLIP2_REVISION = "430fbc8a912c86fd4de601381b6245a0edab22f0"
FGCLIP2_FILES = {
    "config.json": "030a2f607e2090c2bd580be40361f228e7849381f025e5e2dc8955c84d53fb8f",
    "preprocessor_config.json": "1125703e5446d5b6ff4d5893a33bac128cdd21dc12e3dad2469a648fb0ae3bf7",
    "model.safetensors": "5328bf1538afb4b7f4aa844f749655285d0d79490f31a25aeefc5603d9b173fe",
}
NEUTRAL_RGB = (123, 117, 104)


def _file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkpoint_identity(checkpoint_dir, backend="laion_openclip"):
    """Verify the exact public checkpoint files required by the selected encoder."""
    root = Path(checkpoint_dir)
    names = (*LAION_CONFIG_BLOBS, "model.safetensors")
    absent = [name for name in names if not (root / name).is_file()]
    if absent:
        raise FileNotFoundError(f"Visual verifier assets missing in {root}: {', '.join(absent)}")
    if backend == "fgclip2_native":
        files = {name: _file_sha256(root / name) for name in names}
        if files != FGCLIP2_FILES:
            raise ValueError("FG-CLIP2 files differ from the verified local checkpoint")
        return {"repository": FGCLIP2_REPOSITORY, "revision": FGCLIP2_REVISION, "files": files}
    if backend != "laion_openclip":
        raise ValueError("Unknown frozen visual encoder backend")
    for name, expected in LAION_CONFIG_BLOBS.items():
        raw = (root / name).read_bytes()
        if hashlib.sha1(f"blob {len(raw)}\x00".encode()+raw).hexdigest() != expected:
            raise ValueError(f"OpenCLIP {name} differs from the pinned repository revision")
    files = {name: _file_sha256(root / name) for name in names}
    if files["model.safetensors"] != LAION_WEIGHTS_SHA256:
        raise ValueError("OpenCLIP weight SHA-256 disagrees with the published LAION checkpoint")
    return {"repository": LAION_REPOSITORY, "revision": LAION_REVISION, "files": files}


def proposal_views(image, mask, box, *, size=224, padding=0.15):
    """Return a masked view and a context view without cropping away the hem."""
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))
    if image.mode != "RGB":
        image = image.convert("RGB")
    w, h = image.size
    mask, box = np.asarray(mask), np.asarray(box)
    if mask.shape != (h, w) or mask.dtype != np.bool_ or not mask.any():
        raise ValueError("Expected a nonempty original-resolution boolean mask")
    if (box.shape != (4,) or not np.isfinite(box).all() or size < 1
            or not math.isfinite(padding) or padding < 0):
        raise ValueError("Invalid crop geometry")
    x1, y1, x2, y2 = map(float, box)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Expected positive-area XYXY candidate box")
    if min(x2, w) <= max(x1, 0) or min(y2, h) <= max(y1, 0):
        raise ValueError("The detection box lies outside the image")
    # HQ-SAM can extend a correct dress below an originally tight upperwear
    # box. Use the full mask so this classification crop retains the hem.
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    fx1, fy1, fx2, fy2 = int(cols[0]), int(rows[0]), int(cols[-1]+1), int(rows[-1]+1)
    fg_box = (fx1, fy1, fx2, fy2)
    x1, y1, x2, y2 = min(x1, fx1), min(y1, fy1), max(x2, fx2), max(y2, fy2)
    sx, sy = (x2-x1)*padding, (y2-y1)*padding
    context_box = (max(0, math.floor(x1-sx)), max(0, math.floor(y1-sy)),
                   min(w, math.ceil(x2+sx)), min(h, math.ceil(y2+sy)))
    foreground = Image.new("RGB", (fx2-fx1, fy2-fy1), NEUTRAL_RGB)
    foreground.paste(image.crop(fg_box), mask=Image.fromarray(mask[fy1:fy2, fx1:fx2]))
    options = dict(size=(size, size), method=Image.Resampling.BICUBIC, color=NEUTRAL_RGB)
    return ImageOps.pad(foreground, **options), ImageOps.pad(image.crop(context_box), **options)


class FrozenCropEncoder:
    """Load a pinned vision tower with native Transformers code and local weights."""

    def __init__(self, checkpoint_dir, batch_size=16, threads=2, device="cpu",
                 backend="laion_openclip"):
        import torch

        if batch_size < 1 or threads < 1 or device not in ("cpu", "mps"):
            raise ValueError("Expected positive batch size and threads, and CPU or MPS device")
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable for the requested visual encoder")
        self.identity = checkpoint_identity(checkpoint_dir, backend)
        self.identity.update(backend=backend, views="mask_and_context_letterbox_v1",
                             device=device)
        torch.set_num_threads(threads)
        self.backend = backend
        if backend == "fgclip2_native":
            model = self._fgclip2(Path(checkpoint_dir))
            self.size = model.config.patch_size * math.isqrt(model.config.num_patches)
            self.projection_dim = model.config.hidden_size
        else:
            model = self._openclip(str(Path(checkpoint_dir)))
            self.size = model.config.image_size
            self.projection_dim = model.config.projection_dim
        self.model = model.requires_grad_(False).eval().to(device)
        self.batch_size, self.device = batch_size, device

    def _openclip(self, local):
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        self.processor = CLIPImageProcessor.from_pretrained(local, local_files_only=True)
        model, loading = CLIPVisionModelWithProjection.from_pretrained(
            local, local_files_only=True, use_safetensors=True, output_loading_info=True)
        if any(loading.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"OpenCLIP vision checkpoint could not be loaded completely: {loading}")
        return model

    def _fgclip2(self, local):
        from safetensors import safe_open
        from transformers import Siglip2ImageProcessorFast, Siglip2VisionConfig, Siglip2VisionModel

        vision = json.loads((local / "config.json").read_text(encoding="utf-8"))["vision_config"]
        model = Siglip2VisionModel(Siglip2VisionConfig(**vision))
        # The pinned checkpoint's vision module has the native SigLIP2 layout.
        # Do not import the checkpoint's custom auto_map or any text weights.
        with safe_open(local / "model.safetensors", framework="pt", device="cpu") as data:
            state = {key: data.get_tensor(key) for key in data.keys() if key.startswith("vision_model.")}
            model.load_state_dict(state, strict=True)
        self.processor = Siglip2ImageProcessorFast.from_pretrained(local, local_files_only=True)
        return model

    def encode(self, image, masks, boxes):
        """Return one [masked embedding, context embedding] vector per box."""
        import torch
        import torch.nn.functional as F

        masks, boxes = np.asarray(masks), np.asarray(boxes)
        if masks.ndim != 3 or boxes.shape != (len(masks), 4):
            raise ValueError("Expected N original-size masks and N XYXY boxes")
        if not len(boxes):
            return np.empty((0, 2*self.projection_dim), dtype=np.float32)
        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.asarray(image))
        if image.mode != "RGB":
            image = image.convert("RGB")
        views = [view for mask, box in zip(masks, boxes)
                 for view in proposal_views(image, mask, box, size=self.size)]
        encoded = []
        with torch.inference_mode():
            for offset in range(0, len(views), self.batch_size):
                batch = views[offset:offset+self.batch_size]
                if self.backend == "fgclip2_native":
                    inputs = self.processor(images=batch, do_resize=False, return_tensors="pt").to(self.device)
                    vectors = self.model(pixel_values=inputs.pixel_values,
                                         pixel_attention_mask=inputs.pixel_attention_mask,
                                         spatial_shapes=inputs.spatial_shapes).pooler_output
                else:
                    x = self.processor(images=batch, do_resize=False, do_center_crop=False,
                                       return_tensors="pt").pixel_values
                    vectors = self.model(pixel_values=x.to(self.device)).image_embeds
                encoded.append(F.normalize(vectors.float(), dim=-1).cpu().numpy())
        features = np.concatenate(encoded, axis=0).reshape(len(boxes), 2*self.projection_dim)
        norms = np.linalg.norm(features.reshape(-1, self.projection_dim), axis=1)
        if not np.isfinite(features).all() or not np.allclose(norms, 1.0, atol=1e-5, rtol=0):
            raise ValueError("Invalid OpenCLIP embedding")
        return features


@dataclass(frozen=True)
class Verifier:
    mean: np.ndarray
    scale: np.ndarray
    weight: np.ndarray
    bias: float
    threshold: float | None

    def predict_proba(self, features):
        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != len(self.mean) or not np.isfinite(x).all():
            raise ValueError("Features do not match the fitted visual verifier")
        values = ((x-self.mean)/self.scale) @ self.weight + self.bias
        return (1/(1+np.exp(-np.clip(values, -70, 70)))).astype(np.float64)

    def accept(self, features):
        scores = self.predict_proba(features)
        if self.threshold is None:
            return np.zeros(len(scores), dtype=bool)
        return scores >= self.threshold

    def save(self, path):
        """Atomically save the small linear head without a pickle checkpoint."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+".", delete=False) as out:
                tmp = Path(out.name)
                np.savez_compressed(out, mean=self.mean, scale=self.scale, weight=self.weight,
                                    bias=np.float64(self.bias),
                                    threshold=np.float64(np.nan if self.threshold is None else self.threshold))
            os.replace(tmp, path)
        finally:
            if tmp is not None and tmp.exists():
                tmp.unlink()

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            mean, scale, weight = (data[k] for k in ("mean", "scale", "weight"))
            bias, threshold = float(data["bias"]), float(data["threshold"])
        if (mean.ndim != 1 or mean.shape != scale.shape or mean.shape != weight.shape
                or not all(np.isfinite(x).all() for x in (mean, scale, weight)) or np.any(scale <= 0)
                or not math.isfinite(bias) or not (math.isnan(threshold) or 0 <= threshold <= 1)):
            raise ValueError("Invalid verifier checkpoint")
        return cls(mean, scale, weight, bias, None if math.isnan(threshold) else threshold)


def _group_folds(keys, labels, folds, seed):
    """Balance groups by positive support using deterministic image-level assignment."""
    grouped = {}
    for i, key in enumerate(keys):
        grouped.setdefault(key, []).append(i)
    if len(grouped) < folds:
        raise ValueError("Too few training images for grouped cross-validation")
    ids = sorted(grouped, key=lambda key: (
        -int(labels[grouped[key]].sum()), -len(grouped[key]),
        hashlib.sha256(f"{seed}:{key}".encode()).digest()))
    assignments = np.empty(len(keys), dtype=np.int64)
    load = np.zeros((folds, 3), dtype=np.int64)
    for key in ids:
        ix = grouped[key]
        positives = int(labels[ix].sum())
        priority = 0 if positives else 1
        fold = min(range(folds), key=lambda f: (load[f, priority], load[f, 2], f))
        load[fold] += (positives, len(ix)-positives, 1)
        assignments[ix] = fold
    return assignments


def _train_linear(x, y, hard, l2, hard_weight):
    import torch
    import torch.nn.functional as F

    if len(set(y.tolist())) != 2:
        raise ValueError("Every fit fold needs both dress and non-dress examples")
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale = np.where(scale < 1e-6, 1., scale).astype(np.float32)
    a = torch.from_numpy((x-mean)/scale)
    b = torch.from_numpy(y.astype(np.float32))
    sample_weights = torch.from_numpy(np.where(hard, hard_weight, 1.).astype(np.float32))
    weight = torch.zeros(x.shape[1], requires_grad=True)
    bias = torch.tensor(float(np.log(y.mean()/(1-y.mean()))), dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=70, line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(a @ weight + bias, b, weight=sample_weights,
                                                   reduction="sum") / sample_weights.sum()
        loss = loss + l2/2 * weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(objective)
    if not torch.isfinite(weight).all() or not torch.isfinite(bias):
        raise ValueError("Nonfinite weights in verifier fit")
    return Verifier(mean, scale, weight.detach().numpy(), float(bias.detach()), None)


def choose_threshold(probabilities, labels, *, min_precision, min_accepts,
                     hard_negative=None, max_hard_negative_fpr=None):
    """Select the most permissive qualifying train-OOF cutoff, including score ties."""
    scores, y = np.asarray(probabilities, dtype=np.float64), np.asarray(labels)
    hard = np.zeros(len(y), dtype=bool) if hard_negative is None else np.asarray(hard_negative, dtype=bool)
    if (y.ndim != 1 or scores.shape != y.shape or hard.shape != y.shape
            or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))
            or not np.isin(y, [0, 1]).all() or np.any(hard & (y != 0))
            or not 0 < min_precision <= 1 or min_accepts < 1
            or (max_hard_negative_fpr is not None and not 0 <= max_hard_negative_fpr <= 1)):
        raise ValueError("Invalid calibration vectors or operating point")
    order = np.argsort(-scores, kind="stable")
    ordered, y, hard = scores[order], y[order], hard[order]
    cum_correct, cum_hard = np.cumsum(y), np.cumsum(hard)
    boundaries = np.flatnonzero(np.r_[ordered[:-1] != ordered[1:], True]) if len(order) else []
    total_hard = int(hard.sum())
    selected = None
    for i in boundaries:
        n, n_correct, n_hard = int(i+1), int(cum_correct[i]), int(cum_hard[i])
        precision = n_correct/n
        hard_fpr = n_hard/total_hard if total_hard else None
        if (precision >= min_precision and n >= min_accepts
                and (max_hard_negative_fpr is None
                     or (hard_fpr is not None and hard_fpr <= max_hard_negative_fpr))):
            selected = dict(threshold=float(ordered[i]), accepted=n, correct=n_correct,
                            incorrect=n-n_correct, precision=precision, recall=n_correct/int(y.sum()),
                            hard_negative_accepted=n_hard, hard_negative_total=total_hard,
                            hard_negative_fpr=hard_fpr)
    return selected if selected is not None else dict(
        threshold=None, accepted=0, correct=0, incorrect=0, precision=None, recall=0.,
        hard_negative_accepted=0, hard_negative_total=total_hard,
        hard_negative_fpr=0. if total_hard else None)


def fit_verifier(features, targets, image_keys, *, hard_negative=None, seed=42, folds=5,
                 min_precision=.90, min_accepts=10, l2=.03, hard_weight=2.,
                 max_hard_negative_fpr=None):
    """Fit on official train image groups and set rejection on out-of-fold predictions."""
    x = np.asarray(features, dtype=np.float32)
    labels, keys = np.asarray(targets), np.asarray(image_keys)
    hard = np.zeros(len(labels), dtype=bool) if hard_negative is None else np.asarray(hard_negative, dtype=bool)
    if (x.ndim != 2 or x.shape[1] == 0 or labels.ndim != 1 or len(x) != len(labels)
            or keys.shape != labels.shape or hard.shape != labels.shape):
        raise ValueError("Verifier data shapes must agree")
    if not np.isfinite(x).all() or not np.isin(labels, [-1, 0, 1]).all():
        raise ValueError("Labels must be -1, 0, 1 and all features must be finite")
    if (any(not isinstance(k, str) or not k.startswith("train/") or len(k) <= 6 for k in keys)
            or np.any(hard & (labels != 0))):
        raise ValueError("Use official train image IDs and flag only true negative candidates")
    if folds < 2 or not math.isfinite(l2) or l2 <= 0 or not math.isfinite(hard_weight) or hard_weight < 1:
        raise ValueError("Invalid verifier training settings")
    chosen = labels >= 0
    x, y, keys, hard = x[chosen], labels[chosen].astype(np.int64), keys[chosen], hard[chosen]
    assigned = _group_folds(keys, y, folds, seed)
    oof = np.full(len(y), np.nan)
    fold_records = []
    for fold in range(folds):
        valid = assigned == fold
        if not valid.any() or np.intersect1d(keys[valid], keys[~valid]).size:
            raise ValueError("Unexpected image group split or empty OOF fold")
        model = _train_linear(x[~valid], y[~valid], hard[~valid], l2, hard_weight)
        oof[valid] = model.predict_proba(x[valid])
        fold_records.append(dict(fold=fold, heldout_images=len(set(keys[valid])),
                                 candidates=int(valid.sum()), positives=int(y[valid].sum())))
    op = choose_threshold(oof, y, min_precision=min_precision, min_accepts=min_accepts,
                          hard_negative=hard, max_hard_negative_fpr=max_hard_negative_fpr)
    final = _train_linear(x, y, hard, l2, hard_weight)
    final = Verifier(final.mean, final.scale, final.weight, final.bias, op["threshold"])
    receipt = dict(method="regularized_logistic_grouped_train_oof", seed=seed, folds=fold_records,
                   train_images=len(set(keys)), positives=int(y.sum()), negatives=int((y == 0).sum()),
                   ignored=int((~chosen).sum()), hard_negatives=int(hard.sum()),
                   l2=l2, hard_negative_weight=hard_weight, min_precision=min_precision,
                   min_accepts=min_accepts, max_hard_negative_fpr=max_hard_negative_fpr,
                   operating_point=op)
    return final, receipt
