"""Measure original and frozen adapted HQ-SAM masks at identical dress boxes."""

from collections import Counter
from pathlib import Path
import resource
import time

import numpy as np
from PIL import Image
import torch

from multimodal_ecommerce.dress_class_inference import DressPromptPredictor
from multimodal_ecommerce.dress_conditional_lora import (
    LOOSE_CUTOFFS, PRIMARY_CUTOFFS, hem_roi, hem_stability, trigger_mask,
)
from multimodal_ecommerce.dress_guard_edges import adapted_decoder, decode, snapshot_embedding
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_protected_study import atomic_npz
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.segmentation import sha256_file


ROOT = Path("artifacts/module3_dress_conditional_lora_v1")
PILOT = Path("artifacts/module3_dress_guard_edges_v1")
ADAPTER = PILOT / "decoder_lora_rank4.pt"
CAPTURE_COUNTS = {"pilot": 32, "development": 500}
LOGIT_OFFSET = 1.0
MASK_ARMS = ("native", "lora", "strict", "loose")


def verified_adapter():
    manifest = read(PILOT / "pilot_manifest.json")
    result = read(PILOT / "result.json")
    if (result["status"] not in ("pilot_gate_failed", "pilot_passed")
            or result["identity"] != digest(manifest)
            or result["adapter_sha256"] != sha256_file(ADAPTER)
            or result["sample_counts"] != {"train": 32, "edge": 16, "ordinary": 16}
            or manifest["rank"] != 4):
        raise ValueError("Frozen diagnostic LoRA checkpoint changed")
    return manifest, result


def frozen_decoder(predictor):
    """Read the historical adapter for this diagnostic, independent of its release gate."""
    _, result = verified_adapter()
    decoder, parameters = adapted_decoder(predictor)
    state = torch.load(ADAPTER, map_location="cpu", weights_only=True)
    if state["identity"] != result["identity"] or set(state["weights"]) != set(parameters):
        raise ValueError("LoRA checkpoint keys or experiment identity changed")
    with torch.no_grad():
        for name, param in parameters.items():
            value = state["weights"][name]
            if value.shape != param.shape or value.dtype != param.dtype or not torch.isfinite(value).all():
                raise ValueError("Unexpected diagnostic LoRA weight: " + name)
            param.copy_(value)
    return decoder.requires_grad_(False).eval()


class SameBoxCapture:
    """Image bytes and frozen boxes are the full inference input."""

    def __init__(self, config):
        engine = DressPromptPredictor(config, "dress").engine
        self.predictor = engine.sam_predictor
        self.decoder = frozen_decoder(self.predictor)
        self.batch_size = config["box_batch_size"]
        self.calls = Counter()
        self.hooks = [
            obj.register_forward_pre_hook(self._counter(name)) for name, obj in (
                ("dino", engine.dino),
                ("sam_encode", self.predictor.model.image_encoder),
                ("native_decode", self.predictor.model.mask_decoder),
                ("lora_decode", self.decoder),
            )
        ]

    def _counter(self, name):
        def count(*_):
            self.calls[name] += 1
        return count

    def close(self):
        for handle in self.hooks:
            handle.remove()

    def _decode_lora(self, cache, boxes, shape):
        if not len(boxes):
            return np.zeros((0, *shape), dtype=bool), np.zeros(0, dtype=bool)
        masks, valid = [], []
        for first in range(0, len(boxes), self.batch_size):
            logits = decode(self.predictor, self.decoder, cache, boxes[first:first+self.batch_size]).cpu().numpy()
            finite = np.isfinite(logits).all(axis=(1, 2))
            proposed = logits > self.predictor.model.mask_threshold
            usable = finite & proposed.any(axis=(1, 2))
            masks.append(proposed & usable[:, None, None])
            valid.append(usable)
        return np.concatenate(masks), np.concatenate(valid)

    @torch.inference_mode()
    def predict(self, image_path, all_boxes, selected, *, measure_selective=False):
        start = time.perf_counter()
        self.calls.clear()
        with Image.open(image_path) as image:
            pixels = np.asarray(image.convert("RGB"))
        hw = pixels.shape[:2]
        all_boxes = np.asarray(all_boxes, dtype=np.float32)
        indices = np.asarray(selected, dtype=np.int64)
        count = len(indices)
        if (all_boxes.shape != (len(all_boxes), 4) or indices.shape != (count,)
                or np.any(indices < 0) or np.any(indices >= len(all_boxes))
                or not np.isfinite(all_boxes).all()):
            raise ValueError("Invalid frozen same-box prompts")
        regions = indices // self.batch_size
        native_masks = np.zeros((count, *hw), dtype=bool)
        lora_masks = np.zeros_like(native_masks)
        quality = np.full(count, np.nan, dtype=np.float32)
        stability = np.full(count, np.nan, dtype=np.float32)
        roi = np.full((count, 4), -1, dtype=np.int64)
        adapted_valid = np.zeros(count, dtype=bool)
        timing = dict(encoding_seconds=0., native_seconds=0., lora_seconds=0., feature_seconds=0.)
        selective, parity, subset_batches, selected_counts = {}, {}, {}, {}
        threshold = float(self.predictor.model.mask_threshold)
        native = self.predictor
        cache = None
        try:
            if count:
                t = time.perf_counter()
                native.set_image(pixels)
                timing["encoding_seconds"] = time.perf_counter() - t
                cache = snapshot_embedding(native)
                transformed = native.transform.apply_boxes_torch(torch.as_tensor(all_boxes), hw)
                for region in np.unique(regions):
                    first = int(region) * self.batch_size
                    t = time.perf_counter()
                    logits, iou, _ = native.predict_torch(
                        point_coords=None, point_labels=None, boxes=transformed[first:first+self.batch_size],
                        multimask_output=False, hq_token_only=True, return_logits=True,
                    )
                    timing["native_seconds"] += time.perf_counter() - t
                    t = time.perf_counter()
                    for destination in np.flatnonzero(regions == region):
                        source = int(indices[destination]) - first
                        raw = logits[source, 0].cpu().numpy()
                        if not np.isfinite(raw).all():
                            raise ValueError("Nonfinite original HQ logits")
                        native_masks[destination] = raw > threshold
                        quality[destination] = float(iou[source, 0].cpu())
                        bounds = hem_roi(raw, threshold)
                        if bounds is not None:
                            roi[destination] = bounds
                        stability[destination] = hem_stability(raw, mask_threshold=threshold, offset=LOGIT_OFFSET)
                    timing["feature_seconds"] += time.perf_counter() - t
                t = time.perf_counter()
                lora_masks, adapted_valid = self._decode_lora(cache, all_boxes[indices], hw)
                timing["lora_seconds"] = time.perf_counter() - t
            if measure_selective:
                for name, (q, s) in (("strict", PRIMARY_CUTOFFS), ("loose", LOOSE_CUTOFFS)):
                    t = time.perf_counter()
                    decision = trigger_mask(quality, stability, "and", quality_cutoff=q, stability_cutoff=s)
                    timing[name+"_trigger_seconds"] = time.perf_counter() - t
                    origin = self.calls["lora_decode"]
                    t = time.perf_counter()
                    masks, valid = self._decode_lora(cache, all_boxes[indices[decision]], hw)
                    timing[name+"_lora_seconds"] = time.perf_counter() - t
                    chosen = np.flatnonzero(decision)
                    selected_counts[name] = len(chosen)
                    subset_batches["lora_"+name+"_decode"] = self.calls["lora_decode"] - origin
                    expected = (len(chosen)+self.batch_size-1)//self.batch_size
                    if subset_batches["lora_"+name+"_decode"] != expected:
                        raise ValueError("Selective LoRA decoder call count differs")
                    output = native_masks.copy()
                    output[chosen[valid]] = masks[valid]
                    selective[name+"_masks"] = output
                    selective[name+"_trigger"] = decision
                    parity[name] = bool(np.array_equal(valid, adapted_valid[decision])
                                        and np.array_equal(masks, lora_masks[decision]))
        finally:
            if count:
                native.reset_image()
        actual = {key: self.calls[key] for key in ("dino", "sam_encode", "native_decode", "lora_decode")}
        full = (count + self.batch_size - 1) // self.batch_size
        expected = dict(dino=0, sam_encode=int(count > 0), native_decode=len(np.unique(regions)),
                        lora_decode=full+sum(subset_batches.values()))
        if actual != expected:
            raise ValueError("Same-box decoder run did not use the intended native/LoRA calls")
        timing["total_seconds"] = time.perf_counter() - start
        return dict(boxes=all_boxes[indices], native_masks=native_masks, lora_masks=lora_masks,
                    native_quality=quality, hem_stability=stability, hem_roi=roi,
                    adapted_valid=adapted_valid, **selective), dict(
                        calls=dict(actual, lora_full_decode=full, **subset_batches), timing=timing,
                        subset_parity=parity, selected_counts=selected_counts,
                        mask_threshold=threshold, logit_offset=LOGIT_OFFSET,
                        inference_gt_used=False, adapter_training_updates=0,
                        max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def capture_paths(root, split, row):
    stem = Path(root) / "fresh" / split / row["image_id"].replace("/", "_")
    return stem.with_suffix(".npz"), stem.with_suffix(".json")


def commit_capture(root, split, row, protocol, data, receipt):
    path, marker = capture_paths(root, split, row)
    arrays = {k: v for k, v in data.items() if k not in {a+"_masks" for a in MASK_ARMS}}
    shape = data["native_masks"].shape
    if shape != data["lora_masks"].shape or shape[1:] != (row["height"], row["width"]):
        raise ValueError("Same-box masks do not use original image dimensions")
    arrays["mask_shape"] = np.asarray(shape, np.int64)
    for name in MASK_ARMS:
        if name+"_masks" in data:
            masks = data[name+"_masks"]
            if masks.shape != shape:
                raise ValueError("Selective same-box masks do not match original layout")
            arrays[name+"_mask_bits"] = np.packbits(masks.reshape(-1))
    atomic_npz(path, **arrays)
    atomic_json(marker, dict(
        receipt, role=split, identity=digest(protocol), image_id=row["image_id"], image_sha256=row["image_sha256"],
        instances=shape[0], sha256=sha256_file(path),
    ))


def capture_receipt(root, split, row, protocol=None):
    path, marker = capture_paths(root, split, row)
    if not marker.is_file():
        return None
    protocol = read(marker.parent / "protocol.json") if protocol is None else protocol
    receipt = read(marker)
    count = receipt["instances"]
    calls = receipt["calls"]
    size = protocol["batch_size"]
    subset = receipt["selected_counts"]
    expected_subsets = {f"lora_{name}_decode": (n+size-1)//size for name, n in subset.items()}
    if any(not 0 <= n <= count for n in subset.values()):
        raise ValueError("Invalid selective LoRA counts")
    full = (count+size-1)//size
    if (receipt["role"] != split or receipt["identity"] != digest(protocol)
            or receipt["image_id"] != row["image_id"] or receipt["image_sha256"] != row["image_sha256"]
            or receipt["inference_gt_used"] or receipt["adapter_training_updates"] != 0
            or receipt["logit_offset"] != LOGIT_OFFSET or calls["dino"] != 0
            or calls["sam_encode"] != int(count > 0) or calls["lora_full_decode"] != full
            or calls["lora_decode"] != full+sum(expected_subsets.values())
            or any(calls.get(k) != n for k, n in expected_subsets.items())
            or not int(count > 0) <= calls["native_decode"] <= count
            or not path.is_file() or receipt["sha256"] != sha256_file(path)):
        raise ValueError("Same-box capture receipt changed: " + row["image_id"])
    return receipt


def load_capture(root, split, row):
    receipt = capture_receipt(root, split, row)
    if receipt is None:
        raise FileNotFoundError("Missing same-box capture: " + row["image_id"])
    path, _ = capture_paths(root, split, row)
    with np.load(path, allow_pickle=False) as parts:
        shape = tuple(parts["mask_shape"].tolist())
        if shape != (receipt["instances"], row["height"], row["width"]):
            raise ValueError("Invalid archived same-box mask dimensions")
        total = int(np.prod(shape))
        data = {k: parts[k].copy() for k in parts.files
                if k not in ("mask_shape", *[a+"_mask_bits" for a in MASK_ARMS])}
        for name in MASK_ARMS:
            if name+"_mask_bits" in parts.files:
                data[name+"_masks"] = np.unpackbits(parts[name+"_mask_bits"], count=total).reshape(shape).astype(bool)
    n = shape[0]
    if (data["boxes"].shape != (n, 4) or data["indices"].shape != (n,)
            or not np.array_equal(data["indices"], np.unique(data["indices"]))
            or data["native_quality"].shape != (n,) or data["hem_stability"].shape != (n,)
            or data["hem_roi"].shape != (n, 4) or data["adapted_valid"].shape != (n,)
            or not np.array_equal(data["lora_masks"].any(axis=(1, 2)), data["adapted_valid"])):
        raise ValueError("Invalid archived same-box instance layout")
    for name, total in receipt["selected_counts"].items():
        flags = data[name+"_trigger"]
        if (flags.shape != (n,) or flags.dtype != bool or np.count_nonzero(flags) != total
                or not np.array_equal(data[name+"_masks"][~flags], data["native_masks"][~flags])):
            raise ValueError("Invalid archived selective decoder layout")
    return data, receipt
