"""Raw detector replay and phrase-score controls without changing historical code."""

from __future__ import annotations

import importlib
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from multimodal_ecommerce.grounded_prompt import phrase_scores, phrase_slots
from multimodal_ecommerce.grounded_segmentation import clean_detections


def aggregate(
    logits: np.ndarray, slots: list[list[int]], aliases: list, policy: str
) -> tuple:
    """Score whole phrases using the historical max or official positive map.

    Args:
        logits: Query-by-token pre-sigmoid scores, including masked padding.
        slots: Exact token indices of each phrase.
        aliases: Ordered phrase and top-category pairs.
        policy: Either max_token or span_normalized.

    Returns:
        Confidence, class, phrase index and all phrase scores as NumPy arrays.
    """
    import torch

    if policy not in {"max_token", "span_normalized"}:
        raise ValueError("Unknown phrase aggregation")
    values = torch.from_numpy(logits)
    if len(slots) != len(aliases) or not slots or any(not s for s in slots):
        raise ValueError("Missing phrase span")
    indices = [i for span in slots for i in span]
    if min(indices) < 0 or max(indices) >= values.shape[1]:
        raise ValueError("Truncated phrase tokens")
    if not torch.isfinite(values[:, indices]).all():
        raise ValueError("Nonfinite scores at phrase tokens")
    if policy == "max_token":
        result = phrase_scores(values, slots, aliases)
    else:
        weights = torch.zeros((len(slots), values.shape[1]), dtype=torch.float32)
        for j, span in enumerate(slots):
            weights[j, span] = 1
        weights = weights / (weights.sum(-1)[:, None] + 1e-6)
        # Same matrix orientation, sigmoid placement and epsilon as vl_utils.py.
        scores = (weights @ values.sigmoid().T).T
        confidence, phrase = scores.max(-1)
        classes = torch.tensor([c for _, c in aliases])[phrase]
        result = confidence, classes, phrase, scores
    return tuple(x.cpu().numpy() for x in result)


def validate_raw(raw: dict, slots: list[list[int]]) -> None:
    """Validate lossless raw output while allowing model-masked padding logits.

    Args:
        raw: Query boxes, raw logits, input IDs and token offsets.
        slots: Phrase token spans whose logits must be finite.
    """
    b, logits = raw["boxes"], raw["logits"]
    if b.shape != (900, 4) or logits.shape != (900, 256):
        raise ValueError("Unexpected frozen detector shape")
    if b.dtype != np.float32 or logits.dtype != np.float32:
        raise ValueError("Raw detector output must retain FP32")
    if not np.isfinite(b).all() or np.isnan(logits).any() or np.isposinf(logits).any():
        raise ValueError("Corrupt raw values")
    if not np.array_equal(raw["query_ids"], np.arange(900)):
        raise ValueError("Query identities changed")
    if raw["offsets"].shape != (len(raw["input_ids"]), 2):
        raise ValueError("Token offset length mismatch")
    if max(i for s in slots for i in s) >= len(raw["input_ids"]):
        raise ValueError("Missing input phrase tokens")
    if not np.isfinite(logits[:, [i for s in slots for i in s]]).all():
        raise ValueError("Masked phrase tokens")


def detections(
    raw: dict, aliases: list, slots: list, config: dict, policy: str
) -> dict:
    """Apply a scoring control and the existing fixed post-processing.

    Args:
        raw: Complete raw detector output.
        aliases: Frozen phrase/category mapping.
        slots: Phrase token indices.
        config: Original detector thresholds and image dimensions.
        policy: Phrase aggregation name.

    Returns:
        Standard detection arrays plus original query IDs.
    """
    scores, labels, phrase, all_scores = aggregate(
        raw["logits"], slots, aliases, policy
    )
    boxes, scores, labels, keep = clean_detections(
        raw["boxes"],
        scores,
        labels,
        int(raw["width"]),
        int(raw["height"]),
        config["box_threshold"],
        config["nms_threshold"],
        config["max_detections"],
    )
    return dict(
        boxes=boxes,
        scores=scores.astype(np.float32),
        labels=labels,
        alias_indices=phrase[keep],
        alias_scores=all_scores[keep],
        query_ids=keep,
    )


class RawDetector:
    """Load only the existing frozen DINO; image inference never accepts GT."""

    def __init__(self, config: dict, aliases: list) -> None:
        """Load local weights without changing dependencies.

        Args:
            config: Historical CPU model configuration.
            aliases: Frozen phrases for this replay.
        """
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        torch.set_num_threads(config["threads"])
        self.processor = AutoProcessor.from_pretrained(
            config["dino_path"], local_files_only=True
        )
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            config["dino_path"], local_files_only=True
        ).eval()
        self.model.requires_grad_(False)
        self.prompt, self.slots, self.ids = phrase_slots(
            self.processor.tokenizer, aliases, self.model.config.max_text_len
        )
        tokenized = self.processor.tokenizer(self.prompt, return_offsets_mapping=True)
        self.offsets = np.array(tokenized["offset_mapping"], dtype=np.int64)

    def predict(self, image_path: str) -> tuple[dict, float]:
        """Return full pre-filter predictions from pixels alone.

        Args:
            image_path: Source image path.

        Returns:
            Lossless raw arrays and actual detector wall time.
        """
        import torch

        start = time.perf_counter()
        with Image.open(image_path) as im:
            image = im.convert("RGB")
        inputs = self.processor(images=image, text=self.prompt, return_tensors="pt")
        if inputs["input_ids"][0].tolist() != self.ids:
            raise ValueError("Processor truncated or changed the prompt")
        with torch.inference_mode():
            out = self.model(**inputs)
        b = out.pred_boxes[0]
        center, half = b[:, :2], b[:, 2:] / 2
        boxes = torch.cat([center - half, center + half], -1) * b.new_tensor(
            [image.width, image.height, image.width, image.height]
        )
        raw = dict(
            boxes=boxes.cpu().numpy(),
            logits=out.logits[0].cpu().numpy(),
            query_ids=np.arange(len(boxes), dtype=np.int64),
            input_ids=np.array(self.ids, dtype=np.int64),
            offsets=self.offsets,
            width=np.array(image.width),
            height=np.array(image.height),
        )
        validate_raw(raw, self.slots)
        return raw, time.perf_counter() - start


class NativeSegmenter:
    """Box-prompted HQ-SAM with the historical implementation and no DINO copy."""

    def __init__(self, config: dict) -> None:
        """Load original native weights for masks that cannot be reused.

        Args:
            config: Historical native HQ-SAM settings.
        """
        import torch

        torch.set_num_threads(config["threads"])
        self.config = config
        name = "module3_hq_native"
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = [
                str(Path(config["sam_source"]).resolve() / "segment_anything")
            ]
            sys.modules[name] = package
        registry = importlib.import_module(name + ".build_sam").sam_model_registry
        predictor = importlib.import_module(name + ".predictor").SamPredictor
        self.sam = registry["vit_b"]()
        self.sam.load_state_dict(
            torch.load(
                Path(config["sam_path"]) / "sam_hq_vit_b.pth",
                map_location="cpu",
                weights_only=True,
            ),
            strict=True,
        )
        self.sam.eval().requires_grad_(False)
        self.sam_predictor = predictor(self.sam)

    def segment(self, image: Image.Image, boxes: np.ndarray) -> tuple:
        """Use the same native box transform and single-mask decoding as B0.

        Args:
            image: Original RGB image.
            boxes: Original-image xyxy coordinates.

        Returns:
            Binary masks, native quality scores and decode wall time.
        """
        import torch

        if not len(boxes):
            return (
                np.zeros((0, image.height, image.width), bool),
                np.zeros(0, np.float32),
                0.0,
            )
        start = time.perf_counter()
        with torch.inference_mode():
            self.sam_predictor.set_image(np.asarray(image))
            transformed = self.sam_predictor.transform.apply_boxes_torch(
                torch.as_tensor(boxes, dtype=torch.float32), (image.height, image.width)
            )
            masks, quality = [], []
            for offset in range(0, len(boxes), self.config["box_batch_size"]):
                m, q, _ = self.sam_predictor.predict_torch(
                    point_coords=None,
                    point_labels=None,
                    boxes=transformed[offset : offset + self.config["box_batch_size"]],
                    multimask_output=False,
                    hq_token_only=False,
                )
                masks.extend(m[:, 0].cpu().numpy())
                quality.extend(q[:, 0].cpu().tolist())
        self.sam_predictor.reset_image()
        return (
            np.array(masks, dtype=bool),
            np.array(quality, dtype=np.float32),
            time.perf_counter() - start,
        )


class CachedScoringPredictor:
    """Replay raw DINO scores and reuse only exact-image/exact-box native masks."""

    def __init__(self, settings: dict, inputs: dict, aliases: list) -> None:
        """Prepare a pixel-only predictor; inputs contain IDs but no GT objects.

        Args:
            settings: Frozen base config, token spans and cache locations.
            inputs: Image path to sanitized input metadata mapping.
            aliases: Frozen phrases and top-class mapping.
        """
        self.settings, self.inputs, self.aliases = settings, inputs, aliases
        self.segmenter: Any = None

    def predict(self, image_path: str) -> tuple[dict, dict]:
        """Generate end-to-end predictions from verified detector cache and pixels.

        Args:
            image_path: Source image, with no annotation argument.

        Returns:
            Standard prediction arrays and explicitly cache-aware timings.
        """
        from multimodal_ecommerce.grounded_segmentation import (
            load_prediction,
            validate_prediction,
        )
        from multimodal_ecommerce.segmentation import sha256_file

        start = time.perf_counter()
        row = self.inputs[str(image_path)]
        stem = row["image_id"].replace("/", "_")
        if sha256_file(Path(image_path)) != row["image_sha256"]:
            raise ValueError("Image changed before mask reuse")
        raw_path = Path(self.settings["raw"]) / (stem + ".npz")
        if sha256_file(raw_path) != row["raw_sha256"]:
            raise ValueError("Raw detector cache changed")
        with np.load(raw_path, allow_pickle=False) as saved:
            raw = {k: saved[k] for k in saved.files}
        validate_raw(raw, self.settings["slots"])
        pred = detections(
            raw,
            self.aliases,
            self.settings["slots"],
            self.settings["base"],
            "span_normalized",
        )
        replay = time.perf_counter() - start
        reference_path = Path(self.settings["reference"]) / (stem + ".npz")
        if sha256_file(reference_path) != row["reference_sha256"]:
            raise ValueError("Reference mask cache changed")
        reference = load_prediction(reference_path)
        lookup = {b.tobytes(): j for j, b in enumerate(reference["boxes"])}
        reuse = [lookup.get(b.tobytes()) for b in pred["boxes"]]
        missing = [j for j, v in enumerate(reuse) if v is None]
        height, width = int(raw["height"]), int(raw["width"])
        masks = np.zeros((len(reuse), height, width), bool)
        quality = np.zeros(len(reuse), np.float32)
        for j, k in enumerate(reuse):
            if k is not None:
                masks[j], quality[j] = (
                    reference["masks"][k],
                    reference["sam_quality"][k],
                )
        seconds = 0.0
        if missing:
            if self.segmenter is None:
                self.segmenter = NativeSegmenter(self.settings["base"])
            with Image.open(image_path) as im:
                image = im.convert("RGB")
            new, qs, seconds = self.segmenter.segment(image, pred["boxes"][missing])
            masks[missing], quality[missing] = new, qs
        pred.update(
            masks=masks,
            sam_quality=quality,
            leaf_category_ids=np.full(len(reuse), -1, np.int64),
            mask_reused=np.array([k is not None for k in reuse], dtype=bool),
        )
        validate_prediction(pred, (height, width))
        return pred, dict(
            total_seconds=time.perf_counter() - start,
            detection_seconds=replay,
            segmentation_seconds=seconds,
            mask_reused_count=len(reuse) - len(missing),
            new_mask_count=len(missing),
            cache_aware_timing=True,
        )
