"""Isolated native HQ-only control, deterministic data selection and nine-metric gate."""

from __future__ import annotations

import hashlib
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from multimodal_ecommerce.grounded_scoring import NativeSegmenter
from multimodal_ecommerce.grounded_segmentation import (
    GroundedPredictor,
    load_prediction,
    mapped_row,
    validate_prediction,
)
from multimodal_ecommerce.segmentation import sha256_file

MODES = {"B0": "sam_hq_sum", "H1": "hq_only"}


def select_development(rows: list, excluded: list, settings: dict) -> list:
    """Select an outcome-independent official validation subset.

    Args:
        rows: Original official validation records, without predictions.
        excluded: All records in the three prior or reserved lists.
        settings: Fixed namespace, image count and minimum GT per class.

    Returns:
        Hash-ordered image records with complete original annotations.
    """
    ids = {r["image_id"] for r in excluded}
    hashes = {r["image_sha256"] for r in excluded}
    if len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate official image IDs")
    if any(r["split"] != "validation" for r in rows):
        raise ValueError("Only official validation is allowed")
    eligible = [
        r
        for r in rows
        if r.get("eligible")
        and r["image_id"] not in ids
        and r["image_sha256"] not in hashes
    ]
    eligible.sort(
        key=lambda r: (
            hashlib.sha256(
                (settings["selection_namespace"] + r["image_id"]).encode()
            ).hexdigest(),
            r["image_id"],
        )
    )
    selected = []
    seen = set()
    for row in eligible:
        if row["image_sha256"] not in seen:
            mapped_row(row)
            seen.add(row["image_sha256"])
            selected.append(row)
        if len(selected) == settings["new_development_images"]:
            break
    counts = Counter(
        o["category_id"] for r in selected for o in mapped_row(r)["objects"]
    )
    if len(selected) != settings["new_development_images"] or any(
        counts[c] < settings["minimum_gt_per_class"] for c in (1, 2, 3)
    ):
        raise ValueError("Insufficient predefined subset or category coverage")
    return selected


def nine_gate(baseline: dict, candidate: dict, minimum_gain: float = 0.01) -> dict:
    """Use unrounded nine-class metrics, retaining partial winners separately.

    Args:
        baseline: Detailed mask curves from the reference scheme.
        candidate: Detailed mask curves from the fixed candidate scheme.
        minimum_gain: Required macro AP gain for a pending confirmation candidate.

    Returns:
        Nine deltas, quick-stage continuation and a development-only decision.
    """
    deltas = {
        f"{c}_{k}": candidate["per_class"][c][k] - baseline["per_class"][c][k]
        for c in ("1", "2", "3")
        for k in ("ap", "ap50", "ap75")
    }
    gain = candidate["mean_ap"] - baseline["mean_ap"]
    passed = all(v > 0 for v in deltas.values()) and gain >= minimum_gain
    return dict(
        deltas=deltas,
        mean_ap_gain=gain,
        quick_continue=any(v > 0 for v in deltas.values()),
        passed=passed,
        status=(
            "pending_confirmation"
            if passed
            else "partial_gain" if any(v > 0 for v in deltas.values()) else "no_gain"
        ),
        default_candidate="B0",
        full_model_result=True,
    )


def segment_modes(
    engine: Any, image: Image.Image, boxes: np.ndarray, modes: list[str]
) -> tuple:
    """Reuse native image encoding while explicitly selecting each mask mode.

    Args:
        engine: Frozen native predictor owner with config and sam_predictor.
        image: RGB image pixels only.
        boxes: Original-image xyxy detection coordinates.
        modes: Explicit subset of sam_hq_sum and hq_only.

    Returns:
        Masks and quality by mode, plus shared encoding and per-mode decode time.
    """
    import torch

    if (
        not modes
        or len(set(modes)) != len(modes)
        or any(m not in MODES.values() for m in modes)
    ):
        raise ValueError("Invalid explicit mask mode")

    def _empty():
        return np.zeros((0, image.height, image.width), bool), np.zeros(0, np.float32)

    if not len(boxes):
        return {m: _empty() for m in modes}, dict(
            encoding_seconds=0.0, decode_seconds={m: 0.0 for m in modes}
        )
    predictor = engine.sam_predictor
    started = time.perf_counter()
    try:
        with torch.inference_mode():
            predictor.set_image(np.asarray(image))
            transformed = predictor.transform.apply_boxes_torch(
                torch.as_tensor(boxes, dtype=torch.float32), (image.height, image.width)
            )
            encoding = time.perf_counter() - started
            results, seconds = {}, {}
            for mode in modes:
                begin = time.perf_counter()
                masks, quality = [], []
                for offset in range(0, len(boxes), engine.config["box_batch_size"]):
                    m, q, _ = predictor.predict_torch(
                        point_coords=None,
                        point_labels=None,
                        boxes=transformed[
                            offset : offset + engine.config["box_batch_size"]
                        ],
                        multimask_output=False,
                        hq_token_only=(mode == "hq_only"),
                    )
                    masks.extend(m[:, 0].cpu().numpy())
                    quality.extend(q[:, 0].cpu().tolist())
                results[mode] = (
                    np.asarray(masks, bool),
                    np.asarray(quality, np.float32),
                )
                seconds[mode] = time.perf_counter() - begin
    finally:
        predictor.reset_image()
    return results, dict(encoding_seconds=encoding, decode_seconds=seconds)


class HistoricalModePredictor:
    """Image-only control using verified historical detections without GT access."""

    def __init__(self, config: dict, inputs: dict, mode: str) -> None:
        """Retain sanitized metadata and initialize the frozen segmenter.

        Args:
            config: Original CPU native HQ-SAM configuration.
            inputs: Image path to image hash, prediction path and prediction hash.
            mode: Explicit native mask mode.
        """
        self.inputs, self.mode = inputs, mode
        self.engine = NativeSegmenter(config)

    def predict(self, image_path: str) -> tuple:
        """Segment cached detection boxes using image pixels and no targets.

        Args:
            image_path: Original source image path only.

        Returns:
            Standard prediction arrays and cache-aware segmentation timings.
        """
        start = time.perf_counter()
        metadata = self.inputs[image_path]
        if (
            sha256_file(Path(image_path)) != metadata["image_sha256"]
            or sha256_file(Path(metadata["prediction_path"]))
            != metadata["prediction_sha256"]
        ):
            raise ValueError("Historical image or prediction changed")
        reference = load_prediction(Path(metadata["prediction_path"]))
        with Image.open(image_path) as im:
            image = im.convert("RGB")
        results, timing = segment_modes(
            self.engine, image, reference["boxes"], [self.mode]
        )
        masks, quality = results[self.mode]
        pred = dict(
            reference,
            masks=masks,
            sam_quality=quality,
            mask_mode_code=np.array(int(self.mode == "hq_only")),
        )
        validate_prediction(pred, (image.height, image.width))
        return pred, dict(
            total_seconds=time.perf_counter() - start,
            detection_seconds=0.0,
            segmentation_seconds=timing["encoding_seconds"]
            + timing["decode_seconds"][self.mode],
            shared_encoding_seconds=timing["encoding_seconds"],
            cache_aware_timing=True,
            detection_reused=True,
        )


class PairedModePredictor:
    """Pixel-only paired B0/H1 prediction with one detector and image encoding."""

    def __init__(self, config: dict) -> None:
        """Load the existing frozen baseline without changing its implementation.

        Args:
            config: Original detector, weights, CPU and coordinate configuration.
        """
        self.engine = GroundedPredictor(config)

    def predict(self, image_path: str) -> tuple:
        """Generate paired masks using identical detection arrays.

        Args:
            image_path: Original image pixels, without annotation input.

        Returns:
            Standard predictions and explicitly shared timing receipts by candidate.
        """
        started = time.perf_counter()
        with Image.open(image_path) as im:
            image = im.convert("RGB")
        detection = self.engine.detect(image)
        seconds = detection.pop("detection_seconds")
        masks, timing = segment_modes(
            self.engine, image, detection["boxes"], list(MODES.values())
        )
        result = {}
        for candidate, mode in MODES.items():
            m, quality = masks[mode]
            pred = dict(
                detection,
                masks=m,
                sam_quality=quality,
                leaf_category_ids=np.full(len(m), -1, np.int64),
                mask_mode_code=np.array(int(mode == "hq_only")),
            )
            validate_prediction(pred, (image.height, image.width))
            result[candidate] = pred
        return result, dict(
            pair_total_seconds=time.perf_counter() - started,
            shared_detection_seconds=seconds,
            **timing,
            shared_pipeline=True,
        )
