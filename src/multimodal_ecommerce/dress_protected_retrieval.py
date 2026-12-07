"""Conditional whole-dress proposals from the independent long-prompt arm."""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
from typing import Mapping

import numpy as np

from multimodal_ecommerce.grounded_segmentation import validate_prediction

LONG_DRESS_PHRASE = "long one-piece dress"
BASE_DRESS_PHRASE = "dress"


@dataclass(frozen=True)
class RecoveryConfig:
    """Image-only gates shared by cached screening and fresh inference."""

    min_part_score: float = 0.35
    min_x_overlap: float = 0.55
    min_width_ratio: float = 0.45
    max_gap_ratio: float = 0.30
    min_center_separation: float = 0.20
    max_part_mask_overlap: float = 0.75
    trustworthy_dress_score: float = 0.60
    min_span_height: float = 0.80
    min_part_coverage: float = 0.50
    min_long_score: float = 0.40

    def __post_init__(self):
        if any(
            not math.isfinite(getattr(self, f.name))
            or not 0.0 <= getattr(self, f.name) <= 1.0
            for f in fields(self)
        ):
            raise ValueError("Recovery thresholds must be finite fractions")


def _shape(prediction):
    masks = prediction["masks"]
    if masks.ndim != 3 or masks.dtype != bool:
        raise ValueError("Expected one native boolean mask per instance")
    shape = masks.shape[1:]
    validate_prediction(prediction, shape)
    return shape


def _looks_like_split(top, bottom, config):
    tw, bw = top[2] - top[0], bottom[2] - bottom[0]
    th, bh = top[3] - top[1], bottom[3] - bottom[1]
    width, height = min(tw, bw), min(th, bh)
    x_overlap = max(0.0, min(top[2], bottom[2]) - max(top[0], bottom[0]))
    gap = bottom[1] - top[3]
    center_gap = (bottom[1] + bottom[3] - top[1] - top[3]) / 2
    return (
        x_overlap >= config.min_x_overlap * width
        and width >= config.min_width_ratio * max(tw, bw)
        and gap <= config.max_gap_ratio * height
        and center_gap > 0.0
        and center_gap >= config.min_center_separation * height
    )


def _supports_both(box, mask, baseline, pair, areas, config):
    boxes, masks = baseline["boxes"], baseline["masks"]
    top, bottom = pair
    first, second = boxes[top], boxes[bottom]
    # Compute only the common vertical extent of the two regions. The emitted mask
    # always comes intact from one HQ-SAM detection, not from assembling these parts.
    y0 = min(first[1], second[1])
    y1 = max(first[3], second[3])
    vertical = min(box[3], y1) - max(box[1], y0)
    if vertical < config.min_span_height * (y1 - y0):
        return False
    return all(
        np.count_nonzero(mask & masks[i]) >= config.min_part_coverage * areas[i]
        for i in pair
    )


def recovery_pairs(
    baseline: Mapping, config: RecoveryConfig = RecoveryConfig()
) -> tuple[tuple[int, int], ...]:
    """Find adjacent upper/lower predictions with no trusted dress at their location."""
    _shape(baseline)
    boxes, masks, labels, scores = (
        baseline[k] for k in ("boxes", "masks", "labels", "scores")
    )
    eligible = (scores >= config.min_part_score) & np.isin(labels, [1, 2])
    upper = np.flatnonzero(eligible & (labels == 1)).tolist()
    lower = np.flatnonzero(eligible & (labels == 2)).tolist()
    if not upper or not lower:
        return ()
    trusted = np.flatnonzero(
        (labels == 3) & (scores >= config.trustworthy_dress_score)
    ).tolist()
    areas = {i: np.count_nonzero(masks[i]) for i in upper + lower}
    pairs = []
    for i in upper:
        for j in lower:
            if not (
                areas[i] and areas[j] and _looks_like_split(boxes[i], boxes[j], config)
            ):
                continue
            duplicate = np.count_nonzero(masks[i] & masks[j])
            if duplicate >= config.max_part_mask_overlap * min(areas[i], areas[j]):
                continue
            pair = (i, j)
            if any(
                _supports_both(boxes[k], masks[k], baseline, pair, areas, config)
                for k in trusted
            ):
                continue
            pairs.append(pair)
    return tuple(pairs)


def recovery_indices(
    baseline: Mapping,
    long_prediction: Mapping,
    config: RecoveryConfig = RecoveryConfig(),
    *,
    pairs: tuple[tuple[int, int], ...] | None = None,
) -> list[int]:
    """Return indices of actual whole-dress predictions that explain a split pair."""
    if _shape(baseline) != _shape(long_prediction):
        raise ValueError("The prediction arms must use the same image coordinates")
    if pairs is None:
        pairs = recovery_pairs(baseline, config)
    if not pairs:
        return []
    part_labels = baseline["labels"]
    if any(
        i < 0
        or j < 0
        or not i < len(part_labels)
        or not j < len(part_labels)
        or part_labels[i] != 1
        or part_labels[j] != 2
        for i, j in pairs
    ):
        raise ValueError("Invalid upper/lower prediction indices")
    areas = {i: np.count_nonzero(baseline["masks"][i]) for pair in pairs for i in pair}
    labels, scores, masks, boxes = (
        long_prediction[k] for k in ("labels", "scores", "masks", "boxes")
    )
    accepted = []
    for k in np.flatnonzero((labels == 3) & (scores >= config.min_long_score)).tolist():
        if not masks[k].any():
            continue
        if any(
            areas[i]
            and areas[j]
            and _supports_both(boxes[k], masks[k], baseline, (i, j), areas, config)
            for i, j in pairs
        ):
            accepted.append(k)
    return accepted


class LongDressProbe:
    """Run the long phrase in a separate detector call only when a split is plausible.

    An existing predictor configured for the v4 prompt may be shared by one sequential
    worker. The original prompt is restored even if inference fails.
    """

    def __init__(
        self,
        base,
        fixed_heads,
        dress_head,
        config: RecoveryConfig = RecoveryConfig(),
        *,
        predictor=None,
        calls=None,
    ):
        if predictor is None and calls is not None:
            raise ValueError("A shared execution counter requires its predictor")
        self.base = base
        self.fixed_heads = fixed_heads
        self.dress_head = dress_head
        self.config = config
        self.predictor = predictor
        self.calls = calls

    def __call__(self, image_path, baseline):
        from multimodal_ecommerce.ap50_head import extract_features
        from multimodal_ecommerce.dress_class_inference import DressPromptPredictor
        from multimodal_ecommerce.dress_inference import instrument
        from multimodal_ecommerce.dress_quality import score_branch

        pairs = recovery_pairs(baseline, self.config)
        receipt = dict(
            phrase=LONG_DRESS_PHRASE,
            triggered=bool(pairs),
            pairs=[list(pair) for pair in pairs],
            calls=dict(dino=0, sam_encode=0, sam_decode=0),
            long_instances=0,
            long_dress_instances=0,
            eligible_indices=[],
        )
        if not pairs:
            return None, [], receipt
        if self.predictor is None:
            self.predictor = DressPromptPredictor(self.base, BASE_DRESS_PHRASE)
        if self.calls is None:
            self.calls = instrument(self.predictor)
        if not self.predictor.engine.original_prompt:
            raise ValueError("Shared predictor must be on the original v4 phrase")
        snapshot = dict(self.calls)
        try:
            self.predictor.engine.set_dress_phrase(LONG_DRESS_PHRASE)
            predictions, timings = self.predictor.predict(image_path, ("G0",))
        finally:
            self.predictor.engine.set_dress_phrase(BASE_DRESS_PHRASE)
        raw = predictions["G0"]
        features = extract_features(image_path, raw)
        scored = score_branch(
            raw, features, raw, features, self.fixed_heads, self.dress_head
        )
        scored["region_features"] = features
        indices = recovery_indices(baseline, scored, self.config, pairs=pairs)
        n = len(raw["labels"])
        batch = self.base["box_batch_size"]
        actual = {key: self.calls[key] - snapshot[key] for key in receipt["calls"]}
        if actual != dict(
            dino=1, sam_encode=int(n > 0), sam_decode=(n + batch - 1) // batch
        ):
            raise ValueError(
                "Independent prompt execution did not match the declared arm"
            )
        receipt.update(
            calls=actual,
            long_instances=n,
            long_dress_instances=int(np.sum(raw["labels"] == 3)),
            eligible_indices=indices,
            timing=timings,
        )
        return scored, indices, receipt
