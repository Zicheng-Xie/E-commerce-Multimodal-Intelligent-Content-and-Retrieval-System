"""Independent detector/segmenter and append-only policy for lower garments."""

import time

import numpy as np
from PIL import Image

from multimodal_ecommerce.grounded_scoring import (
    NativeSegmenter,
    RawDetector,
    detections,
    validate_raw,
)
from multimodal_ecommerce.grounded_segmentation import validate_prediction

LOWER_TERMS = ("trousers", "denim jeans", "shorts", "separate skirt")
CONTRAST_TERMS = (("shirt", 1), ("dress", 3))
ALIASES = tuple((phrase, 2) for phrase in LOWER_TERMS) + CONTRAST_TERMS
RULES = [
    dict(
        name="novel_30",
        confidence=0.30,
        margin=0.03,
        score_scale=0.5,
        cross_override=False,
    ),
    dict(
        name="novel_35",
        confidence=0.35,
        margin=0.05,
        score_scale=0.5,
        cross_override=False,
    ),
    dict(
        name="verified_35",
        confidence=0.35,
        margin=0.05,
        score_scale=0.5,
        cross_override=True,
    ),
    dict(
        name="verified_40",
        confidence=0.40,
        margin=0.08,
        score_scale=0.5,
        cross_override=True,
    ),
]


class LowerPromptCapture:
    """One supplemental DINO forward and at most one HQ-SAM image encoding."""

    def __init__(self, settings):
        self.settings = settings
        self.detector = RawDetector(settings["detector"], ALIASES)
        self.detector.model.to(settings["detector_device"])
        self.segmenter = NativeSegmenter(settings["hq"])
        self.segmenter.sam.to(settings["sam_device"])

    def detect(self, image):
        import torch

        t = time.perf_counter()
        detector = self.detector
        feed = detector.processor(
            images=image, text=detector.prompt, return_tensors="pt"
        )
        if feed["input_ids"][0].tolist() != detector.ids:
            raise ValueError("Supplemental text tokenization changed")
        feed = feed.to(self.settings["detector_device"])
        with torch.inference_mode():
            out = detector.model(**feed)
            b = out.pred_boxes[0].cpu()
            logits = out.logits[0].cpu().numpy()
        center, half = b[:, :2], b[:, 2:] / 2
        boxes = torch.cat([center - half, center + half], -1) * b.new_tensor(
            [image.width, image.height, image.width, image.height]
        )
        raw = dict(
            boxes=boxes.numpy(),
            logits=logits,
            query_ids=np.arange(len(boxes)),
            input_ids=np.array(detector.ids),
            offsets=detector.offsets,
            width=np.array(image.width),
            height=np.array(image.height),
        )
        validate_raw(raw, detector.slots)
        result = detections(
            raw, ALIASES, detector.slots, self.settings["detector"], "span_normalized"
        )
        choose = np.flatnonzero(result["labels"] == 2)
        return {key: v[choose] for key, v in result.items()}, time.perf_counter() - t

    def predict(self, image_path):
        import torch

        with Image.open(image_path) as f:
            image = f.convert("RGB")
        candidates, seconds = self.detect(image)
        n = len(candidates["labels"])
        predictor = self.segmenter.sam_predictor
        masks = np.empty((n, image.height, image.width), bool)
        quality = np.empty(n, np.float32)
        decode_calls = 0
        sam_start = time.perf_counter()
        try:
            if n:
                with torch.inference_mode():
                    predictor.set_image(np.asarray(image))
                    coords = predictor.transform.apply_boxes_torch(
                        torch.as_tensor(
                            candidates["boxes"],
                            dtype=torch.float32,
                            device=predictor.device,
                        ),
                        (image.height, image.width),
                    )
                    size = self.settings["hq"]["box_batch_size"]
                    for j in range(0, n, size):
                        m, q, _ = predictor.predict_torch(
                            point_coords=None,
                            point_labels=None,
                            boxes=coords[j : j + size],
                            multimask_output=False,
                            hq_token_only=True,
                        )
                        masks[j : j + size] = m[:, 0].cpu().numpy()
                        quality[j : j + size] = q[:, 0].cpu().numpy()
                        decode_calls += 1
        finally:
            predictor.reset_image()
        candidates.update(masks=masks, sam_quality=quality)
        validate_prediction(candidates, (image.height, image.width))
        return candidates, dict(
            detector_seconds=seconds,
            sam_seconds=time.perf_counter() - sam_start,
            dino=1,
            sam_encode=int(bool(n)),
            sam_decode=decode_calls,
            gt_used=False,
        )


def screening(base, candidate, rule):
    """Use only image predictions. Preserve even overlapping baseline objects."""
    masks, labels = base["masks"], base["labels"]
    if (
        not np.all(candidate["labels"] == 2)
        or candidate["masks"].shape[1:] != masks.shape[1:]
    ):
        raise ValueError("Expected aligned lower-only proposals")
    h, w = masks.shape[1:]
    areas = masks.sum(axis=(1, 2))
    selected, decisions = [], []
    priority = np.argsort(-candidate["scores"], kind="stable")
    for j in priority:
        score = float(candidate["scores"][j])
        alias = candidate["alias_scores"][j]
        margin = score - float(np.max(alias[len(LOWER_TERMS) :]))
        mask, box = candidate["masks"][j], candidate["boxes"][j]
        area = int(mask.sum())
        reason = "accepted"
        if score < rule["confidence"] or margin < rule["margin"]:
            reason = "class_evidence"
        elif area < 0.0015 * h * w:
            reason = "small_or_empty"
        else:
            x0, y0 = np.floor(box[:2]).astype(int)
            x1, y1 = np.ceil(box[2:]).astype(int)
            inside = mask[y0:y1, x0:x1].sum()
            if inside / area < 0.70:
                reason = "mask_outside_prompt"
            elif len(selected) >= 2:
                reason = "separate_lower_cap"
            else:
                # Packed intersection is unnecessary for the small post-filter set.
                hit = np.count_nonzero(masks & mask, axis=(1, 2))
                iou = hit / np.maximum(1, areas + area - hit)
                if np.any((labels == 2) & ((iou >= 0.55) | (hit / area >= 0.85))):
                    reason = "existing_lower_duplicate"
                elif np.any((labels == 3) & (hit / area >= 0.85)) and not (
                    rule["cross_override"]
                    and score >= 0.40
                    and margin >= 0.12
                    and np.max(iou[labels == 3], initial=0) >= 0.80
                ):
                    reason = "contained_in_dress"
                elif np.any((labels != 2) & (iou >= 0.70)) and not (
                    rule["cross_override"] and score >= 0.40 and margin >= 0.12
                ):
                    reason = "protected_class_overlap"
                elif any(
                    (mask & candidate["masks"][i]).sum()
                    / max(1, (mask | candidate["masks"][i]).sum())
                    >= 0.55
                    for i in selected
                ):
                    reason = "new_lower_duplicate"
        if reason == "accepted":
            selected.append(int(j))
        decisions.append(
            dict(
                proposal=int(j),
                phrase=LOWER_TERMS[int(candidate["alias_indices"][j])],
                score=score,
                margin=margin,
                reason=reason,
            )
        )
    return np.asarray(selected, dtype=int), decisions


def append_lower(base, candidate, ids, rule):
    """Keep every existing field and original instance order, including supplements."""
    if not len(ids):
        return base
    n = len(base["labels"])
    values = {k: candidate[k][ids] for k in ("boxes", "masks", "labels")}
    values.update(
        scores=(candidate["scores"][ids] * np.float32(rule["score_scale"])),
        is_supplement=np.ones(len(ids), bool),
        source=np.asarray(["lower_prompt"] * len(ids)),
        source_indices=candidate["query_ids"][ids],
        linked_baseline_indices=np.full(len(ids), -1, int),
        region_indices=np.max(base["region_indices"], initial=-1)
        + 1
        + np.arange(len(ids)),
    )
    result = {}
    for key, old in base.items():
        if not isinstance(old, np.ndarray) or not old.ndim or len(old) != n:
            result[key] = old
            continue
        added = values[key]
        dtype = np.result_type(old.dtype, added.dtype) if key == "source" else old.dtype
        result[key] = np.concatenate(
            (old.astype(dtype, copy=False), added.astype(dtype, copy=False))
        )
        if not np.array_equal(result[key][:n], old):
            raise ValueError(f"Original prediction field changed: {key}")
    validate_prediction(result, base["masks"].shape[1:])
    return result
