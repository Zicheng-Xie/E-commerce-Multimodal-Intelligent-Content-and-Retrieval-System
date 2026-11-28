"""Dress-only box-prompt branches and train-only graded mask quality targets."""

from __future__ import annotations

import time

import numpy as np
from PIL import Image

from multimodal_ecommerce.ap50_head import head_probabilities
from multimodal_ecommerce.dress_repair import apply_adaptation
from multimodal_ecommerce.grounded_segmentation import GroundedPredictor, validate_prediction

FACTORS = {"G0": 1.0, "G5": 1.05, "G10": 1.1}
THRESHOLDS = np.arange(50, 100, 5, dtype=np.int64) / 100


def prompt_boxes(boxes, labels, factor, hw):
    """Expand only predicted dress prompts; retain detection boxes elsewhere."""
    boxes = np.asarray(boxes, dtype=np.float32)
    labels = np.asarray(labels)
    h, w = hw
    if (boxes.shape != (len(labels), 4) or not np.isfinite(boxes).all()
            or factor not in FACTORS.values() or min(h, w) <= 0):
        raise ValueError("Invalid dress prompt input")
    out = boxes.copy()
    if factor == 1:
        return out
    ids = labels == 3
    centers = (boxes[ids, :2] + boxes[ids, 2:]) / 2
    half = (boxes[ids, 2:] - boxes[ids, :2]) * (factor / 2)
    out[ids, :2] = np.maximum(centers - half, 0)
    out[ids, 2:] = np.minimum(centers + half, [w, h])
    return out


def quality_targets(labels, gt_labels, overlaps, objective):
    """Evaluator-only supervision, max IoU to GT of the predicted category."""
    labels, gt_labels = np.asarray(labels), np.asarray(gt_labels)
    overlaps = np.asarray(overlaps, dtype=float)
    if (objective not in ("binary", "quality")
            or overlaps.shape != (len(labels), len(gt_labels))
            or not np.isfinite(overlaps).all()
            or np.any((overlaps < 0) | (overlaps > 1))):
        raise ValueError("Invalid quality target input")
    best = np.array([max(overlaps[j, gt_labels == c], default=0.)
                     for j, c in enumerate(labels)])
    ts = np.array([.5]) if objective == "binary" else THRESHOLDS
    return (best[:, None] >= ts[None, :]).mean(1).astype(np.float32)


def score_branch(raw, features, baseline, baseline_features, fixed_heads, dress_head):
    """Change dress geometry/score only; upper/lower features stay from G0."""
    base, _ = apply_adaptation(baseline, baseline_features, fixed_heads)
    selected = raw["labels"] == 3
    scores = base["scores"].copy()
    if np.any(selected):
        scores[selected] = .5 * raw["scores"][selected] + .5 * head_probabilities(
            features[selected], dress_head)
    result = dict(raw, scores=scores,
                  original_detection_scores=raw["scores"].copy(),
                  original_labels=raw["labels"].copy())
    protected = ~selected
    for key in ("labels", "boxes", "masks"):
        if not np.array_equal(result[key][protected], baseline[key][protected]):
            raise ValueError("Protected upper/lower geometry changed")
    if not np.array_equal(result["scores"][protected], base["scores"][protected]):
        raise ValueError("Protected upper/lower scores changed")
    return result


def geometry_summary(rows):
    """Rank-independent per-GT best same-class IoU, Dice and coverage."""
    result = {}
    for category in (1, 2, 3):
        values = []
        for row in rows:
            gt, labels = np.asarray(row["gt_labels"]), np.asarray(row["labels"])
            overlaps = np.asarray(row["mask_ious"], float).reshape(len(labels), len(gt))
            for k in np.flatnonzero(gt == category):
                values.append(float(max(overlaps[labels == category, k], default=0.)))
        v = np.asarray(values)
        result[str(category)] = dict(
            gt=len(values), mean_best_iou=float(v.mean()) if len(v) else None,
            mean_best_dice=float((2*v/(1+v)).mean()) if len(v) else None,
            coverage50=float((v >= .5).mean()) if len(v) else None)
    return result


def gate(baseline, candidate, base_geometry, candidate_geometry, minimum=.01):
    """All three dress AP gains, protected classes, and actual geometry gains."""
    deltas = {f"{c}_{m}": candidate["per_class"][c][m] - baseline["per_class"][c][m]
              for c in ("1", "2", "3") for m in ("ap", "ap50", "ap75")}
    bg, cg = base_geometry["3"], candidate_geometry["3"]
    checks = dict(
        dress_each_one_point=all(deltas[f"3_{m}"] >= minimum - 1e-12
                                 for m in ("ap", "ap50", "ap75")),
        protected_classes_unchanged=all(abs(deltas[f"{c}_{m}"]) <= 1e-12
                                        for c in ("1", "2") for m in ("ap", "ap50", "ap75")),
        overall_ap_increases=candidate["mean_ap"] > baseline["mean_ap"],
        coverage_not_lower=cg["coverage50"] >= bg["coverage50"] - 1e-12,
        actual_iou_increases=cg["mean_best_iou"] > bg["mean_best_iou"] + 1e-12,
        actual_dice_increases=cg["mean_best_dice"] > bg["mean_best_dice"] + 1e-12)
    return dict(passed=all(checks.values()), checks=checks, deltas=deltas,
                geometry_deltas={k: cg[k] - bg[k] for k in
                                 ("coverage50", "mean_best_iou", "mean_best_dice")})


class BranchPredictor:
    """Fresh image-only DINO/HQ inference with one shared image encoding."""

    def __init__(self, selection):
        self.engine = GroundedPredictor(selection["base"])
        self.engine.dino.requires_grad_(False)
        self.engine.sam.requires_grad_(False)

    def predict(self, image_path, branches=("G0", "G5", "G10")):
        import torch

        if not branches or branches[0] != "G0" or len(set(branches)) != len(branches) or any(
                b not in FACTORS for b in branches):
            raise ValueError("G0 and unique fixed branches required")
        started = time.perf_counter()
        with Image.open(image_path) as im:
            image = im.convert("RGB")
        detection = self.engine.detect(image)
        detect_seconds = detection.pop("detection_seconds")
        boxes, labels = detection["boxes"], detection["labels"]
        predictor = self.engine.sam_predictor
        masks = np.zeros((len(labels), image.height, image.width), bool)
        quality = np.zeros(len(labels), np.float32)
        result, decode_seconds = {}, {}
        encoding_seconds = 0.
        try:
            with torch.inference_mode():
                if len(labels):
                    t = time.perf_counter()
                    predictor.set_image(np.asarray(image))
                    encoding_seconds = time.perf_counter() - t
                for branch in branches:
                    t = time.perf_counter()
                    prompts = prompt_boxes(boxes, labels, FACTORS[branch], masks.shape[1:])
                    ids = np.arange(len(labels)) if branch == "G0" else np.flatnonzero(labels == 3)
                    if branch != "G0":
                        masks = result["G0"]["masks"].copy()
                        quality = result["G0"]["sam_quality"].copy()
                    if len(ids):
                        transformed = predictor.transform.apply_boxes_torch(
                            torch.as_tensor(prompts[ids], dtype=torch.float32), masks.shape[1:])
                        size = self.engine.config["box_batch_size"]
                        for offset in range(0, len(ids), size):
                            m, q, _ = predictor.predict_torch(
                                point_coords=None, point_labels=None,
                                boxes=transformed[offset:offset+size],
                                multimask_output=False, hq_token_only=True)
                            masks[ids[offset:offset+size]] = m[:, 0].cpu().numpy()
                            quality[ids[offset:offset+size]] = q[:, 0].cpu().numpy()
                    result[branch] = dict(
                        detection, masks=masks, sam_quality=quality,
                        prompt_boxes=prompts, prompt_factor=np.array(FACTORS[branch]),
                        mask_mode_code=np.array(1),
                        leaf_category_ids=np.full(len(labels), -1, np.int64))
                    validate_prediction(result[branch], (image.height, image.width))
                    decode_seconds[branch] = time.perf_counter() - t
        finally:
            predictor.reset_image()
        return result, dict(total_seconds=time.perf_counter()-started,
                            detection_seconds=detect_seconds,
                            encoding_seconds=encoding_seconds,
                            decoding_seconds=decode_seconds)
