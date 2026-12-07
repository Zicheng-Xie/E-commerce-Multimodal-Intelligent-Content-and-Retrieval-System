"""Reconstruct fixed dress pools and build score-only evaluation inputs."""

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from multimodal_ecommerce.ap50_head import extract_features
from multimodal_ecommerce.dress_class_study import heads
from multimodal_ecommerce.dress_guard_study import filter_local
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.dress_protected_dual_study import _load_view, combine_dual, load_dual_heads
from multimodal_ecommerce.dress_protected_study import compact_with_delta, local_candidate_indices
from multimodal_ecommerce.dress_visual_verifier import FrozenCropEncoder
from multimodal_ecommerce.grounded_segmentation import digest, gt_arrays, load_prediction, mapped_row, verify_input
from multimodal_ecommerce.segmentation import sha256_file


def compact_row(row, base, candidate, probabilities):
    verify_input(row)
    record, additions = compact_with_delta(row["image_id"], base, candidate, gt_arrays(mapped_row(row)))
    indices = np.flatnonzero(candidate["is_supplement"])
    if list(indices) != [a["instance"] for a in additions]:
        raise ValueError("Fixed supplement IDs differ from evaluator matches")
    probabilities = np.asarray(probabilities, dtype=float).reshape((-1, 2))
    if probabilities.shape[0] != len(indices) or np.any(~np.isfinite(probabilities)):
        raise ValueError("Expected two frozen verifier scores per supplement")
    record.update(supplement_indices=indices.tolist(), probabilities=probabilities.tolist(),
                  additions=additions)
    return record


def linked_probabilities(candidate, candidate_ids, fusion_features, context, models):
    """Fetch the two verifier scores for emitted supplements in saved row order."""
    is_supplement = candidate["is_supplement"]
    if not np.any(is_supplement):
        return np.empty((0, 2))
    links = candidate["linked_baseline_indices"][is_supplement]
    lookup = {idx: i for i, idx in enumerate(candidate_ids)}
    ids = [lookup[link] for link in links]
    return np.column_stack((models[0].predict_proba(fusion_features[ids]),
                            models[1].predict_proba(context[ids])))


def development_rows(study):
    reference = study.reference
    config = study.config
    protocol = read(reference.root / "protocol.json")
    identity_a, identity_b = [v["protocol"] for v in protocol["models"]]
    fixed, dress = heads(study.upstream)
    models = load_dual_heads(reference)
    for row in study.rows["development"]:
        raw, geometry = study.prior_raw("development", "v4", row)
        base = study.score(raw, geometry, fixed, dress)
        ids = local_candidate_indices(raw)
        fused, context = None, None
        if len(ids):
            fused = _load_view(Path(config["fusion_study"]), identity_a, row, ids)
            context = _load_view(Path(config["fg_study"]), identity_b, row, ids)
            if not np.array_equal(fused[:, :36], geometry[ids]):
                raise ValueError("Frozen verifier geometry cache differs from development input")
        visual = fused[:, 36:] if fused is not None else None
        dual = combine_dual(base, raw, geometry, ids, visual, context, *models, dress, config)
        candidate = filter_local(base, dual, raw, ids, visual)
        probabilities = linked_probabilities(candidate, ids, fused, context, models)
        yield compact_row(row, base, candidate, probabilities)


def historical_rows(study, split):
    """Use sealed shapes, running visual encoders only where a supplement survived."""
    root = study.root / "fresh" / split
    cfg = study.config
    models = load_dual_heads(study.reference)
    encoders = None
    reports = study.root / "evaluation" / split
    seal = read(reports / "seal.json")
    for name, checksum in seal["files"].items():
        if sha256_file(reports / name) != checksum:
            raise ValueError("Historical evaluation file changed: " + name)
    receipts = []
    for row in study.rows[split]:
        stem = root / row["image_id"].replace("/", "_")
        receipt_path = stem.with_suffix(".json")
        receipt = read(receipt_path)
        receipts.append([row["image_id"], sha256_file(receipt_path)])
        if (receipt["image_id"] != row["image_id"] or receipt["image_sha256"] != row["image_sha256"]
                or receipt["inference_gt_used"] or receipt["historical_prediction_reused"]):
            raise ValueError("Historical prediction receipt differs from frozen input")
        actual = {}
        for name in ("v4", "candidate"):
            file = stem.with_suffix(f".{name}.npz")
            if sha256_file(file) != receipt["predictions"][name]:
                raise ValueError("Historical prediction payload changed")
            actual[name] = load_prediction(file)
        base, candidate = actual["v4"], actual["candidate"]
        probabilities = np.empty((0, 2))
        if np.any(candidate["is_supplement"]):
            if encoders is None:
                encoders = (
                    FrozenCropEncoder(cfg["visual_checkpoint"], backend=cfg["visual_backend"]),
                    FrozenCropEncoder(cfg["second_visual_checkpoint"], backend=cfg["second_visual_backend"]),
                )
            raw = dict(base, scores=base["original_detection_scores"])
            ids = local_candidate_indices(raw)
            geometry = extract_features(row["image_path"], raw)
            with Image.open(row["image_path"]) as image:
                visual, fg = [enc.encode(image, raw["masks"][ids], raw["boxes"][ids]) for enc in encoders]
            for name, features in (("openclip", visual), ("fgclip2", fg)):
                if (hashlib.sha256(features.tobytes(order="C")).hexdigest()
                        != receipt["visual_calls"][name]["features_sha256"]):
                    raise ValueError("Replayed verifier features differ from the sealed run: " + row["image_id"])
            fused = np.concatenate((geometry[ids], visual), axis=1)
            probabilities = linked_probabilities(candidate, ids, fused, fg, models)
        yield compact_row(row, base, candidate, probabilities)
    if digest(receipts) != read(reports / "run_receipt.json")["per_image_receipts_digest"]:
        raise ValueError("Historical prediction receipts no longer match the sealed run")


def quality_targets(record):
    """Fraction of mask IoU thresholds survived by the unchanged score order."""
    labels = np.asarray(record["labels"])
    gt = np.asarray(record["gt_labels"])
    ious = np.asarray(record["mask_ious"], dtype=float).reshape((len(labels), len(gt)))
    scores = np.asarray(record["scores"], dtype=float)
    dress = np.flatnonzero(labels == 3)
    order = dress[np.argsort(-scores[dress], kind="stable")]
    targets = np.zeros(len(labels), dtype=float)
    gt_dresses = np.flatnonzero(gt == 3).tolist()
    for cutoff in np.linspace(.5, .95, 10):
        unmatched = gt_dresses.copy()
        for j in order:
            if not unmatched:
                break
            target = max(unmatched, key=lambda k: ious[j, k])
            if ious[j, target] >= cutoff:
                targets[j] += .1
                unmatched.remove(target)
    return np.minimum(targets, 1.)


def score_inputs(record):
    indices = np.asarray(record["supplement_indices"], dtype=int)
    return np.asarray(record["scores"], dtype=float)[indices], np.asarray(record["probabilities"]).reshape((-1, 2))


def calibration_inputs(rows):
    natives, native_targets = [], []
    supplements, probabilities, supplement_targets = [], [], []
    for row in rows:
        scores = np.asarray(row["scores"])
        target = quality_targets(row)
        indices = np.asarray(row["supplement_indices"], dtype=int)
        native = np.asarray(row["labels"]) == 3
        native[indices] = False
        natives.extend(scores[native])
        native_targets.extend(target[native])
        supplements.extend(scores[indices])
        probabilities.extend(row["probabilities"])
        supplement_targets.extend(target[indices])
    return natives, native_targets, supplements, np.asarray(probabilities).reshape((-1, 2)), supplement_targets
