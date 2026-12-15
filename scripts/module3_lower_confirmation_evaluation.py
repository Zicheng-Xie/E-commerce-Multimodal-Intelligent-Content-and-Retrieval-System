"""Train/calibrate one gain selector and evaluate fixed lower-only candidates."""

from pathlib import Path
import argparse
import time

import numpy as np

from module3_lower_selective import prepare, freeze
from module3_lower_selective_collect import collect, load_arrays, paths
from module3_upper_lower import scored_rows
from module3_lower_selective_pipeline import baseline
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.lower_gain_selector import fit, predict
from multimodal_ecommerce.lower_selective_refinement import acceptance
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file


def replace_lower_overlaps(row, ids, after):
    """Keep the prediction-by-GT axes even when either count is zero."""
    shape = (len(row["labels"]), len(row["gt_labels"]))
    matrix = np.asarray(row["mask_ious"], float).reshape(shape).copy()
    indices = np.asarray(ids, dtype=int)
    replacement = np.asarray(after, float).reshape(len(indices), shape[1])
    matrix[indices] = replacement
    return matrix


def evaluate(root, cfg, execution, g, role, variant, threshold=None, seed=42):
    import torch

    path_model = root / "models" / f"gain_{seed}.pt"
    identity = dict(
        execution_id=digest(execution),
        role=role,
        variant=variant,
        threshold=threshold,
        seed=seed,
        model_sha256=sha256_file(path_model) if variant == "B2" else None,
        evaluation_revision="empty_prediction_matrix_v1",
    )
    destination = (
        root / "evaluation" / f"{role}_{variant}_{seed}_{digest(identity)[:12]}.json"
    )
    if destination.exists():
        saved = read(destination)
        if saved["identity"] != identity:
            raise ValueError("Evaluation identity changed")
        return saved
    rows = baseline(cfg, role)
    original = evaluate_curves(rows, "mask_ious")
    model = (
        torch.load(path_model, map_location="cpu", weights_only=False)
        if variant == "B2"
        else None
    )
    geometry = {"R0": [], "candidate": []}
    counts = dict(modified=0, positive=0, harmful=0, images_modified=0)
    decisions = []
    for row in rows:
        path, marker = paths(root, role, row["image_id"])
        receipt = read(marker)
        if (
            receipt["identity"]["execution_id"] != digest(execution)
            or sha256_file(path) != receipt["sha256"]
        ):
            raise ValueError("Candidate cache changed")
        with np.load(path, allow_pickle=False) as z:
            ids = z["ids"]
            modified = z["changed"]
            probabilities = (
                predict(model, z["x"])
                if model is not None
                else np.ones(len(ids), np.float32)
            )
            chosen = (
                modified & (probabilities >= threshold)
                if threshold is not None
                else modified
            )
            if variant == "B0":
                chosen = np.zeros(len(ids), bool)
            before = z["R0"]
            after = np.where(chosen[:, None], z["B1"], before)
            bf0 = z["bf_R0"]
            bf1 = np.where(chosen[:, None], z["bf_B1"], bf0)
            for target in np.flatnonzero(z["gt_labels"] == 2):
                for name, matrix, bf in (
                    ("R0", before, bf0),
                    ("candidate", after, bf1),
                ):
                    if len(ids):
                        j = int(np.argmax(matrix[:, target]))
                        iou = float(matrix[j, target])
                        f1 = float(bf[j, target])
                    else:
                        iou = f1 = 0.0
                    geometry[name].append((iou, 2 * iou / (1 + iou), f1))
            matrix = replace_lower_overlaps(row, ids, after)
            row["mask_ious"] = matrix.tolist()
            counts["modified"] += int(chosen.sum())
            counts["images_modified"] += bool(chosen.any())
            counts["positive"] += int((chosen & z["y"]).sum())
            counts["harmful"] += int((chosen & z["harm"]).sum())
            decisions.append(
                dict(
                    image_id=row["image_id"],
                    indices=ids.tolist(),
                    accept=chosen.tolist(),
                    probabilities=probabilities.tolist(),
                    GT_used_for_acceptance=False,
                )
            )
    curves = evaluate_curves(rows, "mask_ious")
    geom = {
        k: dict(
            zip(
                ("best_mask_iou", "dice", "boundary_f1"),
                np.asarray(v, float).mean(0).tolist(),
                strict=True,
            )
        )
        for k, v in geometry.items()
    }
    verdict = acceptance(
        curves, original, geom["candidate"], geom["R0"], counts["modified"]
    )
    saved = dict(
        identity=identity,
        images=len(rows),
        curves=curves,
        baseline_curves=original,
        geometry=geom,
        counts=counts,
        harm_fraction=(
            counts["harmful"] / counts["modified"] if counts["modified"] else None
        ),
        verdict=verdict,
        upper_dress_all_fields_and_scores_protected=True,
        upstream_source="verified_frozen_U2_replay",
        new_foundation_calls_in_evaluation=0,
    )
    g.atomic_json(destination, saved)
    g.atomic_json(
        destination.with_name(destination.stem + "_decisions.json"),
        dict(identity=identity, decisions=decisions),
    )
    print(
        "SELECTIVE_METRICS", role, variant, threshold, seed, verdict, counts, flush=True
    )
    return saved
