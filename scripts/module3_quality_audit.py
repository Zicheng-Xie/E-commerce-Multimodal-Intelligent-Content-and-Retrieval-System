"""Audit existing detection and native SAM scores without trying new rankings."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from multimodal_ecommerce.grounded_segmentation import dump
from multimodal_ecommerce.segmentation import sha256_file


def _ranks(values: np.ndarray) -> np.ndarray:
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    centers = np.cumsum(counts) - (counts - 1) / 2
    return centers[inverse]


def _correlation(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(_ranks(a), _ranks(b))[0, 1])


def main() -> None:
    """Join verified compact overlaps to native score arrays and report correlations."""
    root = Path("artifacts/module3_class_regression_v1")
    folder = Path("artifacts/module3_grounded_v1/grounded_formal/predictions")
    hashes = json.loads((root / "grounded_prediction_hashes.json").read_text())
    values: dict[int, list] = {c: [] for c in (1, 2, 3)}
    for path in sorted((root / "overlaps/grounded").glob("*.json")):
        row = json.loads(path.read_text())["data"]
        prediction = folder / (row["image_id"].replace("/", "_") + ".npz")
        if sha256_file(prediction) != hashes[row["image_id"]]:
            raise ValueError("Original prediction changed during quality audit")
        with np.load(prediction, allow_pickle=False) as saved:
            quality = saved["sam_quality"]
            if not np.array_equal(saved["labels"], row["labels"]) or not np.array_equal(
                saved["scores"], row["scores"]
            ):
                raise ValueError("Compact prediction differs")
        if len(quality) != len(row["labels"]) or not np.isfinite(quality).all():
            raise ValueError("Invalid native quality array")
        gt = np.array(row["gt_labels"])
        overlaps = np.array(row["mask_ious"]).reshape(len(quality), len(gt))
        for j, category in enumerate(row["labels"]):
            iou = max(overlaps[j, gt == category], default=0.0)
            values[category].append([row["scores"][j], float(quality[j]), float(iou)])
    result = {}
    for category, rows in values.items():
        a = np.asarray(rows)
        result[str(category)] = dict(
            predictions=len(rows),
            detection_score_spearman_with_same_class_mask_iou=_correlation(
                a[:, 0], a[:, 2]
            ),
            native_quality_spearman_with_same_class_mask_iou=_correlation(
                a[:, 1], a[:, 2]
            ),
            native_quality_min=float(a[:, 1].min()),
            native_quality_max=float(a[:, 1].max()),
            native_quality_outside_probability_range=int(
                ((a[:, 1] < 0) | (a[:, 1] > 1)).sum()
            ),
        )
    dump(
        root / "quality_audit.json",
        dict(
            status="completed",
            purpose="descriptive_score_audit_no_candidate_selection",
            source_sha256=sha256_file(Path(__file__)),
            prediction_hash_list_sha256=sha256_file(
                root / "grounded_prediction_hashes.json"
            ),
            images=len(hashes),
            per_class=result,
            notes="Spearman uses average ranks for ties; descriptive prediction-level association, not causal evidence or statistical significance. Native quality is not assumed to be a calibrated probability. No scores, geometry, labels or original predictions changed.",
        ),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
