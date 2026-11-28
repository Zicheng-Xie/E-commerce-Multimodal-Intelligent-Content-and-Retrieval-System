"""Read-only 5000-image regression diagnosis; no model or training entry point."""

from __future__ import annotations

import argparse
import inspect
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from module3_grounded import bbox_overlaps
from module3_grounded_prompt import exclusive
from multimodal_ecommerce.grounded_diagnostics import require_end_to_end
from multimodal_ecommerce.grounded_segmentation import (
    digest,
    dump,
    gt_arrays,
    iter_rows,
    load_prediction,
    mapped_row,
    resume_record,
    verify_input,
)
from multimodal_ecommerce.regression_metrics import evaluate_curves, prediction_errors
from multimodal_ecommerce.segmentation import sha256_file

ROOT = Path("artifacts/module3_class_regression_v1")
MANIFEST = Path("data/module3_grounded_official_v1/formal.jsonl")
MODELS = {
    "legacy": Path("artifacts/module3_grounded_v1/legacy_formal"),
    "grounded": Path("artifacts/module3_grounded_v1/grounded_formal"),
}


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _mask_overlaps(predicted: np.ndarray, targets: np.ndarray) -> np.ndarray:
    table = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    p = np.packbits(
        predicted.reshape(len(predicted), int(np.prod(predicted.shape[1:]))), axis=1
    )
    g = np.packbits(
        targets.reshape(len(targets), int(np.prod(targets.shape[1:]))), axis=1
    )
    pa = predicted.sum(axis=(1, 2))
    ga = targets.sum(axis=(1, 2))
    result = np.zeros((len(predicted), len(targets)), float)
    for j in range(len(predicted)):
        for k in range(len(targets)):
            intersection = int(table[np.bitwise_and(p[j], g[k])].sum())
            union = int(pa[j]) + int(ga[k]) - intersection
            result[j, k] = intersection / union if union else 0.0
    return result


def _groups(row: dict) -> list[str]:
    keys = ["single_target" if len(row["objects"]) == 1 else "multiple_targets"]
    for name in ("occlusion", "viewpoint", "scale", "zoom_in"):
        keys += [
            f"{name}:{v}" for v in sorted({str(o.get(name)) for o in row["objects"]})
        ]
    ratios = [
        o["bbox"][2] * o["bbox"][3] / (row["width"] * row["height"])
        for o in row["objects"]
    ]
    if any(v < 0.1 for v in ratios):
        keys.append("small_bbox_ratio_present")
    if any(v >= 0.5 for v in ratios):
        keys.append("large_bbox_ratio_present")
    return keys


def _prepare(root: Path) -> tuple[dict, list]:
    rows = sorted(iter_rows(MANIFEST), key=lambda r: r["image_id"])
    if len(rows) != 5000 or len({r["image_id"] for r in rows}) != 5000:
        raise ValueError("Expected the unchanged historical 5000-image list")
    if any(r["split"] != "validation" for r in rows):
        raise ValueError("Only official validation images are allowed")
    files = [MANIFEST, Path(__file__), Path(inspect.getfile(evaluate_curves))]
    files += [Path("scripts/module3_regression_report.py")]
    files += [
        Path("src/multimodal_ecommerce") / n
        for n in (
            "grounded_segmentation.py",
            "grounded_diagnostics.py",
            "segmentation.py",
        )
    ]
    files += [
        Path("scripts/module3_grounded.py"),
        Path("scripts/module3_grounded_prompt.py"),
    ]
    for name, folder in MODELS.items():
        prediction_protocol = _read(folder / "protocol.json")
        require_end_to_end(prediction_protocol)
        if prediction_protocol["identity"]["subset_sha256"] != sha256_file(MANIFEST):
            raise ValueError("Prediction list mismatch")
        if (
            digest(prediction_protocol["identity"])
            != prediction_protocol["identity_sha256"]
        ):
            raise ValueError("Prediction protocol corrupted")
        summary = _read(folder / "run_summary.json")
        if (
            summary["status"] != "completed"
            or summary["requested_images"] != 5000
            or summary["processed_images"] != 5000
        ):
            raise ValueError("Historical predictions are incomplete")
        files += [folder / "protocol.json", folder / "run_summary.json"]
        files += [Path(f"artifacts/module3_grounded_v1/{name}_evaluation/metrics.json")]
    protocol = dict(
        purpose="cached_regression_diagnosis",
        files={str(p): sha256_file(p) for p in files},
        models={n: str(p) for n, p in MODELS.items()},
        images=5000,
        confirmation_images=0,
        model_inference_images=0,
        training_performed=False,
        test_used=False,
        auxiliary_variants=["label_oracle", "rank_oracle", "duplicate_oracle"],
        classification_oracle="nearest mask IoU >= .5 assigns its GT class; other labels unchanged",
        ranking_oracle="same-class max mask IoU, original score breaks ties; geometry and class fixed",
        duplicate_oracle="remove class-aware .5 duplicate after original-score greedy matching; other FP remain",
        limitations="Auxiliary variants are separate non-additive diagnostics, not complete TIDE or achievable model results.",
        group_rule="image contains attribute value; entire image retained; groups overlap",
    )
    root.mkdir(parents=True, exist_ok=True)
    path = root / "protocol.json"
    if path.exists() and _read(path) != protocol:
        raise ValueError("Frozen diagnostic dependencies changed")
    if not path.exists():
        dump(path, protocol)
        for p in files:
            if p.suffix == ".py":
                target = root / "source" / p
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(p.read_bytes())
    return protocol, rows


def _collect(root: Path, protocol: dict, rows: list, name: str) -> list:
    folder = MODELS[name]
    identity = _read(folder / "protocol.json")["identity_sha256"]
    key = digest(protocol)
    values = []
    hashes = {}
    for index, row in enumerate(rows):
        verify_input(row)
        receipt = resume_record(folder / "predictions", row, identity)
        if receipt is None:
            raise ValueError("Missing historical prediction")
        stem = row["image_id"].replace("/", "_")
        target = root / "overlaps" / name / (stem + ".json")
        source_sha = receipt["prediction_sha256"]
        if target.exists():
            value = _read(target)
            if (
                value["identity_sha256"] != key
                or value["prediction_sha256"] != source_sha
            ):
                raise ValueError("Overlap identity mismatch")
            if value["content_sha256"] != digest(value["data"]):
                raise ValueError("Overlap content corrupted")
            data = value["data"]
        else:
            pred = load_prediction(folder / "predictions" / (stem + ".npz"))
            labels, masks, boxes = gt_arrays(mapped_row(row))
            data = dict(
                image_id=row["image_id"],
                gt_labels=labels.tolist(),
                labels=pred["labels"].tolist(),
                scores=pred["scores"].tolist(),
                mask_ious=_mask_overlaps(pred["masks"], masks).tolist(),
                box_ious=bbox_overlaps(pred["boxes"], boxes).tolist(),
                groups=_groups(row),
            )
            dump(
                target,
                dict(
                    identity_sha256=key,
                    prediction_sha256=source_sha,
                    data=data,
                    content_sha256=digest(data),
                ),
            )
        if data["image_id"] != row["image_id"]:
            raise ValueError("Overlap image mismatch")
        values.append(data)
        hashes[row["image_id"]] = source_sha
        if (index + 1) % 250 == 0:
            dump(
                root / "state.json",
                dict(
                    status="running",
                    stage="overlaps_" + name,
                    completed=index + 1,
                    requested=5000,
                ),
            )
            print("OVERLAPS", name, index + 1, "/ 5000", flush=True)
    dump(root / (name + "_prediction_hashes.json"), hashes)
    return values


def _analyze(root: Path, name: str, rows: list) -> dict:
    result = {
        geometry: evaluate_curves(rows, geometry)
        for geometry in ("mask_ious", "box_ious")
    }
    reference = _read(
        Path(f"artifacts/module3_grounded_v1/{name}_evaluation/metrics.json")
    )
    mask = result["mask_ious"]
    for c, actual in mask["per_class"].items():
        for key in ("ap", "ap50", "ground_truth"):
            if abs(actual[key] - reference["per_class"][c][key]) > 1e-12:
                raise ValueError(
                    "Historical AP replay differs: " + name + "/" + c + "/" + key
                )
    print("BASELINE_REPLAY_PASSED", name, mask["mean_ap"], mask["ap50"], flush=True)
    result["auxiliary"] = {
        v: evaluate_curves(rows, "mask_ious", v)
        for v in ("label_oracle", "rank_oracle", "duplicate_oracle")
    }
    result["prediction_errors"] = prediction_errors(rows)
    groups = defaultdict(list)
    for row in rows:
        for group in row["groups"]:
            groups[group].append(row)
    result["groups"] = {}
    for group, selected in groups.items():
        value = evaluate_curves(selected, "mask_ious")
        result["groups"][group] = dict(
            images=len(selected),
            per_class={
                c: {
                    k: m[k]
                    for k in ("ground_truth", "predictions", "ap", "ap50", "ap75")
                }
                for c, m in value["per_class"].items()
            },
        )
    dump(root / (name + "_analysis.json"), result)
    return result


def main() -> None:
    """Run resumable cache diagnosis and write independent reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.output
    started = time.time()
    with exclusive(root):
        protocol, rows = _prepare(root)
        try:
            results = {}
            for name in MODELS:
                compact = _collect(root, protocol, rows, name)
                dump(
                    root / "state.json", dict(status="running", stage="analyze_" + name)
                )
                results[name] = _analyze(root, name, compact)
            from module3_regression_report import write_report

            write_report(root, results)
            _prepare(root)
            dump(
                root / "state.json",
                dict(
                    status="completed",
                    images=5000,
                    model_inference_images=0,
                    confirmation_images=0,
                    seconds=time.time() - started,
                    test_used=False,
                    training_performed=False,
                ),
            )
        except Exception as exc:
            dump(
                root / "state.json",
                dict(status="failed", error=str(exc), error_type=type(exc).__name__),
            )
            raise


if __name__ == "__main__":
    main()
