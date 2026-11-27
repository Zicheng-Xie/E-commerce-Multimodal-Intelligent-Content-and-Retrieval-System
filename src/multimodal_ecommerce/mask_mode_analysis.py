"""Independent nine-metric evaluation, paired bootstrap and deterministic cases."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from multimodal_ecommerce.grounded_scoring_report import _draw
from multimodal_ecommerce.grounded_segmentation import (
    digest,
    dump,
    gt_arrays,
    iter_rows,
    load_prediction,
    mapped_row,
)
from multimodal_ecommerce.instance_accumulator import InstanceAccumulator
from multimodal_ecommerce.mask_mode import nine_gate
from multimodal_ecommerce.mask_mode_pairs import _same_detection
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file


def paired_bootstrap(before: list, after: list, settings: dict) -> dict:
    """Report paired image-resampling intervals without using them for tuning.

    Args:
        before: Baseline compact per-image overlaps in fixed image-ID order.
        after: Candidate overlaps with the same image IDs.
        settings: Fixed repetitions and random seed.

    Returns:
        Percentile intervals, valid replicate counts and descriptive stability flags.
    """
    if not before or [r["image_id"] for r in before] != [r["image_id"] for r in after]:
        raise ValueError("Paired bootstrap requires identical ordered image lists")
    rng = np.random.default_rng(settings["bootstrap_seed"])
    values: dict[str, list] = {
        f"{c}_{m}": [] for c in ("1", "2", "3") for m in ("ap", "ap50", "ap75")
    }
    for iteration in range(settings["bootstrap_repetitions"]):
        indices = sorted(rng.integers(0, len(before), len(before)).tolist())
        b, a = [
            evaluate_curves([rows[i] for i in indices], "mask_ious")
            for rows in (before, after)
        ]
        for key in values:
            category, metric = key.split("_")
            bv, av = b["per_class"][category][metric], a["per_class"][category][metric]
            if bv is not None and av is not None:
                values[key].append(av - bv)
        if (iteration + 1) % 20 == 0:
            print(
                "BOOTSTRAP",
                iteration + 1,
                "/",
                settings["bootstrap_repetitions"],
                flush=True,
            )
    result = {}
    for key, replicates in values.items():
        limits = (
            np.quantile(replicates, [0.025, 0.975]).tolist()
            if replicates
            else [None, None]
        )
        result[key] = dict(
            valid_replicates=len(replicates),
            interval95=limits,
            lower_bound_positive=bool(
                replicates and limits[0] is not None and limits[0] > 0
            ),
        )
    return dict(
        seed=settings["bootstrap_seed"],
        repetitions=settings["bootstrap_repetitions"],
        unit="paired image bootstrap; original image order preserves score ties",
        intervals=result,
        used_for_candidate_selection=False,
    )


def _compact(manifest: Path, folder: Path) -> list:
    from module3_grounded import bbox_overlaps

    output = []
    for row in sorted(iter_rows(manifest), key=lambda r: r["image_id"]):
        pred = load_prediction(
            folder / "predictions" / (row["image_id"].replace("/", "_") + ".npz")
        )
        labels, masks, boxes = gt_arrays(mapped_row(row))
        acc = InstanceAccumulator()
        acc.update(
            dict(
                gt_labels=labels,
                gt_masks=masks,
                labels=pred["labels"],
                masks=pred["masks"],
                scores=pred["scores"],
            )
        )
        output.append(
            dict(
                image_id=row["image_id"],
                gt_labels=labels.tolist(),
                labels=pred["labels"].tolist(),
                scores=pred["scores"].tolist(),
                mask_ious=acc.images[0]["overlaps"].tolist(),
                box_ious=bbox_overlaps(pred["boxes"], boxes).tolist(),
            )
        )
    return output


def _cases(
    root: Path, stage: str, manifest: Path, folders: dict, compact: dict
) -> None:
    from module3_grounded import same_class_matches

    selected: dict[str, list] = {
        f"{c}_{direction}": []
        for c in (1, 2, 3)
        for direction in ("improved", "regressed")
    }
    rows = {r["image_id"]: r for r in iter_rows(manifest)}
    for b, a in zip(compact["B0"], compact["H1"]):
        matches = []
        for record in (b, a):
            matches.append(
                same_class_matches(
                    dict(
                        gt_labels=np.asarray(record["gt_labels"]),
                        labels=np.asarray(record["labels"]),
                        scores=np.asarray(record["scores"]),
                        overlaps=np.asarray(record["mask_ious"]).reshape(
                            len(record["labels"]), len(record["gt_labels"])
                        ),
                    )
                )
            )
        labels = np.asarray(b["gt_labels"])
        for c in (1, 2, 3):
            if not np.any(labels == c):
                continue
            delta = float((matches[1][labels == c] - matches[0][labels == c]).mean())
            key = (
                f"{c}_improved"
                if delta > 0
                else f"{c}_regressed" if delta < 0 else None
            )
            if key and len(selected[key]) < 3:
                selected[key].append(b["image_id"])
    folder = root / stage / "cases"
    folder.mkdir(exist_ok=True)
    for image_id in sorted({v for values in selected.values() for v in values}):
        stem = image_id.replace("/", "_")
        preds = [
            (
                c + (" SAM+HQ" if c == "B0" else " HQ-only"),
                load_prediction(path / "predictions" / (stem + ".npz")),
            )
            for c, path in folders.items()
        ]
        _draw(rows[image_id], preds, folder / (stem + ".png"))
    dump(folder / "selection.json", selected)
    lines = [
        '<!doctype html><meta charset="utf-8"><title>Mask mode cases</title><h1>Fixed-ID improved and regressed masks</h1>'
    ]
    for key, ids in selected.items():
        lines.append(f"<h2>{key}: {len(ids)}</h2>")
        for image_id in ids:
            lines.append(
                f'<p>{image_id}</p><img style="max-width:100%" src="{image_id.replace("/", "_")}.png">'
            )
    (folder / "cases.html").write_text("\n".join(lines), encoding="utf-8")


def assess_stage(root: Path, spec: dict, stage: str, baseline: Path) -> dict:
    """Evaluate paired masks, reject geometry drift and save the fixed gate.

    Args:
        root: Experiment artifact directory.
        spec: Frozen experiment settings.
        stage: Quick or development stage.
        baseline: Historical quick predictions or new development baseline.

    Returns:
        Raw nine-metric decision, with confirmation still deferred.
    """
    from module3_grounded_prompt import evaluate_cached

    manifest = root / "subsets" / (stage + ".jsonl")
    folders = dict(B0=baseline, H1=root / stage / "H1")
    for row in iter_rows(manifest):
        stem = row["image_id"].replace("/", "_") + ".npz"
        b, a = [load_prediction(p / "predictions" / stem) for p in folders.values()]
        _same_detection(b, a)
        if a.get("mask_mode_code", np.array(-1)).item() != 1:
            raise ValueError("HQ-only mode receipt missing")
    compact, curves, traditional = {}, {}, {}
    for candidate, folder in folders.items():
        traditional[candidate] = evaluate_cached(
            manifest, folder, root / stage / (candidate + "_evaluation")
        )
        compact[candidate] = _compact(manifest, folder)
        curves[candidate] = {
            g: evaluate_curves(compact[candidate], g) for g in ("mask_ious", "box_ious")
        }
        for c in ("1", "2", "3"):
            for metric in ("ap", "ap50"):
                if (
                    abs(
                        curves[candidate]["mask_ious"]["per_class"][c][metric]
                        - traditional[candidate]["per_class"][c][metric]
                    )
                    > 1e-12
                ):
                    raise ValueError("Detailed AP differs from the project evaluator")
    if curves["B0"]["box_ious"] != curves["H1"]["box_ious"]:
        raise ValueError("Box metrics changed between mask modes")
    decision = nine_gate(
        curves["B0"]["mask_ious"],
        curves["H1"]["mask_ious"],
        spec["config"]["minimum_mean_ap_gain"],
    )
    dump(root / stage / "curves.json", curves)
    dump(root / stage / "compact.json", compact)
    dump(root / stage / "decision.json", decision)
    champions = {}
    for key, delta in decision["deltas"].items():
        category, metric = key.split("_")
        winner = "H1" if delta > 0 else "B0"
        champions[key] = dict(
            candidate=winner,
            delta=delta,
            value=curves[winner]["mask_ious"]["per_class"][category][metric],
            baseline_value=curves["B0"]["mask_ious"]["per_class"][category][metric],
            metric=key,
            stage=stage,
            manifest_sha256=sha256_file(manifest),
            study_sha256=digest(spec),
            whole_model_result=False,
        )
    dump(root / stage / "metric_champions.json", champions)
    _cases(root, stage, manifest, folders, compact)
    if stage == "development":
        dump(
            root / stage / "bootstrap.json",
            paired_bootstrap(compact["B0"], compact["H1"], spec["config"]),
        )
    folder = root / stage
    dump(
        folder / "seal.json",
        dict(
            study_sha256=digest(spec),
            files={
                str(p.relative_to(folder)): sha256_file(p)
                for p in sorted(folder.rglob("*"))
                if p.is_file() and p != folder / "seal.json"
            },
        ),
    )
    print("DECISION", stage, json.dumps(decision), flush=True)
    return decision
