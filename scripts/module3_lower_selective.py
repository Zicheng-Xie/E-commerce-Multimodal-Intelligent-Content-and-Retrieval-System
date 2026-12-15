"""Frozen B0/B1/B2 study: start by measuring the available boundary-edit opportunity."""

from pathlib import Path
import argparse
import time

import numpy as np

from module3_class_regression import _mask_overlaps
from module3_joint_data import load_cache
from module3_semantic_v3_data import Data
from module3_upper_lower import scored_rows
from module3_upper_lower_refinement import statistics
from multimodal_ecommerce.dress_class_edges import boundary_f1
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_segmentation import digest, gt_arrays, mapped_row
from multimodal_ecommerce.joint_storage import StorageGuard
from multimodal_ecommerce.lower_selective_refinement import (
    apply_lower,
    boundary_mask,
    pair_features,
)
from multimodal_ecommerce.module3_upper_lower_release import load_release
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file

CONFIG = Path("configs/module3_lower_selective_refinement_v1.json")
CORE = Path("src/multimodal_ecommerce/lower_selective_refinement.py")


def freeze(path, value, guard):
    if path.exists():
        if read(path) != value:
            raise ValueError("The frozen selective protocol changed")
    else:
        guard.atomic_json(path, value)


def prepare():
    cfg = read(CONFIG)
    root = Path(cfg["output_root"])
    g = StorageGuard(root / "storage")
    release = load_release(Path(cfg["baseline_release"]))
    if (
        cfg["categories"] != [2]
        or cfg["protected_categories"] != [1, 3]
        or release["selected_candidate"] != "U2"
    ):
        raise ValueError("U2 class isolation is required")
    pilot = Path(cfg["source_pilot"])
    old = read(pilot / "protocol.json")
    sources = [
        CONFIG,
        CORE,
        Path(__file__),
        pilot / "protocol.json",
        pilot / "pilot_report.json",
        Path(cfg["baseline_release"]),
        Path("scripts/module3_upper_lower_refinement.py"),
        Path("src/multimodal_ecommerce/dress_class_edges.py"),
        Path("scripts/module3_class_regression.py"),
        Path("src/multimodal_ecommerce/regression_metrics.py"),
    ]
    protocol = dict(
        config=cfg,
        files={str(p): sha256_file(p) for p in sources},
        baseline_release_sha256=sha256_file(Path(cfg["baseline_release"])),
        previous_pilot_protocol_id=digest(old),
        subsets=old["subsets"],
        old_C_execution=old["source_C_execution"],
        official_test_used=False,
        baseline_U2_protocol_id=digest(
            read(Path(cfg["baseline_study"]) / "protocol.json")
        ),
        automatic_adoption=False,
        pilot_model_calls=0,
        oracle="GT-assisted opportunity diagnostic only; forbidden in prediction and reported model performance",
    )
    freeze(root / "protocol.json", protocol, g)
    return root, cfg, protocol, g


def candidate_labels(raw, candidate, ids, gt):
    gtlabels, gtmasks, _ = gt
    own = np.flatnonzero(gtlabels == 2)
    a = _mask_overlaps(raw["masks"][ids], gtmasks)
    b = _mask_overlaps(candidate["masks"][ids], gtmasks)
    tolerance = max(1, round(0.002 * np.hypot(*gtmasks.shape[1:])))
    gains = []
    harm = []
    events = []
    for p, idx in enumerate(ids):
        if not len(own):
            gains.append(False)
            harm.append(False)
            events.append(dict(target=None))
            continue
        j = int(own[np.argmax(a[p, own])])
        bf0 = boundary_f1(raw["masks"][idx], gtmasks[j], tolerance)
        bf1 = boundary_f1(candidate["masks"][idx], gtmasks[j], tolerance)
        delta = float(b[p, j] - a[p, j])
        db = bf1 - bf0
        gain = delta >= 0.005 and db >= 0
        bad = delta < 0 or db < 0
        gains.append(gain)
        harm.append(bad)
        events.append(
            dict(
                target=j,
                iou_R0=float(a[p, j]),
                iou_B1=float(b[p, j]),
                boundary_R0=bf0,
                boundary_B1=bf1,
                delta_iou=delta,
                delta_boundary=db,
            )
        )
    return np.asarray(gains, bool), np.asarray(harm, bool), events


def pilot():
    root, cfg, protocol, g = prepare()
    data = Data()
    summaries = {}
    started = time.perf_counter()
    try:
        for role, selected in protocol["subsets"].items():
            rows = {r["image_id"]: r for r in data.rows(role)}
            records = {r["image_id"]: r for r in data.records(role)}
            reports = []
            for chosen in selected:
                image_id = chosen["image_id"]
                record = records[image_id]
                row = rows[image_id]
                if sha256_file(Path(row["image_path"])) != row["image_sha256"]:
                    raise ValueError("Image changed")
                source = (
                    Path(cfg["source_pilot"])
                    / "predictions"
                    / role
                    / image_id.replace("/", "_")
                )
                source_marker = read(source.with_suffix(".json"))
                if (
                    source_marker["identity"]["protocol_id"]
                    != protocol["previous_pilot_protocol_id"]
                ):
                    raise ValueError("Original pilot protocol changed")
                if (
                    sha256_file(source.with_suffix(".npz"))
                    != source_marker["npz_sha256"]
                ):
                    raise ValueError("Original real R1 mask changed")
                cache, _ = load_cache(
                    Path(cfg["source_study"]),
                    "C",
                    role,
                    record,
                    protocol["old_C_execution"],
                )
                g0 = cache["branches"] == "G0"
                if not np.array_equal(
                    cache["ids"][g0], np.arange(record["native_count"])
                ):
                    raise ValueError("Missing native G0 mask")
                raw = dict(
                    labels=np.asarray(record["labels"]),
                    masks=cache["masks"][g0],
                    boxes=cache["boxes"][g0],
                    scores=np.asarray(record["native_scores"]),
                )
                ids = np.flatnonzero(raw["labels"] == 2)
                with np.load(source.with_suffix(".npz"), allow_pickle=False) as z:
                    shape = tuple(z["mask_shape"])
                    refined = np.unpackbits(
                        z["mask_bits"], axis=-1, count=shape[-1]
                    ).astype(bool)
                candidates = []
                band = []
                for idx in ids:
                    m, receipt = boundary_mask(raw["masks"][idx], refined[idx])
                    candidates.append(m)
                    band.append(receipt)
                masks = np.asarray(candidates, bool).reshape(
                    len(ids), *raw["masks"].shape[1:]
                )
                output = apply_lower(raw, ids, masks)
                gt = gt_arrays(mapped_row(row))
                before, i0 = statistics(raw, gt)
                after, i1 = statistics(output, gt)
                y, harm, events = candidate_labels(raw, output, ids, gt)
                oracle = apply_lower(raw, ids, masks, y)
                oracle_stat, oracle_iou = statistics(oracle, gt)
                prefix = root / "pilot" / role / image_id.replace("/", "_")
                g.atomic_npz(
                    prefix.with_suffix(".npz"),
                    ids=ids,
                    labels=raw["labels"],
                    masks=np.packbits(masks, axis=-1),
                    mask_shape=np.asarray(masks.shape),
                    R0=i0,
                    B1=i1,
                    oracle=oracle_iou,
                    y=y,
                    harm=harm,
                    features=pair_features(raw["masks"][ids], masks),
                )
                receipt = dict(
                    image_id=image_id,
                    group=chosen["group"],
                    role=role,
                    protocol_id=digest(protocol),
                    npz_sha256=sha256_file(prefix.with_suffix(".npz")),
                    source_R1_sha256=source_marker["npz_sha256"],
                    R0=before,
                    B1=after,
                    oracle=oracle_stat,
                    events=events,
                    bottom_candidates=len(ids),
                    positive=int(y.sum()),
                    harmful=int(harm.sum()),
                    changed=sum(r["changed_pixels"] > 0 for r in band),
                    band=band,
                    protected_masks_scores_boxes_labels_exact=True,
                    real_model_calls=0,
                )
                g.atomic_json(prefix.with_suffix(".json"), receipt)
                reports.append(receipt)
            summaries[role] = reports
        result = pilot_report(root, cfg, protocol, g, summaries)
        result["seconds"] = time.perf_counter() - started
        g.atomic_json(root / "pilot_report.json", result)
        g.atomic_json(
            root / "progress.json",
            dict(
                stage="pilot_complete",
                images=96,
                opportunity_passed=result["opportunity_gate"]["passed"],
                mainline_changed=False,
                free_bytes=g.free(),
            ),
        )
        print(
            "BOUNDARY_PILOT",
            result["opportunity_gate"],
            result["development_geometry"],
            flush=True,
        )
        return result
    finally:
        data.close()


def pilot_report(root, cfg, protocol, g, summaries):
    baseline_protocol = read(Path(cfg["baseline_study"]) / "protocol.json")
    baseline = scored_rows(
        Path(cfg["baseline_study"]),
        baseline_protocol["config"],
        baseline_protocol,
        "development",
        "U2",
        42,
        {"1": 0.75, "2": 0.5},
    )
    selected = {r["image_id"]: r for r in summaries["development"]}
    curves = {}
    geometry = {}
    for branch in ("R0", "B1", "oracle"):
        rows = []
        for r in baseline:
            if r["image_id"] not in selected:
                continue
            value = dict(r)
            matrix = np.asarray(r["mask_ious"], float)
            with np.load(
                root / "pilot/development" / (r["image_id"].replace("/", "_") + ".npz")
            ) as z:
                matrix[z["ids"]] = z[branch][z["ids"]]
            value["mask_ious"] = matrix.tolist()
            rows.append(value)
        curves[branch] = evaluate_curves(rows, "mask_ious")
        values = [v for row in summaries["development"] for v in row[branch]["2"]]
        geometry[branch] = {
            k: float(np.mean([v[k] for v in values]))
            for k in ("best_mask_iou", "dice", "boundary_f1")
        }
    for branch in ("B1", "oracle"):
        if any(
            curves[branch]["per_class"][c] != curves["R0"]["per_class"][c]
            for c in ("1", "3")
        ):
            raise AssertionError("Protected complete curves changed")
    delta = {
        k: curves["oracle"]["per_class"]["2"][k] - curves["R0"]["per_class"]["2"][k]
        for k in ("ap", "ap50", "ap75")
    }
    positives = sum(r["positive"] for r in summaries["train"])
    gate = dict(
        passed=positives >= 5 and min(delta.values()) >= 0 and max(delta.values()) > 0,
        train_positive_candidates=positives,
        oracle_development_delta=delta,
        oracle_is_not_prediction=True,
        large_scale_started=False,
    )
    return dict(
        images=96,
        train_images=64,
        development_images=32,
        candidates={
            role: sum(r["bottom_candidates"] for r in rows)
            for role, rows in summaries.items()
        },
        positives={
            role: sum(r["positive"] for r in rows) for role, rows in summaries.items()
        },
        development_curves=curves,
        development_geometry=geometry,
        opportunity_gate=gate,
        protected_upper_and_dress_exact=True,
        model_calls=0,
        source="verified_96_image_real_R1_cache",
        baseline_U2_unchanged=True,
        protocol_id=digest(protocol),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare", "pilot"])
    args = p.parse_args()
    prepare() if args.command == "prepare" else pilot()
