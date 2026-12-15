"""A bounded R0/R1 geometry experiment before expanding the frozen U2 mainline."""

from pathlib import Path
import argparse
import hashlib
import resource
import time

import numpy as np
from PIL import Image, ImageDraw

from module3_class_regression import _mask_overlaps
from module3_joint_data import load_cache
from module3_semantic_v3_data import Data
from module3_upper_lower import scored_rows
from multimodal_ecommerce.dress_class_edges import boundary_f1
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_segmentation import digest, gt_arrays, mapped_row
from multimodal_ecommerce.joint_storage import StorageGuard, StorageReserveError
from multimodal_ecommerce.module3_upper_lower_release import load_release
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.upper_lower_refinement import (
    NativeUpperLowerRefiner,
    pilot_acceptance,
)

CONFIG = Path("configs/module3_upper_lower_refinement_v1.json")
SOURCES = [Path(__file__), Path("src/multimodal_ecommerce/upper_lower_refinement.py")]


def freeze(path, value, guard):
    if path.exists():
        if read(path) != value:
            raise ValueError("Frozen refinement protocol changed")
    else:
        guard.atomic_json(path, value)


def rank_key(row, config):
    return (
        hashlib.sha256(
            (config["pilot_hash_tag"] + ":" + row["image_id"]).encode()
        ).hexdigest(),
        row["image_id"],
    )


def hard_record(record):
    g = np.asarray(record["gt_labels"])
    labels = np.asarray(record["labels"])
    if not (g == 2).any():
        return None
    values = np.asarray(record["mask_ious"], float).reshape(len(labels), len(g))
    best = values[labels == 2][:, g == 2].max(axis=0, initial=0)
    return bool(((best >= 0.5) & (best < 0.75)).any())


def prepare():
    cfg = read(CONFIG)
    root = Path(cfg["output_root"])
    guard = StorageGuard(root / "storage")
    release = load_release(Path(cfg["baseline_release"]))
    if cfg["automatic_adoption"] or cfg["cuda_allowed"] or cfg["official_test_used"]:
        raise ValueError("Local independent experiment boundaries changed")
    old = read(Path(cfg["baseline_study"]) / "protocol.json")
    native = read(cfg["native_config"])
    files = {
        str(p): sha256_file(p)
        for p in [
            CONFIG,
            *SOURCES,
            Path(cfg["baseline_release"]),
            Path(cfg["native_config"]),
            Path("src/multimodal_ecommerce/dress_joint_refinement.py"),
            Path("src/multimodal_ecommerce/grounded_scoring.py"),
            Path("src/multimodal_ecommerce/dress_class_edges.py"),
            Path("src/multimodal_ecommerce/regression_metrics.py"),
            Path("scripts/module3_class_regression.py"),
            Path(native["sam_path"]) / "sam_hq_vit_b.pth",
        ]
    }
    data = Data()
    subsets = {}
    try:
        for role in ("train", "development"):
            records = list(data.records(role))
            hard = sorted(
                [r for r in records if hard_record(r) is True],
                key=lambda r: rank_key(r, cfg),
            )
            controls = sorted(
                [r for r in records if hard_record(r) is False],
                key=lambda r: rank_key(r, cfg),
            )
            n = (
                cfg["pilot_train_images"]
                if role == "train"
                else cfg["pilot_development_hard_images"]
            )
            m = 0 if role == "train" else cfg["pilot_development_control_images"]
            if len(hard) < n or len(controls) < m:
                raise ValueError("Not enough original cohort examples")
            selected = hard[:n] + controls[:m]
            subsets[role] = [
                dict(
                    image_id=r["image_id"],
                    image_sha256=r["image_sha256"],
                    group="hard" if hard_record(r) else "control",
                )
                for r in selected
            ]
            files[str(data.manifest(role))] = sha256_file(data.manifest(role))
            files[str(data.root / "catalog" / f"{role}.jsonl")] = sha256_file(
                data.root / "catalog" / f"{role}.jsonl"
            )
        protocol = dict(
            config=cfg,
            baseline_candidate=release["selected_candidate"],
            files=files,
            baseline_release_sha256=sha256_file(Path(cfg["baseline_release"])),
            original_U2_protocol_id=digest(old),
            source_C_execution=digest(
                read(Path(cfg["source_study"]) / "execution_identity.json")
            ),
            subsets=subsets,
            selection_uses_GT_for_offline_pilot_only=True,
            prediction_interface="image_path,prediction_only",
            official_test_used=False,
            historical_5000_1000_used_for_selection=False,
            baseline="adopted_U2",
            refiner="native_HQ_without_any_LoRA_original_box_single_iteration",
            full_C_and_U2_cached_outputs_reused=True,
        )
        freeze(root / "protocol.json", protocol, guard)
        for role, rows in subsets.items():
            freeze(root / "subsets" / f"pilot_{role}.json", rows, guard)
    finally:
        data.close()
    return root, cfg, protocol, guard


def statistics(prediction, gt):
    labels, masks, _ = gt
    overlap = _mask_overlaps(prediction["masks"], masks)
    result = {}
    tolerance = max(1, round(0.002 * np.hypot(*masks.shape[1:])))
    for cat in (1, 2):
        ids = np.flatnonzero(np.asarray(prediction["labels"]) == cat)
        values = []
        for target in np.flatnonzero(labels == cat):
            if len(ids):
                j = int(ids[np.argmax(overlap[ids, target])])
                iou = float(overlap[j, target])
                boundary = boundary_f1(prediction["masks"][j], masks[target], tolerance)
            else:
                iou = boundary = 0.0
            values.append(
                dict(
                    target=int(target),
                    best_mask_iou=iou,
                    dice=2 * iou / (1 + iou),
                    boundary_f1=boundary,
                )
            )
        result[str(cat)] = values
    return result, overlap


def panel(path, row, gt, raw, refined, guard):
    with Image.open(row["image_path"]) as im:
        original = im.convert("RGB")
    w, h = original.size
    canvas = Image.new("RGB", (900, 330), "white")
    draw = ImageDraw.Draw(canvas)
    for col, (name, labels, masks) in enumerate(
        (
            ("GT", gt[0], gt[1]),
            ("U2 / R0", raw["labels"], raw["masks"]),
            ("HQ / R1", refined["labels"], refined["masks"]),
        )
    ):
        view = np.asarray(original).copy()
        for cat, color in ((1, [40, 120, 225]), (2, [235, 115, 35])):
            selected = np.asarray(masks)[np.asarray(labels) == cat]
            union = selected.any(axis=0) if len(selected) else np.zeros((h, w), bool)
            view[union] = (0.55 * view[union] + 0.45 * np.asarray(color)).astype(
                np.uint8
            )
        tile = Image.fromarray(view)
        tile.thumbnail((294, 294))
        canvas.paste(
            tile, (col * 300 + (300 - tile.width) // 2, 30 + (294 - tile.height) // 2)
        )
        draw.text((col * 300 + 8, 8), name, fill="black")
    guard._save(path, 1_000_000, lambda p: canvas.save(p, format="PNG"))


def run():
    root, cfg, protocol, guard = prepare()
    data = Data()
    model = NativeUpperLowerRefiner(cfg)
    started = time.perf_counter()
    completed = []
    elapsed_new = []
    try:
        for role in ("train", "development"):
            lookup = {r["image_id"]: r for r in data.rows(role)}
            records = {r["image_id"]: r for r in data.records(role)}
            for chosen in protocol["subsets"][role]:
                image_id = chosen["image_id"]
                row = lookup[image_id]
                record = records[image_id]
                stem = root / "predictions" / role / image_id.replace("/", "_")
                marker = stem.with_suffix(".json")
                npz = stem.with_suffix(".npz")
                identity = dict(
                    protocol_id=digest(protocol),
                    role=role,
                    image_id=image_id,
                    image_sha256=row["image_sha256"],
                    catalog_sha256=digest(record),
                )
                if marker.exists():
                    saved = read(marker)
                    if (
                        saved["identity"] != identity
                        or sha256_file(npz) != saved["npz_sha256"]
                    ):
                        raise ValueError("Completed pilot cache changed")
                    completed.append(saved)
                    continue
                if guard.free() < cfg["early_pause_free_bytes"]:
                    raise StorageReserveError(
                        "Pause before the 25 GB reserve is at risk"
                    )
                if sha256_file(Path(row["image_path"])) != row["image_sha256"]:
                    raise ValueError("Original image changed")
                cached, _ = load_cache(
                    Path(cfg["source_study"]),
                    "C",
                    role,
                    record,
                    protocol["source_C_execution"],
                )
                ids = cached["ids"][cached["branches"] == "G0"]
                if not np.array_equal(ids, np.arange(record["native_count"])):
                    raise ValueError("G0 native candidates incomplete")
                g0 = cached["branches"] == "G0"
                raw = dict(
                    labels=np.asarray(record["labels"]),
                    masks=cached["masks"][g0],
                    boxes=cached["boxes"][g0],
                    scores=np.asarray(record["native_scores"], np.float32),
                )
                # Geometry input contains only image-derived predictions; GT is loaded afterwards.
                refined, receipt = model.predict(row["image_path"], raw)
                gt = gt_arrays(mapped_row(row))
                before, old_iou = statistics(raw, gt)
                after, new_iou = statistics(refined, gt)
                for key in ("labels", "scores", "boxes"):
                    if not np.array_equal(raw[key], refined[key]):
                        raise AssertionError("Protected field changed")
                d = raw["labels"] == 3
                if not np.array_equal(raw["masks"][d], refined["masks"][d]):
                    raise AssertionError("Dress mask changed")
                guard.atomic_npz(
                    npz,
                    mask_bits=np.packbits(refined["masks"], axis=-1),
                    mask_shape=np.asarray(refined["masks"].shape),
                    ids=ids,
                    labels=raw["labels"],
                    boxes=raw["boxes"],
                    mask_ious_R0=old_iou,
                    mask_ious_R1=new_iou,
                    gt_labels=gt[0],
                )
                saved = dict(
                    identity=identity,
                    group=chosen["group"],
                    npz_sha256=sha256_file(npz),
                    R0=before,
                    R1=after,
                    protected_exact=True,
                    receipt=receipt,
                    max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
                guard.atomic_json(marker, saved)
                completed.append(saved)
                elapsed_new.append(receipt["seconds"])
                if role == "development":
                    panel(
                        root / "cases" / (image_id.replace("/", "_") + ".png"),
                        row,
                        gt,
                        raw,
                        refined,
                        guard,
                    )
                value = dict(
                    stage="pilot_real_refinement",
                    completed=len(completed),
                    total=96,
                    role=role,
                    image_id=image_id,
                    free_bytes=guard.free(),
                    last_seconds=receipt["seconds"],
                    mainline_changed=False,
                    encoder_cache_created=False,
                )
                guard.atomic_json(root / "progress.json", value)
                print("REFINEMENT", value, flush=True)
                if len(elapsed_new) == cfg["benchmark_images"]:
                    bench = dict(
                        images=len(elapsed_new),
                        mean_seconds=float(np.mean(elapsed_new)),
                        max_rss_bytes=saved["max_rss_bytes"],
                        device=cfg["device"],
                        threads=cfg["threads"],
                        remaining_pilot_seconds_estimate=float(np.mean(elapsed_new))
                        * (96 - len(completed)),
                        large_encoding_cache_saved=False,
                    )
                    guard.atomic_json(root / "benchmark20.json", bench)
        return report(root, cfg, protocol, guard, completed, started)
    except Exception as error:
        guard.atomic_json(
            root / "interruption.json",
            dict(
                error=repr(error),
                completed=len(completed),
                protocol_id=digest(protocol),
                mainline_changed=False,
            ),
        )
        raise
    finally:
        model.close()
        data.close()


def report(root, cfg, protocol, guard, completed, started):
    if len(completed) != 96:
        raise ValueError("Pilot must be complete before selection")
    dev = [r for r in completed if r["identity"]["role"] == "development"]
    summary = {"protected_exact": all(r["protected_exact"] for r in completed)}
    for branch in ("R0", "R1"):
        summary[branch] = {}
        for cat in ("1", "2"):
            values = [v for row in dev for v in row[branch][cat]]
            summary[branch][cat] = dict(
                targets=len(values),
                **{
                    key: float(np.mean([v[key] for v in values]))
                    for key in ("best_mask_iou", "dice", "boundary_f1")
                },
            )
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
    chosen = {r["identity"]["image_id"]: r for r in dev}
    curves = {}
    for branch in ("R0", "R1"):
        rows = []
        for row in baseline:
            if row["image_id"] not in chosen:
                continue
            value = dict(row)
            overlap = np.asarray(row["mask_ious"], float)
            path = (
                root
                / "predictions"
                / "development"
                / (row["image_id"].replace("/", "_") + ".npz")
            )
            with np.load(path, allow_pickle=False) as z:
                ids = z["ids"][np.isin(z["labels"], [1, 2])]
                overlap[ids] = z["mask_ious_" + branch][ids]
            value["mask_ious"] = overlap.tolist()
            rows.append(value)
        curves[branch] = evaluate_curves(rows, "mask_ious")
    if curves["R0"]["per_class"]["3"] != curves["R1"]["per_class"]["3"]:
        raise AssertionError("Full C/U2 dress curves changed")
    gate = pilot_acceptance(summary)
    result = dict(
        images=96,
        train_images=64,
        development_images=32,
        development_groups={
            k: sum(r["group"] == k for r in dev) for k in ("hard", "control")
        },
        development_geometry=summary,
        development_curves=curves,
        pilot_gate=gate,
        actual_calls={
            key: sum(r["receipt"]["actual_calls"][key] for r in completed)
            for key in ("sam_encode", "sam_decode")
        },
        real_refinement=True,
        cached_upstream=True,
        train_adapter_fitted=False,
        elapsed_this_resume_seconds=time.perf_counter() - started,
        free_bytes=guard.free(),
        default_U2_unchanged=True,
        official_test_used=False,
        protocol_id=digest(protocol),
    )
    guard.atomic_json(root / "pilot_report.json", result)
    guard.atomic_json(root / "pilot_decision.json", gate)
    guard.atomic_json(
        root / "progress.json",
        dict(
            stage="pilot_complete",
            images=96,
            pilot_passed=gate["passed"],
            next_stage=(
                "development_and_matched_scoring"
                if gate["passed"]
                else "stop_expansion_and_report"
            ),
            default_U2_unchanged=True,
            free_bytes=guard.free(),
        ),
    )
    print("PILOT_RESULT", summary, gate, flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare", "run"])
    command = p.parse_args().command
    prepare() if command == "prepare" else run()
