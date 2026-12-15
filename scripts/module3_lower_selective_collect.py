"""Real lower-only HQ candidates, followed by separate offline supervision."""

from pathlib import Path
import time

import numpy as np

from module3_joint_data import load_cache
from module3_semantic_v3_data import Data
from module3_lower_selective import candidate_labels
from module3_upper_lower_refinement import statistics
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_segmentation import digest, gt_arrays, mapped_row
from multimodal_ecommerce.joint_storage import StorageReserveError
from multimodal_ecommerce.lower_selective_refinement import (
    apply_lower,
    boundary_mask,
    pair_features,
)
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.upper_lower_refinement import NativeUpperLowerRefiner


def paths(root, role, image_id):
    stem = root / "features" / role / image_id.replace("/", "_")
    return stem.with_suffix(".npz"), stem.with_suffix(".json")


def collect(root, cfg, execution, role, guard):
    if role not in cfg["counts"]:
        raise ValueError("Official test is forbidden")
    if (
        role in ("formal", "confirmation")
        and not (root / "frozen_candidate.json").exists()
    ):
        raise ValueError("Freeze a unique candidate before regression")
    data = Data()
    native = NativeUpperLowerRefiner(read(cfg["native_refiner_config"]))
    records = list(data.records(role))
    lookup = {r["image_id"]: r for r in data.rows(role)}
    start = time.perf_counter()
    counts = dict(
        images=0,
        real_sam_encodes=0,
        real_sam_decodes=0,
        reused_pilot_images=0,
        resumed=0,
        bottom_candidates=0,
        positive=0,
        harm=0,
    )
    try:
        for record in records:
            row = lookup[record["image_id"]]
            path, marker = paths(root, role, row["image_id"])
            identity = dict(
                execution_id=digest(execution),
                role=role,
                image_id=row["image_id"],
                image_sha256=row["image_sha256"],
                catalog_sha256=digest(record),
            )
            if sha256_file(Path(row["image_path"])) != row["image_sha256"]:
                raise ValueError("Original image changed")
            if marker.exists():
                receipt = read(marker)
                if (
                    receipt["identity"] != identity
                    or sha256_file(path) != receipt["sha256"]
                ):
                    raise ValueError("Completed selective candidate changed")
                counts["resumed"] += 1
            else:
                if guard.free() < cfg["early_pause_free_bytes"]:
                    raise StorageReserveError("Preserve 25GB reserve")
                cache, source_receipt = load_cache(
                    Path(cfg["source_study"]),
                    "C",
                    role,
                    record,
                    execution["C_execution_id"],
                )
                g0 = cache["branches"] == "G0"
                if not np.array_equal(
                    cache["ids"][g0], np.arange(record["native_count"])
                ):
                    raise ValueError("Incomplete native G0")
                labels = np.asarray(record["labels"])
                ids = np.flatnonzero(labels == 2)
                oldmasks = cache["masks"][g0]
                boxes = cache["boxes"][g0]
                original = dict(
                    labels=labels,
                    masks=oldmasks,
                    boxes=boxes,
                    scores=np.asarray(record["native_scores"], np.float32),
                )
                reused = (
                    Path(cfg["source_pilot"])
                    / "predictions"
                    / role
                    / row["image_id"].replace("/", "_")
                )
                if reused.with_suffix(".json").exists():
                    previous = read(reused.with_suffix(".json"))
                    if (
                        previous["identity"]["catalog_sha256"] != digest(record)
                        or previous["identity"]["protocol_id"]
                        != execution["previous_pilot_id"]
                        or sha256_file(reused.with_suffix(".npz"))
                        != previous["npz_sha256"]
                    ):
                        raise ValueError("Cached real R1 identity changed")
                    with np.load(reused.with_suffix(".npz")) as z:
                        r1 = np.unpackbits(
                            z["mask_bits"], axis=-1, count=oldmasks.shape[-1]
                        ).astype(bool)[ids]
                    call = dict(
                        actual_calls={"sam_encode": 0, "sam_decode": 0},
                        cache_source=str(reused.with_suffix(".npz")),
                        reused_pilot=True,
                        prediction_gt_used=False,
                    )
                elif len(ids):
                    view = {k: v[ids] for k, v in original.items()}
                    refined, call = native.predict(row["image_path"], view)
                    r1 = refined["masks"]
                    call["reused_pilot"] = False
                else:
                    r1 = oldmasks[ids].copy()
                    call = dict(
                        actual_calls={"sam_encode": 0, "sam_decode": 0},
                        reused_pilot=False,
                        prediction_gt_used=False,
                    )
                bands = []
                band_receipts = []
                for old, new in zip(oldmasks[ids], r1, strict=True):
                    value, info = boundary_mask(old, new)
                    bands.append(value)
                    band_receipts.append(info)
                bands = np.asarray(bands, bool).reshape(len(ids), *oldmasks.shape[1:])
                candidate = apply_lower(original, ids, bands)
                # All model and geometry operations above are image-only.
                gt = gt_arrays(mapped_row(row))
                y, harm, events = candidate_labels(original, candidate, ids, gt)
                before, i0 = statistics(original, gt)
                after, i1 = statistics(candidate, gt)
                baseline_vectors = cache["x"][g0][ids]
                x = np.concatenate(
                    (baseline_vectors, pair_features(oldmasks[ids], bands)), axis=1
                )
                changed = np.asarray(
                    [r["changed_pixels"] > 0 for r in band_receipts], bool
                )
                from multimodal_ecommerce.dress_class_edges import boundary_f1

                tolerance = max(1, round(0.002 * np.hypot(*gt[1].shape[1:])))
                bf0 = np.zeros((len(ids), len(gt[0])), np.float32)
                bf1 = bf0.copy()
                for j, idx in enumerate(ids):
                    for target in np.flatnonzero(gt[0] == 2):
                        bf0[j, target] = boundary_f1(
                            oldmasks[idx], gt[1][target], tolerance
                        )
                        bf1[j, target] = boundary_f1(bands[j], gt[1][target], tolerance)
                guard.atomic_npz(
                    path,
                    ids=ids,
                    labels=labels,
                    x=x,
                    y=y,
                    harm=harm,
                    changed=changed,
                    R0=i0[ids],
                    B1=i1[ids],
                    bf_R0=bf0,
                    bf_B1=bf1,
                    gt_labels=gt[0],
                    mask_bits=np.packbits(bands, axis=-1),
                    mask_shape=np.asarray(bands.shape),
                )
                receipt = dict(
                    identity=identity,
                    sha256=sha256_file(path),
                    candidates=len(ids),
                    positive=int(y.sum()),
                    harm=int(harm.sum()),
                    changed=int(changed.sum()),
                    source_C_cache_sha256=source_receipt["sha256"],
                    call=call,
                    R0=before,
                    B1=after,
                    events=events,
                    protected_upper_and_dress=True,
                    encoder_cache_saved=False,
                )
                guard.atomic_json(marker, receipt)
            counts["images"] += 1
            counts["bottom_candidates"] += receipt["candidates"]
            counts["positive"] += receipt["positive"]
            counts["harm"] += receipt["harm"]
            counts["real_sam_encodes"] += receipt["call"]["actual_calls"]["sam_encode"]
            counts["real_sam_decodes"] += receipt["call"]["actual_calls"]["sam_decode"]
            counts["reused_pilot_images"] += receipt["call"]["reused_pilot"]
            if counts["images"] % 25 == 0:
                progress = dict(
                    stage="real_lower_candidates",
                    role=role,
                    **counts,
                    total=cfg["counts"][role],
                    seconds=time.perf_counter() - start,
                    free_bytes=guard.free(),
                    mainline_changed=False,
                )
                guard.atomic_json(root / "progress.json", progress)
                print("LOWER_CANDIDATES", progress, flush=True)
        if counts["images"] != cfg["counts"][role]:
            raise ValueError("Incomplete cohort")
        result = dict(
            counts,
            seconds_this_resume=time.perf_counter() - start,
            role=role,
            execution_id=digest(execution),
            free_bytes=guard.free(),
        )
        guard.atomic_json(root / "features" / f"{role}.json", result)
        return result
    finally:
        native.close()
        data.close()


def load_arrays(root, role, execution_id):
    parts = []
    for marker in sorted((root / "features" / role).glob("*.json")):
        receipt = read(marker)
        path = marker.with_suffix(".npz")
        if (
            receipt["identity"]["execution_id"] != execution_id
            or sha256_file(path) != receipt["sha256"]
        ):
            raise ValueError("Prepared gain features changed")
        with np.load(path, allow_pickle=False) as z:
            parts.append({key: z[key].copy() for key in ("x", "y", "harm", "changed")})
    if not parts:
        raise ValueError("No prepared images")
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
