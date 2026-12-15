"""Conditional new-image confirmation after a passing fixed 5,000/1,000 regression."""

from pathlib import Path
import argparse
import hashlib
import time

import numpy as np
from PIL import Image

from module3_dress_admission_isolate import _exclusions
from module3_lower_selective import candidate_labels, freeze
from module3_lower_selective_pipeline import prepared
from module3_lower_selective_runtime import LowerSelectivePredictor
from module3_upper_lower_predict import save
from module3_upper_lower_refinement import statistics
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_segmentation import (
    digest,
    gt_arrays,
    iter_rows,
    mapped_row,
)
from multimodal_ecommerce.lower_selective_refinement import acceptance
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file

OFFICIAL = Path("data/module3_segmentation_official_v2/validation.jsonl")


def ready(root):
    regression = read(root / "regression.json")
    if set(regression) != {"formal", "confirmation"} or any(
        not r["verdict"]["passed"] for r in regression.values()
    ):
        raise ValueError("Both known regressions must pass before fresh confirmation")
    frozen = read(root / "frozen_candidate.json")
    if any(
        r["identity"]["variant"] != frozen["variant"]
        or r["identity"]["threshold"] != frozen["threshold"]
        for r in regression.values()
    ):
        raise ValueError("Regression candidate differs")


def image_fingerprint(path):
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((9, 8)), dtype=np.uint8)
    return int.from_bytes(np.packbits(a[:, 1:] > a[:, :-1]).tobytes(), "big")


def group(row):
    path = Path(row["annotation_path"])
    if sha256_file(path) != row["annotation_sha256"]:
        raise ValueError("Pair metadata changed")
    value = read(path).get("pair_id")
    return str(value) if value is not None else None


def prepare_fresh(root, cfg, execution, guard):
    ready(root)
    marker = root / "fresh" / "manifest.json"
    manifest = root / "fresh" / "images.jsonl"
    identity = dict(
        execution_id=digest(execution),
        frozen_sha256=sha256_file(root / "frozen_candidate.json"),
        regression_sha256=sha256_file(root / "regression.json"),
        official_sha256=sha256_file(OFFICIAL),
        source_sha256=sha256_file(Path(__file__)),
        runtime_sha256=sha256_file(Path("scripts/module3_lower_selective_runtime.py")),
    )
    if marker.exists():
        result = read(marker)
        if result["identity"] != identity or sha256_file(manifest) != result["sha256"]:
            raise ValueError("Fresh cohort identity changed")
        return list(iter_rows(manifest))
    ids, checksums, sources, _ = _exclusions(root)
    official = [
        r for r in iter_rows(OFFICIAL) if r["split"] == "validation" and r["eligible"]
    ]
    old_groups = set()
    old_fingerprints = set()
    metadata_missing = 0
    for row in official:
        if row["image_id"] in ids or row["image_sha256"] in checksums:
            pair = group(row)
            if pair is not None:
                old_groups.add(pair)
            else:
                metadata_missing += 1
            old_fingerprints.add(image_fingerprint(row["image_path"]))
    candidates = sorted(
        (
            r
            for r in official
            if r["image_id"] not in ids and r["image_sha256"] not in checksums
        ),
        key=lambda r: (
            hashlib.sha256(
                ("module3-lower-selective-fresh-v1:" + r["image_id"]).encode()
            ).hexdigest(),
            r["image_id"],
        ),
    )
    chosen = []
    seen = set(checksums)
    fingerprints = set(old_fingerprints)
    excluded_group = excluded_visual = 0
    for row in candidates:
        if row["image_sha256"] in seen:
            continue
        pair = group(row)
        if pair is None or pair in old_groups:
            excluded_group += 1
            continue
        fingerprint = image_fingerprint(row["image_path"])
        if any((fingerprint ^ old).bit_count() <= 3 for old in fingerprints):
            excluded_visual += 1
            continue
        chosen.append(dict(row, pair_id=pair, selection_fingerprint=fingerprint))
        seen.add(row["image_sha256"])
        fingerprints.add(fingerprint)
        if len(chosen) == cfg["new_confirmation_images"]:
            break
    if len(chosen) != cfg["new_confirmation_images"]:
        guard.atomic_json(
            root / "fresh" / "availability.json",
            dict(
                required=cfg["new_confirmation_images"],
                available=len(chosen),
                excluded_product_overlap=excluded_group,
                excluded_visual_near_duplicate=excluded_visual,
                missing_exposed_product_metadata=metadata_missing,
                relaxed_exclusions=False,
                model_calls=0,
            ),
        )
        raise ValueError(
            "Insufficient fresh images under frozen product/duplicate isolation"
        )
    import json

    payload = (
        "\n".join(json.dumps(r, ensure_ascii=False) for r in chosen) + "\n"
    ).encode("utf-8")
    guard._save(manifest, len(payload) + 8192, lambda p: p.write_bytes(payload))
    value = dict(
        identity=identity,
        sha256=sha256_file(manifest),
        images=len(chosen),
        historical_sources=sources,
        selection_uses_model_predictions=False,
        product_groups_disjoint=True,
        exact_and_dhash_duplicates_excluded=True,
        missing_exposed_product_metadata=metadata_missing,
        official_test_used=False,
    )
    freeze(marker, value, guard)
    return chosen


def run():
    root, cfg, protocol, execution, guard = prepared()
    rows = prepare_fresh(root, cfg, execution, guard)
    model = LowerSelectivePredictor(root)
    results = []
    started = time.perf_counter()
    try:
        for number, row in enumerate(rows, 1):
            stem = root / "fresh" / "predictions" / row["image_id"].replace("/", "_")
            marker = stem.with_suffix(".json")
            identity = dict(
                fresh_manifest_sha256=sha256_file(root / "fresh/manifest.json"),
                image_id=row["image_id"],
                image_sha256=row["image_sha256"],
                frozen_sha256=sha256_file(root / "frozen_candidate.json"),
            )
            if sha256_file(Path(row["image_path"])) != row["image_sha256"]:
                raise ValueError("Fresh input changed")
            if marker.exists():
                saved = read(marker)
                if saved["identity"] != identity:
                    raise ValueError("Fresh result identity changed")
                for filename, sha in saved["files"].items():
                    if sha256_file(Path(filename)) != sha:
                        raise ValueError("Fresh prediction changed")
                results.append(saved)
                continue
            if guard.free() < cfg["early_pause_free_bytes"]:
                raise RuntimeError("Pause to preserve 25GB")
            # A single real full U2 forward supplies both baseline and candidate.
            predicted, receipt = model.predict(row["image_path"])
            baseline = model.last_baseline
            ids = np.asarray(model.last_decisions["ids"], int)
            changed = np.asarray(model.last_decisions["accept"], bool)
            gt = gt_arrays(mapped_row(row))
            y, harm, _ = candidate_labels(baseline, predicted, ids, gt)
            g0, i0 = statistics(baseline, gt)
            g1, i1 = statistics(predicted, gt)
            base_path = stem.with_name(stem.name + ".U2.npz")
            candidate_path = stem.with_name(stem.name + ".candidate.npz")
            save(base_path, baseline, (row["height"], row["width"]), guard)
            save(candidate_path, predicted, (row["height"], row["width"]), guard)

            def compact(p, overlap):
                return dict(
                    image_id=row["image_id"],
                    gt_labels=gt[0].tolist(),
                    labels=p["labels"].tolist(),
                    scores=p["scores"].tolist(),
                    mask_ious=overlap.tolist(),
                )

            saved = dict(
                identity=identity,
                U2=compact(baseline, i0),
                candidate=compact(predicted, i1),
                geometry_U2=g0["2"],
                geometry_candidate=g1["2"],
                modified=int(changed.sum()),
                positive=int((changed & y).sum()),
                harmful=int((changed & harm).sum()),
                real_full_chain=True,
                receipt=receipt,
                files={str(p): sha256_file(p) for p in (base_path, candidate_path)},
            )
            guard.atomic_json(marker, saved)
            results.append(saved)
            guard.atomic_json(
                root / "progress.json",
                dict(
                    stage="fresh_full_chain_confirmation",
                    images=number,
                    total=len(rows),
                    seconds=time.perf_counter() - started,
                    mainline_changed=False,
                    free_bytes=guard.free(),
                ),
            )
            print("FRESH_FULL_CHAIN", number, "/", len(rows), flush=True)
    finally:
        model.close()
    original = evaluate_curves([r["U2"] for r in results], "mask_ious")
    final = evaluate_curves([r["candidate"] for r in results], "mask_ious")

    def geometry(key):
        values = [v for r in results for v in r[key]]
        return {
            k: float(np.mean([v[k] for v in values]))
            for k in ("best_mask_iou", "dice", "boundary_f1")
        }

    modified = sum(r["modified"] for r in results)
    verdict = acceptance(
        final,
        original,
        geometry("geometry_candidate"),
        geometry("geometry_U2"),
        modified,
    )
    guard.atomic_json(
        root / "fresh_confirmation.json",
        dict(
            images=len(results),
            baseline_curves=original,
            candidate_curves=final,
            verdict=verdict,
            real_full_chain=True,
            modified=modified,
            positive=sum(r["positive"] for r in results),
            harmful=sum(r["harmful"] for r in results),
            official_test_used=False,
            mainline_changed=False,
        ),
    )
    return verdict


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "run"])
    args = parser.parse_args()
    if args.command == "run":
        print(run())
    else:
        root, cfg, protocol, execution, g = prepared()
        print("FRESH_FROZEN", len(prepare_fresh(root, cfg, execution, g)))
