"""Adopt evaluated C separately from immutable experiments; verify cached replay."""

import argparse
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np

from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.joint_storage import StorageGuard
from multimodal_ecommerce.module3_joint_release import (
    CURRENT_JOINT,
    STUDY,
    ADOPTED,
    EXPERIMENT_CONFIG,
    release_entry,
    load_joint_release,
)
from multimodal_ecommerce.segmentation import sha256_file


def prepare():
    ADOPTED.mkdir(parents=True, exist_ok=True)
    StorageGuard(ADOPTED / "storage").check(1024 * 1024)
    from module3_joint_protocol import freeze_json

    decision = ADOPTED / "user_decision.json"
    if not decision.exists():
        atomic_json(
            decision,
            dict(
                created_utc=datetime.now(timezone.utc).isoformat(),
                basis="explicit_user_acceptance",
                user_request="并入开发主线",
                selected_candidate="C",
                seed=42,
                threshold=0.5,
                frozen_candidate_sha256=sha256_file(STUDY / "frozen_candidate.json"),
                previous_default="configs/module3_selected_semantic_tiers.json",
                previous_default_sha256=sha256_file(
                    Path("configs/module3_selected_semantic_tiers.json")
                ),
                test_used=False,
                github_uploaded=False,
            ),
        )
    marker = release_entry("并入开发主线")
    freeze_json(CURRENT_JOINT, marker)
    load_joint_release(CURRENT_JOINT)
    print("ADOPTED C/42/0.50", CURRENT_JOINT, flush=True)


def replay():
    import torch
    from module3_joint_data import load_cache
    from module3_joint_evaluation import (
        compact_output,
        protected_arrays,
        recovery_counts,
    )
    from module3_semantic_v3_data import Data
    from multimodal_ecommerce.dress_joint_quality import load_quality, predict_quality
    from multimodal_ecommerce.dress_joint_runtime import apply_quality
    from multimodal_ecommerce.regression_metrics import evaluate_curves

    release = load_joint_release()
    frozen = read(STUDY / "frozen_candidate.json")
    torch.set_num_threads(2)
    model = load_quality(release["checkpoint"])
    data = Data()
    results = {}
    guard = StorageGuard(ADOPTED / "storage")
    try:
        for role, n in (("formal", 5000), ("confirmation", 1000)):
            expected = read(STUDY / "evaluation" / f"C_{role}_42.json")
            rows = {r["image_id"]: r for r in data.rows(role)}
            records = list(data.records(role))
            source = STUDY / "evaluation" / f"C_{role}_42.replay.jsonl"
            compact_rows, passed, parts_hashes, feature_hashes = [], 0, {}, {}
            with source.open() as f:
                saved = [json.loads(line) for line in f]
            if len(saved) != n or len(records) != n:
                raise ValueError("Replay requires the complete original cohort")
            for record, original in zip(records, saved, strict=True):
                if record["image_id"] != original["image_id"]:
                    raise ValueError("Replay source order changed")
                reference = original["parts"]["0.5"]
                evidence = [a for a in reference["audit"] if a["kind"] == "new"]
                # Only saved model observations enter prediction; GT stays in comparison.
                teachers = {a["native_index"]: a.get("teacher_label") for a in evidence}
                margins = {a["native_index"]: a.get("margin") for a in evidence}
                pool, receipt = load_cache(
                    STUDY, "C", role, record, frozen["protocol_id"]
                )
                feature_hashes[record["image_id"]] = receipt["sha256"]
                pool["raw_supplement_scores"] = {
                    a["native_index"]: a.get("raw_score") for a in evidence
                }
                _, _, current, *_ = data.load(role, rows[record["image_id"]])
                quality = predict_quality(model, pool["x"])
                formal, side, audit = apply_quality(
                    current, pool, quality, release["threshold"], teachers, margins
                )
                compact = compact_output(record, current, formal, pool)
                part = dict(
                    compact=compact,
                    counts=recovery_counts(record, current, formal, compact),
                    protected_exact=protected_arrays(current, formal),
                    audit=audit,
                )
                if part != reference:
                    raise ValueError("Adopted C replay differs: " + record["image_id"])
                compact_rows.append(compact)
                parts_hashes[record["image_id"]] = digest(part)
                passed += 1
                if passed % 500 == 0:
                    print("ADOPTION_REPLAY", role, passed, "/", n, flush=True)
            if digest(feature_hashes) != expected["identity"]["features_sha256"]:
                raise ValueError("Regression feature set differs")
            curves = evaluate_curves(compact_rows, "mask_ious")
            if curves != expected["results"]["0.5"]["curves"]:
                raise ValueError("Replayed metric curves differ")
            results[role] = dict(
                images=passed,
                exact=True,
                upper_lower_exact=True,
                parts_sha256=digest(parts_hashes),
                metrics=release["metrics"][role],
            )
            guard.atomic_json(ADOPTED / f"replay_{role}.json", results[role])
        guard.atomic_json(
            ADOPTED / "replay.json",
            dict(
                status="passed",
                images=6000,
                cohorts=results,
                actual_model_calls=0,
                cache_replay_is_real_inference=False,
                new_model_training=False,
                gt_only_in_comparison=True,
                selection_sha256=sha256_file(CURRENT_JOINT),
            ),
        )
    finally:
        data.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "replay"))
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    else:
        replay()


if __name__ == "__main__":
    main()
