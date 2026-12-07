"""Prepare or explicitly run three real-image checks of the frozen V3 branch.

The default only prepares offline expectations. ``--run`` is required to load
models, and takes the same lock as the full experiment to prevent overlap.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from module3_grounded_prompt import exclusive
from module3_semantic_v3_data import ROOT, Data
from module3_semantic_v3_eval import MODEL_FILES
from module3_semantic_v3_features import Features
from module3_semantic_v3_review import Reviews
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import (
    digest,
    load_prediction,
    save_prediction,
)
from multimodal_ecommerce.semantic_tier_adapter import TipCacheAdapter
from multimodal_ecommerce.semantic_tier_policy import partition
from multimodal_ecommerce.semantic_tier_teacher import parse_response
from multimodal_ecommerce.segmentation import sha256_file

PREDICT = Path(__file__).with_name("module3_semantic_v3_predict.py")
SOURCES = (
    Path(__file__),
    PREDICT,
    *(
        Path("src/multimodal_ecommerce") / name
        for name in (
            "semantic_tier_runtime.py",
            "semantic_tier_encoder.py",
            "semantic_tier_adapter.py",
            "semantic_tier_teacher.py",
            "semantic_tier_policy.py",
        )
    ),
)


def immutable(path, value):
    """Write a new QA identity, refusing to revise a previously frozen identity."""
    if path.exists():
        if read(path) != value:
            raise ValueError("Frozen runtime QA evidence changed: " + str(path))
    else:
        atomic_json(path, value)
    return value


def select_cases(summaries):
    """Select three distinct images by ID, with explicit coverage fallbacks."""
    ordered = sorted(summaries, key=lambda row: row["image_id"])
    if len({r["image_sha256"] for r in ordered}) < 3:
        raise ValueError("Runtime QA needs three distinct development images")
    chosen, seen = [], set()
    strategies = (
        (
            "hard_demotion",
            lambda r: r["hard_demoted"],
            lambda r: r["has_hard"],
            "current_hard_without_demotion",
        ),
        (
            "protected_dual",
            lambda r: r["has_old_dual"],
            lambda r: r["native_count"] > 0,
            "protected_native_without_old_dual",
        ),
        (
            "empty_candidates",
            lambda r: r["candidate_count"] == 0,
            lambda r: r["native_count"] > 1,
            "multiple_native_objects",
        ),
    )
    for requested, primary, fallback, fallback_name in strategies:
        available = [r for r in ordered if r["image_sha256"] not in seen]
        first = next((r for r in available if primary(r)), None)
        matched = first is not None
        if first is None:
            first = next((r for r in available if fallback(r)), available[0])
            reason = fallback_name if fallback(first) else "first_remaining_image"
        else:
            reason = requested
        chosen.append(
            dict(
                first,
                requested_case=requested,
                matched_case=matched,
                case_reason=reason,
            )
        )
        seen.add(first["image_sha256"])
    return chosen


def array_comparison(expected, actual):
    """Compare every prediction field and its order without numerical tolerance."""
    differences = []
    for name in sorted(set(expected) | set(actual)):
        if name not in expected or name not in actual:
            differences.append(dict(field=name, reason="missing_field"))
            continue
        left, right = np.asarray(expected[name]), np.asarray(actual[name])
        if left.shape != right.shape:
            differences.append(
                dict(
                    field=name,
                    reason="shape",
                    expected=list(left.shape),
                    actual=list(right.shape),
                )
            )
        elif not np.array_equal(left, right):
            differences.append(
                dict(
                    field=name,
                    reason="values_or_order",
                    different=int(np.count_nonzero(left != right)),
                )
            )
    return dict(exact=not differences, differences=differences)


def protected_comparison(current, formal):
    """Check the native and old dual arrays independently of hard additions."""
    left = np.asarray(current["source"]) != "hard_verifier"
    right = ~np.isin(formal["source"], ("hard_verifier", "semantic_v3"))
    return array_comparison(
        {k: v[left] for k, v in current.items()},
        {k: v[right] for k, v in formal.items()},
    )


def _margin(vectors, policy, adapter):
    if adapter is None:
        return np.asarray(vectors["margin"], dtype=np.float32)
    logits = adapter.predict_logits(
        vectors["features"], vectors["base_logits"], policy["alpha"], policy["beta"]
    )
    return (logits[:, 0] - logits[:, 1]) / 100


def _store_prediction(path, prediction, hw):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not array_comparison(prediction, load_prediction(path))["exact"]:
            raise ValueError("Frozen QA prediction changed " + str(path))
    else:
        save_prediction(path, prediction, hw)
    return dict(path=str(path), sha256=sha256_file(path))


def runtime_config(root, frozen, pilot):
    """Bind the final selected policy to exact local teacher and adapter evidence."""
    if not frozen.get("policy") or not frozen.get("selected_candidate"):
        return None
    if (
        pilot.get("status") != "completed"
        or pilot.get("winner") != frozen["teacher_model"]
    ):
        raise ValueError("Frozen runtime teacher differs from its completed pilot")
    teacher = pilot["candidates"][pilot["winner"]]["identity"]
    baseline = Path(frozen["baseline_release"])
    policy = frozen["policy"]
    inputs = [
        baseline,
        root / "frozen_candidate.json",
        root / "teacher_pilot/decision.json",
        root / "feature_protocol.json",
        *SOURCES,
    ]
    for model, checksum in pilot["evidence"].items():
        path = root / "teacher_pilot" / (model.replace(":", "_") + ".json")
        if sha256_file(path) != checksum:
            raise ValueError("Teacher pilot model evidence changed")
        inputs.append(path)
    config = dict(
        schema_version=1,
        baseline_release=str(baseline),
        selected_candidate=frozen["selected_candidate"],
        policy=policy,
        teacher_model=frozen["teacher_model"],
        teacher_identity=teacher,
        teacher_cache_root=str(root / "runtime_qa/teacher_cache"),
        adoption="experiment_only",
        automatic_adoption=False,
    )
    if policy["head"] != "semantic":
        checkpoint = root / "models" / MODEL_FILES[policy["head"]]
        config["adapter_checkpoint"] = str(checkpoint)
        inputs.append(checkpoint)
    config["evidence"] = {str(p): sha256_file(p) for p in inputs}
    return config


def prepare(root=ROOT):
    """Freeze offline expectations without loading image or VLM backbones."""
    root = Path(root)
    frozen_path = root / "frozen_candidate.json"
    if not frozen_path.exists():
        return dict(status="waiting_for_frozen_candidate", models_loaded=0)
    frozen = read(frozen_path)
    if not frozen.get("policy") or not frozen.get("selected_candidate"):
        return dict(status="no_frozen_policy", models_loaded=0)
    pilot = read(root / "teacher_pilot/decision.json")
    config = runtime_config(root, frozen, pilot)
    config_path = root / "runtime_config.json"
    immutable(config_path, config)
    adapter = (
        TipCacheAdapter.load(config["adapter_checkpoint"])
        if "adapter_checkpoint" in config
        else None
    )
    data, features = Data(root), None
    try:
        features = Features(data)
        labels = Reviews(data).labels("development")
        records = sorted(data.records("development"), key=lambda r: r["image_id"])
        summaries, values = [], {}
        policy = frozen["policy"]
        for record in records:
            vectors = features.load("development", record)
            ids = np.asarray(record["candidate_ids"], dtype=np.int64)
            if not np.array_equal(ids, vectors["ids"]):
                raise ValueError("Runtime QA feature source indices changed")
            margin = dict(
                zip(
                    map(int, ids),
                    map(float, _margin(vectors, policy, adapter)),
                    strict=True,
                )
            )
            hard = {int(i) for i in record["hard_probabilities"]}
            demoted = any(
                margin[i] < -policy["threshold"]
                and labels.get((record["image_id"], i)) == "non_dress"
                for i in hard
            )
            summaries.append(
                dict(
                    image_id=record["image_id"],
                    image_sha256=record["image_sha256"],
                    hard_demoted=demoted,
                    has_hard=bool(hard),
                    has_old_dual=bool(record["old_dual_links"]),
                    candidate_count=len(ids),
                    native_count=record["native_count"],
                )
            )
            values[record["image_id"]] = record, margin
        chosen = select_cases(summaries)
        lookup = {r["image_id"]: r for r in data.rows("development")}
        cases = []
        for case in chosen:
            record, margins = values[case["image_id"]]
            row = lookup[case["image_id"]]
            _, _, current, _, _, _, _ = data.load("development", row)
            ids = np.asarray(record["candidate_ids"], dtype=np.int64)
            teacher = {
                int(i): labels.get((case["image_id"], int(i)), "uncertain") for i in ids
            }
            formal, side, audit = partition(
                current,
                ids,
                margins,
                teacher,
                record["raw_supplement_scores"],
                policy["threshold"],
                policy["cap"],
                allow_new=policy["allow_new"],
            )
            folder = root / "runtime_qa/expected" / case["image_id"].replace("/", "_")
            hw = (row["height"], row["width"])
            paths = {
                name: _store_prediction(folder / (name + ".npz"), value, hw)
                for name, value in (
                    ("current", current),
                    ("formal", formal),
                    ("supplemental", side),
                )
            }
            hard = {int(i) for i in record["hard_probabilities"]}
            requested = sorted(
                int(i)
                for i in ids
                if int(i) in hard
                or (policy["allow_new"] and margins[int(i)] > policy["threshold"])
            )
            cases.append(
                dict(
                    case,
                    image_path=row["image_path"],
                    candidate_ids=ids.tolist(),
                    teacher_requested=requested,
                    expected=paths,
                    source_record_sha256=digest(record),
                    offline_decisions_sha256=digest(audit),
                )
            )
        manifest = dict(
            schema_version=1,
            role="development_runtime_qa",
            images=3,
            config_path=str(config_path),
            config_sha256=sha256_file(config_path),
            source_sha256={str(p): sha256_file(p) for p in SOURCES},
            cases=cases,
            prediction_gt_used=False,
            large_models_loaded_during_prepare=0,
            adoption="experiment_only",
        )
        immutable(root / "runtime_qa/manifest.json", manifest)
        return dict(status="prepared", large_models_loaded=0, manifest=manifest)
    finally:
        if features is not None:
            features.close()
        data.close()


def validate_receipt(receipt, case, config, teacher_cache):
    """Verify actual model-call and isolated teacher-receipt evidence."""
    errors = []
    timing = receipt.get("timing", {})
    calls = timing.get("baseline_calls", {})
    if calls.get("dino") != 1:
        errors.append("missing_real_dino_call")
    if case["native_count"] and (
        calls.get("sam_encode") != 1 or calls.get("sam_decode", 0) < 1
    ):
        errors.append("missing_real_hq_sam_call")
    review = timing.get("semantic_tiers_v3", {})
    semantic, teacher = review.get("semantic", {}), review.get("teacher", {})
    if semantic.get("failure") or teacher.get("failures"):
        errors.append("semantic_or_teacher_failure")
    if case["candidate_count"] and (
        "encoder" not in semantic
        or len(semantic.get("roi_boxes", [])) != case["candidate_count"]
        or semantic.get("seconds", 0) <= 0
        or timing.get("visual_calls", {}).get("fgclip2", {}).get("batches", 0) < 1
    ):
        errors.append("missing_real_fg_evidence")
    requested = teacher.get("requested", [])
    if requested != case["teacher_requested"]:
        errors.append("teacher_request_set_changed")
    responses = teacher.get("responses", {})
    prompt_count = 0
    for index in requested:
        verdict = responses.get(str(index), {})
        if verdict.get("identity") != config["teacher_identity"]:
            errors.append("teacher_identity_changed")
        prompts = verdict.get("prompts", [])
        if len(prompts) != 2:
            errors.append("teacher_two_prompts_missing")
        for prompt in prompts:
            path = Path(prompt.get("receipt_path") or "missing")
            if not path.resolve().is_relative_to(teacher_cache.resolve()):
                errors.append("teacher_receipt_outside_qa_cache")
                continue
            if not path.is_file() or sha256_file(path) != prompt.get("receipt_sha256"):
                errors.append("teacher_receipt_hash_changed")
                continue
            raw = read(path)
            content = {
                key: value for key, value in raw.items() if key != "content_sha256"
            }
            if raw.get("content_sha256") != digest(content):
                errors.append("teacher_internal_receipt_hash_changed")
            if raw.get("identity") != config["teacher_identity"]:
                errors.append("teacher_native_receipt_identity_changed")
            try:
                parse_response(raw["raw"], config["teacher_model"])
            except (ValueError, RuntimeError, KeyError):
                errors.append("teacher_native_call_invalid")
            if not raw.get("memory", {}).get("resident_observed"):
                errors.append("teacher_real_resident_evidence_missing")
            prompt_count += 1
    if receipt.get("gt_used") is not False or review.get("gt_used") is not False:
        errors.append("prediction_gt_isolation_missing")
    if review.get("model_ownership") != "parent_then_fg_then_qwen":
        errors.append("sequential_ownership_missing")
    return dict(
        passed=not errors,
        errors=errors,
        teacher_prompt_receipts=prompt_count,
        baseline_calls=calls,
    )


def completed_output(folder, case, config_path):
    """Reuse only a complete committed prediction bound to this exact QA config."""
    stem = case["image_sha256"]
    formal = folder / (stem + ".npz")
    receipt_path = folder / (stem + ".json")
    side = folder / "supplemental" / (stem + ".supplemental.npz")
    exists = [p.exists() for p in (formal, receipt_path, side)]
    if not any(exists):
        return None
    if not all(exists):
        raise ValueError(
            "Partial runtime QA output requires explicit recovery; refusing overwrite"
        )
    receipt = read(receipt_path)
    if (
        receipt["image_sha256"] != stem
        or sha256_file(Path(case["image_path"])) != stem
        or receipt["selection_sha256"] != sha256_file(config_path)
        or receipt["prediction_sha256"] != sha256_file(formal)
        or receipt["supplemental"]["prediction_sha256"] != sha256_file(side)
        or folder / receipt["supplemental"]["path"] != side
    ):
        raise ValueError("Committed runtime QA output provenance changed")
    return load_prediction(formal), load_prediction(side), receipt


def public_command(config_path, folder, case):
    """Pass only an explicit config and original image to the public CLI."""
    return [
        sys.executable,
        str(PREDICT),
        "--config",
        str(config_path),
        "--output",
        str(folder),
        case["image_path"],
    ]


def validate_launch(launch, case, config_path, folder, manifest_sha256):
    """Bind a reusable prediction to its exact completed isolated CLI launch."""
    log = Path(launch.get("log_path", "missing"))
    receipt = folder / (case["image_sha256"] + ".json")
    if (
        launch.get("status") != "completed"
        or launch.get("returncode") != 0
        or launch.get("image_id") != case["image_id"]
        or launch.get("image_sha256") != case["image_sha256"]
        or launch.get("manifest_sha256") != manifest_sha256
        or launch.get("config_sha256") != sha256_file(config_path)
        or launch.get("command") != public_command(config_path, folder, case)
        or not log.is_file()
        or not log.resolve().is_relative_to((folder.parent / "launches").resolve())
        or launch.get("log_sha256") != sha256_file(log)
        or launch.get("prediction_receipt_sha256") != sha256_file(receipt)
    ):
        raise ValueError("Successful runtime QA launch provenance changed")


def run(root=ROOT):
    """Explicitly run the public image CLI after obtaining the full-run lock."""
    root = Path(root)
    with exclusive(root / "run.lock"), exclusive(root / "runtime_qa/run.lock"):
        prepared = prepare(root)
        if prepared["status"] != "prepared":
            return prepared
        manifest = prepared["manifest"]
        config_path = Path(manifest["config_path"])
        config = read(config_path)
        folder, qa = root / "runtime_qa/predictions", root / "runtime_qa"
        teacher_cache = Path(config["teacher_cache_root"])
        session = qa / "session.json"
        manifest_sha256 = sha256_file(qa / "manifest.json")
        session_identity = dict(
            manifest_sha256=manifest_sha256, teacher_cache_initially_empty=True
        )
        if not session.exists():
            if teacher_cache.exists() and any(
                p.is_file() for p in teacher_cache.rglob("*")
            ):
                raise ValueError(
                    "The first runtime QA run requires its own empty teacher cache"
                )
            immutable(session, session_identity)
        elif read(session) != session_identity:
            raise ValueError("Runtime QA session source changed")
        results = []
        for case in manifest["cases"]:
            cached = completed_output(folder, case, config_path)
            reused = cached is not None
            launches = qa / "launches"
            launches.mkdir(parents=True, exist_ok=True)
            stem = case["image_sha256"]
            attempts = sorted(launches.glob(stem + "_*.json"))
            if not reused:
                attempt = len(attempts) + 1
                launch_path = launches / f"{stem}_{attempt:03d}.json"
                log = launches / f"{stem}_{attempt:03d}.log"
                command = public_command(config_path, folder, case)
                start = time.perf_counter()
                launch = dict(
                    command=command,
                    image_id=case["image_id"],
                    image_sha256=case["image_sha256"],
                    manifest_sha256=manifest_sha256,
                    config_sha256=sha256_file(config_path),
                    started_utc=datetime.now(timezone.utc).isoformat(),
                    status="running",
                )
                atomic_json(launch_path, launch)
                with log.open("w") as stream:
                    process = subprocess.run(
                        command, stdout=stream, stderr=subprocess.STDOUT, check=False
                    )
                launch.update(
                    status="completed" if process.returncode == 0 else "cli_failed",
                    returncode=process.returncode,
                    startup_inclusive_wall_seconds=time.perf_counter() - start,
                    log_path=str(log),
                    log_sha256=sha256_file(log),
                    prediction_receipt_sha256=(
                        sha256_file(folder / (stem + ".json"))
                        if (folder / (stem + ".json")).exists()
                        else None
                    ),
                )
                atomic_json(launch_path, launch)
                if process.returncode:
                    results.append(
                        dict(
                            image_id=case["image_id"],
                            passed=False,
                            error="public_cli_failed",
                            launch=launch,
                        )
                    )
                    continue
                cached = completed_output(folder, case, config_path)
                if cached is None:
                    raise ValueError("Public CLI succeeded without committed output")
                attempts.append(launch_path)
            if not attempts or read(attempts[-1]).get("returncode") != 0:
                raise ValueError(
                    "Existing runtime QA output has no successful isolated CLI launch"
                )
            formal, side, receipt = cached
            launch = read(attempts[-1])
            validate_launch(launch, case, config_path, folder, manifest_sha256)
            expected = case["expected"]
            for value in expected.values():
                if sha256_file(Path(value["path"])) != value["sha256"]:
                    raise ValueError("Offline runtime QA expectation changed")
            comparisons = dict(
                formal=array_comparison(
                    load_prediction(expected["formal"]["path"]), formal
                ),
                supplemental=array_comparison(
                    load_prediction(expected["supplemental"]["path"]), side
                ),
                protected=protected_comparison(
                    load_prediction(expected["current"]["path"]), formal
                ),
            )
            calls = validate_receipt(receipt, case, config, teacher_cache)
            results.append(
                dict(
                    image_id=case["image_id"],
                    case_reason=case["case_reason"],
                    reused_valid_output=reused,
                    comparisons=comparisons,
                    model_calls=calls,
                    startup_inclusive_wall_seconds=launch[
                        "startup_inclusive_wall_seconds"
                    ],
                    predictor_wall_seconds=receipt["timing"]["wall_seconds"],
                    receipt_sha256=sha256_file(folder / (stem + ".json")),
                    launch_sha256=sha256_file(attempts[-1]),
                    passed=all(v["exact"] for v in comparisons.values())
                    and calls["passed"],
                )
            )
        result = dict(
            status=(
                "completed"
                if all(v["passed"] for v in results)
                else "mismatch_or_failure"
            ),
            passed=len(results) == 3 and all(v["passed"] for v in results),
            images=len(results),
            results=results,
            manifest_sha256=sha256_file(qa / "manifest.json"),
            default_changed=False,
            adoption="experiment_only",
            prediction_gt_used=False,
        )
        atomic_json(qa / "result.json", result)
        return result


def main():
    """Use preparation by default; require ``--run`` for actual model execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--run",
        action="store_true",
        help="Run three image-only CLI jobs; requires the main experiment lock",
    )
    args = parser.parse_args()
    result = run(args.root) if args.run else prepare(args.root)
    print(result, flush=True)
    if args.run and result.get("passed") is not True:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
