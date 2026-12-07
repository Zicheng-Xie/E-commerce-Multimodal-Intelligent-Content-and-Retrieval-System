"""Verify the user-selected expanded_2 branch without revising frozen experiments.

Preparation and replay use only saved predictions and features. ``smoke`` is an
explicit separate command and invokes the normal default image-only CLI.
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
from module3_semantic_v3_data import Data
from module3_semantic_v3_eval import _item
from module3_semantic_v3_features import Features
from module3_semantic_v3_review import Reviews
from module3_semantic_v3_runtime_check import (
    _margin,
    _store_prediction,
    array_comparison,
    completed_output,
    immutable,
    protected_comparison,
    validate_receipt,
)
from multimodal_ecommerce.dress_hard_verifier import compact
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import digest, load_prediction
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.semantic_tier_adapter import TipCacheAdapter
from multimodal_ecommerce.semantic_tier_policy import partition
from multimodal_ecommerce.segmentation import sha256_file

ROOT = Path("artifacts/module3_semantic_expanded_adoption_v1")
EXPERIMENT = Path("artifacts/module3_semantic_tiers_v3")
MARKER = Path("configs/module3_selected_semantic_tiers.json")
PUBLIC_CLI = Path(__file__).with_name("module3_selected.py")
COUNTS = {"calibration": 1024, "mining": 3072, "development": 500}
ARM = "expanded_2"
POLICY = dict(head="free", alpha=4.0, beta=5.0, threshold=0.0, allow_new=True, cap=2)
MODEL_FREE = ("prepare", "replay")


def _release(marker):
    from multimodal_ecommerce.module3_semantic_release import load_semantic_release

    value = load_semantic_release(marker)
    # A release loader may expose verified supporting objects alongside its JSON.
    release = value[0] if isinstance(value, tuple) else value
    if release["policy"] != POLICY or release["selected_candidate"] != ARM:
        raise ValueError("Adoption validation requires the explicit expanded_2 policy")
    return release


def _inputs(root, experiment, marker):
    release = _release(marker)
    cache = Path(release["teacher_cache_root"])
    if cache.resolve() != (root / "runtime_teacher").resolve():
        raise ValueError("Adoption QA requires its independent runtime_teacher cache")
    files = [marker, root / "user_decision.json", Path(__file__), PUBLIC_CLI]
    for role in COUNTS:
        files += [
            experiment / f"{role}_expanded.json",
            experiment / f"{role}_expanded.replay.jsonl",
            experiment / "catalog" / f"{role}.json",
            experiment / f"{role}_features.json",
        ]
    files += [experiment / "feature_protocol.json", Path(release["adapter_checkpoint"])]
    identity = dict(
        selected_candidate=ARM,
        policy=POLICY,
        images=dict(COUNTS),
        input_sha256={str(path): sha256_file(path) for path in files},
        replay_is_real_inference=False,
        prediction_gt_used=False,
    )
    immutable(root / "protocol.json", identity)
    return release, identity


def _saved(experiment, role):
    result = read(experiment / f"{role}_expanded.json")
    path = experiment / f"{role}_expanded.replay.jsonl"
    if result["identity"]["arms"][ARM] != POLICY:
        raise ValueError("Saved expanded_2 parameters differ from the user selection")
    if result["replay_sha256"] != sha256_file(path):
        raise ValueError("Saved expanded replay bytes changed")
    rows = [read_line for read_line in _json_lines(path)]
    if len(rows) != result["images"] or len(rows) != COUNTS[role]:
        raise ValueError("Expanded adoption requires the entire original cohort")
    return result, rows


def _json_lines(path):
    import json

    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def _supplements(prediction):
    return [
        (
            int(prediction["linked_baseline_indices"][index]),
            float(prediction["scores"][index]),
        )
        for index in np.flatnonzero(prediction["is_supplement"])
    ]


def _replay_image(data, role, row, record, margins, labels):
    _, _, current, _, _, _, _ = data.load(role, row)
    ids = np.asarray(record["candidate_ids"], np.int64)
    teacher = {
        int(index): labels.get((record["image_id"], int(index)), "uncertain")
        for index in ids
    }
    formal, side, audit = partition(
        current,
        ids,
        margins,
        teacher,
        record["raw_supplement_scores"],
        POLICY["threshold"],
        POLICY["cap"],
        allow_new=True,
    )
    return current, formal, side, audit


def _margins(features, role, records, adapter):
    result = {}
    for record in records:
        vectors = features.load(role, record)
        ids = np.asarray(record["candidate_ids"], np.int64)
        if not np.array_equal(ids, vectors["ids"]):
            raise ValueError("Saved semantic feature and candidate order differ")
        result[record["image_id"]] = dict(
            zip(
                map(int, ids),
                map(float, _margin(vectors, POLICY, adapter)),
                strict=True,
            )
        )
    return result


def _teacher(data, features, role, margins):
    reviewer = Reviews(data, features)
    jobs, _ = reviewer._jobs(role, margins, POLICY["threshold"], True)
    all_labels = reviewer.labels(role)
    required = {(job["image_id"], job["native_index"]) for job in jobs}
    if not required <= all_labels.keys():
        raise ValueError("Adoption replay lacks a required completed teacher verdict")
    return {key: all_labels[key] for key in sorted(required)}


def _verify_row(record, stored, current, formal, audit):
    if stored["record_sha256"] != digest(record):
        raise ValueError("Expanded adoption catalog record changed")
    if not protected_comparison(current, formal)["exact"]:
        raise ValueError("Expanded adoption altered a native or old dual instance")
    expected = stored["arms"][ARM]
    reproduced = compact(_item(record), _supplements(formal))
    if reproduced != expected["compact"]:
        raise ValueError("Expanded adoption differs from the frozen per-image output")
    # Replay audits contain GT-only credit explanations. Policy decisions do not.
    actual = [{k: e[k] for k in e if k not in ("teacher_requested",)} for e in audit]
    if len(actual) != len(expected["audit"]):
        raise ValueError("Expanded adoption policy decision count differs")
    compared = [{k: e[k] for k in actual[i]} for i, e in enumerate(expected["audit"])]
    if actual != compared:
        raise ValueError("Expanded adoption policy decisions differ from saved replay")
    new = [e for e in audit if e["kind"] == "new" and e["decision"] == "formal"]
    n = int(np.count_nonzero(~current["is_supplement"]))
    start = len(formal["labels"]) - len(new)
    for offset, event in enumerate(new):
        index, destination = event["native_index"], start + offset
        for name in ("masks", "boxes"):
            if not np.array_equal(formal[name][destination], current[name][index]):
                raise ValueError(
                    "New supplement geometry differs from its native source"
                )
        if (
            formal["source"][destination] != "semantic_v3"
            or int(formal["linked_baseline_indices"][destination]) != index
        ):
            raise ValueError("New supplement provenance differs from saved source")
    return reproduced, dict(
        native=n, old_dual=len(record["old_dual_links"]), new_formal=len(new)
    )


def replay(root=ROOT, experiment=EXPERIMENT, marker=MARKER):
    """Reconstruct all 4596 cached images, preserving every old experiment file."""
    root, experiment, marker = map(Path, (root, experiment, marker))
    release, identity = _inputs(root, experiment, marker)
    existing_path = root / "replay.json"
    if existing_path.exists():
        existing = read(existing_path)
        if existing["identity"] != digest(identity) or any(
            sha256_file(root / name) != checksum
            for name, checksum in existing["cohort_receipts"].items()
        ):
            raise ValueError("Completed adoption replay identity changed")
        return existing
    data, collector = Data(experiment), None
    started, cohorts = time.perf_counter(), {}
    try:
        collector = Features(data)
        adapter = TipCacheAdapter.load(release["adapter_checkpoint"])
        for role in COUNTS:
            saved, stored = _saved(experiment, role)
            records = list(data.records(role))
            if [r["image_id"] for r in records] != [r["image_id"] for r in stored]:
                raise ValueError("Expanded adoption changed cohort image order")
            values = _margins(collector, role, records, adapter)
            labels = _teacher(data, collector, role, values)
            if (
                digest(
                    sorted(
                        (image, index, label)
                        for (image, index), label in labels.items()
                    )
                )
                != saved["identity"]["teacher_sha256"]
            ):
                raise ValueError(
                    "Expanded adoption teacher evidence differs from frozen replay"
                )
            lookup = {row["image_id"]: row for row in data.rows(role)}
            compact_rows, audit_rows = [], []
            for record, previous in zip(records, stored, strict=True):
                current, formal, _, audit = _replay_image(
                    data,
                    role,
                    lookup[record["image_id"]],
                    record,
                    values[record["image_id"]],
                    labels,
                )
                result, counts = _verify_row(record, previous, current, formal, audit)
                compact_rows.append(result)
                audit_rows.append(
                    dict(
                        image_id=record["image_id"],
                        formal_sha256=digest(result),
                        protected_exact=True,
                        **counts,
                    )
                )
            curves = evaluate_curves(compact_rows, "mask_ious")
            if curves != saved["candidates"][ARM]["curves"]:
                raise ValueError("Expanded adoption full-cohort AP curves differ")
            cohorts[role] = dict(
                images=len(records),
                per_image_exact=True,
                protected_exact=True,
                curves_exact=True,
                curves=curves,
                instances={
                    key: sum(row[key] for row in audit_rows)
                    for key in ("native", "old_dual", "new_formal")
                },
                replay_rows_sha256=digest(audit_rows),
            )
            immutable(
                root / f"{role}_replay.json",
                dict(identity=digest(identity), **cohorts[role]),
            )
        result = dict(
            status="passed",
            images=sum(c["images"] for c in cohorts.values()),
            cohorts=cohorts,
            identity=digest(identity),
            real_large_model_calls=0,
            gt_used_only_for_evaluation=True,
            seconds=time.perf_counter() - started,
            cohort_receipts={
                f"{role}_replay.json": sha256_file(root / f"{role}_replay.json")
                for role in COUNTS
            },
        )
        immutable(root / "replay.json", result)
        return result
    finally:
        if collector is not None:
            collector.close()
        data.close()


def select_cases(summaries):
    """Choose three fixed images covering new, demoted, old-dual and empty branches."""
    ordered = sorted(summaries, key=lambda row: row["image_id"])
    states = {(0, 0): ()}
    for index, row in enumerate(ordered):
        bits = sum(
            1 << bit
            for bit, key in enumerate(
                ("new_formal", "hard_demoted", "has_old_dual", "empty_candidates")
            )
            if row[key]
        )
        updated = dict(states)
        for (count, mask), indices in states.items():
            if count >= 3 or any(
                ordered[i]["image_sha256"] == row["image_sha256"] for i in indices
            ):
                continue
            key, value = (count + 1, mask | bits), (*indices, index)
            if key not in updated or value < updated[key]:
                updated[key] = value
        states = updated
    eligible = [
        (mask, indices)
        for (count, mask), indices in states.items()
        if count == 3 and mask & 1
    ]
    if not eligible:
        raise ValueError(
            "Three distinct QA images including an actual new formal addition are required"
        )
    mask, indices = min(
        eligible,
        key=lambda value: (
            -value[0].bit_count(),
            -bool(value[0] & 2),
            -bool(value[0] & 4),
            value[1],
        ),
    )
    return [ordered[index] for index in indices], dict(
        new_formal=bool(mask & 1),
        hard_demotion=bool(mask & 2),
        old_dual=bool(mask & 4),
        empty_candidates=bool(mask & 8),
    )


def prepare(root=ROOT, experiment=EXPERIMENT, marker=MARKER):
    """Save model-free expectations for three images under the adopted policy."""
    root, experiment, marker = map(Path, (root, experiment, marker))
    if not marker.exists():
        return dict(status="waiting_for_adoption_marker", real_large_model_calls=0)
    release, identity = _inputs(root, experiment, marker)
    saved, stored = _saved(experiment, "development")
    by_id = {row["image_id"]: row for row in stored}
    data, collector = Data(experiment), None
    try:
        collector = Features(data)
        records = list(data.records("development"))
        adapter = TipCacheAdapter.load(release["adapter_checkpoint"])
        values = _margins(collector, "development", records, adapter)
        labels = _teacher(data, collector, "development", values)
        summaries = []
        for record in records:
            events = by_id[record["image_id"]]["arms"][ARM]["audit"]
            summaries.append(
                dict(
                    image_id=record["image_id"],
                    image_sha256=record["image_sha256"],
                    new_formal=any(
                        e["kind"] == "new" and e["decision"] == "formal" for e in events
                    ),
                    hard_demoted=any(
                        e["kind"] == "existing" and e["decision"] == "supplemental"
                        for e in events
                    ),
                    has_old_dual=bool(record["old_dual_links"]),
                    empty_candidates=not record["candidate_ids"],
                )
            )
        chosen, coverage = select_cases(summaries)
        lookup = {row["image_id"]: row for row in data.rows("development")}
        records = {row["image_id"]: row for row in records}
        cases = []
        for selected in chosen:
            image_id = selected["image_id"]
            row, record = lookup[image_id], records[image_id]
            current, formal, side, audit = _replay_image(
                data, "development", row, record, values[image_id], labels
            )
            _verify_row(record, by_id[image_id], current, formal, audit)
            folder = root / "expected" / image_id.replace("/", "_")
            paths = {
                name: _store_prediction(
                    folder / (name + ".npz"), prediction, (row["height"], row["width"])
                )
                for name, prediction in (
                    ("current", current),
                    ("formal", formal),
                    ("supplemental", side),
                )
            }
            hard = {int(index) for index in record["hard_probabilities"]}
            requested = [
                int(index)
                for index in record["candidate_ids"]
                if int(index) in hard
                or values[image_id][int(index)] > POLICY["threshold"]
            ]
            cases.append(
                dict(
                    selected,
                    image_path=row["image_path"],
                    native_count=record["native_count"],
                    candidate_count=len(record["candidate_ids"]),
                    teacher_requested=sorted(requested),
                    expected=paths,
                )
            )
        manifest = dict(
            schema_version=1,
            role="development",
            images=3,
            policy=POLICY,
            selected_candidate=ARM,
            config_path=str(marker),
            config_sha256=sha256_file(marker),
            identity=digest(identity),
            cases=cases,
            coverage=coverage,
            prediction_gt_used=False,
            real_large_model_calls=0,
        )
        immutable(root / "smoke_manifest.json", manifest)
        return dict(status="prepared", manifest=manifest, real_large_model_calls=0)
    finally:
        if collector is not None:
            collector.close()
        data.close()


def public_command(folder, case):
    """Use the public default dispatch, with no explicit config or GT argument."""
    return [
        sys.executable,
        str(PUBLIC_CLI),
        "--output",
        str(folder),
        case["image_path"],
    ]


def validate_launch(launch, root, folder, case, marker, manifest_sha256):
    """Require an intact successful default CLI launch for the committed output."""
    log = Path(launch.get("log_path") or "missing")
    receipt_path = folder / (case["image_sha256"] + ".json")
    if (
        launch.get("status") != "completed"
        or launch.get("returncode") != 0
        or launch.get("command") != public_command(folder, case)
        or "--config" in launch.get("command", [])
        or launch.get("image_id") != case["image_id"]
        or launch.get("image_sha256") != case["image_sha256"]
        or launch.get("manifest_sha256") != manifest_sha256
        or launch.get("config_sha256") != sha256_file(marker)
        or not log.is_file()
        or not log.resolve().is_relative_to((root / "launches").resolve())
        or launch.get("log_sha256") != sha256_file(log)
        or not receipt_path.is_file()
        or launch.get("prediction_receipt_sha256") != sha256_file(receipt_path)
    ):
        raise ValueError("Default adoption CLI launch provenance changed")


def validate_adoption(receipt, config, marker):
    """Check the release declaration in addition to numerical image parity."""
    review = receipt.get("timing", {}).get("semantic_tiers_v3", {})
    if (
        receipt.get("adoption") != config["adoption"]
        or receipt.get("selection_sha256") != sha256_file(marker)
        or review.get("adoption") != config["adoption"]["basis"]
        or review.get("policy") != POLICY
        or review.get("config_sha256") != sha256_file(marker)
    ):
        raise ValueError("Default semantic adoption declaration differs from release")


def smoke(root=ROOT, experiment=EXPERIMENT, marker=MARKER):
    """Explicitly run three real images through the newly adopted default CLI."""
    root, experiment, marker = map(Path, (root, experiment, marker))
    with exclusive(experiment / "run.lock"), exclusive(root / "smoke.lock"):
        prepared = prepare(root, experiment, marker)
        if prepared["status"] != "prepared":
            return prepared
        manifest = prepared["manifest"]
        replay_path = root / "replay.json"
        verified = read(replay_path) if replay_path.exists() else {}
        if (
            verified.get("status") != "passed"
            or verified.get("identity") != manifest["identity"]
            or verified.get("images") != sum(COUNTS.values())
            or any(
                sha256_file(root / name) != checksum
                for name, checksum in verified.get("cohort_receipts", {}).items()
            )
            or len(verified.get("cohort_receipts", {})) != len(COUNTS)
        ):
            raise ValueError("Complete 4596-image replay must pass before real QA")
        config = _release(marker)
        cache = Path(config["teacher_cache_root"])
        session = dict(
            manifest_sha256=sha256_file(root / "smoke_manifest.json"),
            config_sha256=sha256_file(marker),
            teacher_cache_initially_empty=True,
        )
        if (
            not (root / "smoke_session.json").exists()
            and cache.exists()
            and any(p.is_file() for p in cache.rglob("*"))
        ):
            raise ValueError(
                "First adoption QA must start with an independent empty teacher cache"
            )
        immutable(root / "smoke_session.json", session)
        folder, launches = root / "predictions", root / "launches"
        launches.mkdir(parents=True, exist_ok=True)
        cases = []
        for case in manifest["cases"]:
            cached = completed_output(folder, case, marker)
            reused = cached is not None
            stem = case["image_sha256"]
            previous = sorted(launches.glob(stem + "_*.json"))
            if cached is None:
                attempt = len(previous) + 1
                launch_path = launches / f"{stem}_{attempt:03d}.json"
                log = launches / f"{stem}_{attempt:03d}.log"
                command = public_command(folder, case)
                launch = dict(
                    command=command,
                    image_id=case["image_id"],
                    image_sha256=stem,
                    manifest_sha256=session["manifest_sha256"],
                    config_sha256=session["config_sha256"],
                    started_utc=datetime.now(timezone.utc).isoformat(),
                    status="running",
                )
                atomic_json(launch_path, launch)
                started = time.perf_counter()
                with log.open("x", encoding="utf-8") as stream:
                    process = subprocess.run(
                        command, stdout=stream, stderr=subprocess.STDOUT, check=False
                    )
                launch.update(
                    status="completed" if process.returncode == 0 else "cli_failed",
                    returncode=process.returncode,
                    seconds=time.perf_counter() - started,
                    log_path=str(log),
                    log_sha256=sha256_file(log),
                )
                receipt_path = folder / (stem + ".json")
                if process.returncode == 0 and receipt_path.is_file():
                    launch["prediction_receipt_sha256"] = sha256_file(receipt_path)
                atomic_json(launch_path, launch)
                if process.returncode:
                    result = dict(
                        status="failed",
                        passed=False,
                        image_id=case["image_id"],
                        failed_launch=str(launch_path),
                        completed_cases=cases,
                    )
                    atomic_json(
                        root
                        / f"smoke_failed_{len(list(root.glob('smoke_failed_*.json')))+1:03d}.json",
                        result,
                    )
                    return result
                cached = completed_output(folder, case, marker)
                if cached is None:
                    raise ValueError(
                        "Successful default CLI did not commit formal and sidecar outputs"
                    )
            elif not previous:
                raise ValueError(
                    "Existing default QA output lacks an isolated CLI launch receipt"
                )
            if reused:
                successes = [
                    path
                    for path in previous
                    if read(path).get("status") == "completed"
                    and read(path).get("returncode") == 0
                ]
                if not successes:
                    raise ValueError("Default QA output has no successful CLI launch")
                launch_path = successes[-1]
            validate_launch(
                read(launch_path),
                root,
                folder,
                case,
                marker,
                session["manifest_sha256"],
            )
            formal, side, receipt = cached
            validate_adoption(receipt, config, marker)
            exact = {
                name: array_comparison(
                    load_prediction(Path(case["expected"][name]["path"])), pred
                )
                for name, pred in (("formal", formal), ("supplemental", side))
            }
            protected = protected_comparison(
                load_prediction(Path(case["expected"]["current"]["path"])), formal
            )
            calls = validate_receipt(receipt, case, config, cache)
            passed = (
                all(value["exact"] for value in exact.values())
                and protected["exact"]
                and calls["passed"]
            )
            cases.append(
                dict(
                    image_id=case["image_id"],
                    passed=passed,
                    arrays=exact,
                    protected=protected,
                    real_calls=calls,
                    reused_output=reused,
                    prediction_receipt_sha256=sha256_file(folder / (stem + ".json")),
                )
            )
        result = dict(
            status="passed" if all(c["passed"] for c in cases) else "failed",
            passed=all(c["passed"] for c in cases),
            images=len(cases),
            cases=[
                {key: value for key, value in case.items() if key != "reused_output"}
                for case in cases
            ],
            manifest_sha256=session["manifest_sha256"],
            default_entry=True,
            explicit_config_used=False,
            gt_used=False,
        )
        attempt = len(list(root.glob("smoke_attempt_*.json"))) + 1
        atomic_json(
            root / f"smoke_attempt_{attempt:03d}.json",
            dict(result, execution_observations=cases),
        )
        if result["passed"]:
            immutable(root / "smoke.json", result)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", nargs="?", choices=("prepare", "replay", "smoke"), default="prepare"
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--experiment", type=Path, default=EXPERIMENT)
    parser.add_argument("--marker", type=Path, default=MARKER)
    args = parser.parse_args()
    result = globals()[args.command](args.root, args.experiment, args.marker)
    print(result["status"], flush=True)
    if result["status"] == "failed":
        raise SystemExit(1)
