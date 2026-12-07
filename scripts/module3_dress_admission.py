"""Run the Stage 2 weighted admission experiment after the Stage 1 score rewrite."""

import argparse
from collections import Counter
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from multimodal_ecommerce.dress_admission import admit_supplements
from multimodal_ecommerce.dress_admission_evaluation import admission_row, evaluate_admission
from multimodal_ecommerce.dress_admission_study import AdmissionInputs
from multimodal_ecommerce.dress_guard_model import GEOMETRY_FEATURES
from multimodal_ecommerce.dress_guard_release import CURRENT_GUARD, load_guard_release
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_rank_calibration import margin_scores
from multimodal_ecommerce.dress_rank_evaluation import RECOVERED, apply_rank_scores
from multimodal_ecommerce.grounded_segmentation import digest, gt_arrays, iter_rows, mapped_row, verify_input
from multimodal_ecommerce.segmentation import sha256_file


ROOT = Path("artifacts/module3_dress_admission_v1")
RANK = Path("artifacts/module3_dress_rank_v1")
METRICS = ("ap", "ap50", "ap75")
METHODS = ("weighted", "weighted_with_geometry")
CUTOFFS = (0., .05, .10, .15, .20, .30)
MIN_PRECISION = .8
SHAPE_FIELDS = ("mask_image_height", "mask_aspect", "narrowest_waist", "waist_to_torso", "empty_row_ratio")
REPLAY = {"formal": "historical_formal", "confirmation": "historical_confirmation"}
ROLE_COUNTS = {"calibration": 1000, "development": 500, "formal": 5000,
               "confirmation": 1000, "independent": 1000}


def _protocol(root):
    rank = read(RANK / "result.json")
    if (rank["status"] != "passed" or rank["candidate"] != "margin"
            or rank["baseline_release_sha256"] != sha256_file(CURRENT_GUARD)):
        raise ValueError("Stage 2 requires the confirmed Stage 1 margin policy and its original release")
    for split, stage in rank["stages"].items():
        if sha256_file(RANK / "evaluation" / f"{split}.json") != stage["evidence_sha256"]:
            raise ValueError("Stage 1 baseline evidence changed: " + split)
    files = [*sorted(Path("scripts").glob("module3_dress_admission*.py")),
             *sorted(Path("src/multimodal_ecommerce").glob("dress_admission*.py")),
             RANK / "result.json", RANK / "decision.json",
             RANK / "subsets/calibration.jsonl", CURRENT_GUARD,
             root / "inputs/calibration/summary.json",
             root / "subsets/confirmation_manifest.json", root / "subsets/confirmation.jsonl"]
    value = dict(stage=2, equal_weight=.5, minimum_total_precision=MIN_PRECISION,
                 cutoffs=list(CUTOFFS), methods=list(METHODS), ground_truth_for_inference=False,
                 baseline="frozen_stage_1_margin", upstream="current_containment",
                 evidence={str(f): sha256_file(f) for f in files})
    path = root / "protocol.json"
    if path.is_file():
        if read(path) != value:
            raise ValueError("Stage 2 protocol or frozen dependency changed")
    else:
        atomic_json(path, value)
    return value


def _recipes():
    return {f"{method}@{cutoff:.2f}": dict(method=method, cutoff=cutoff)
            for method in METHODS for cutoff in CUTOFFS}


def _baseline(item, thresholds):
    previous = item.legacy
    selected = previous["is_supplement"]
    local_lookup = {index: i for i, index in enumerate(item.indices)}
    local = [local_lookup[i] for i in previous["linked_baseline_indices"][selected]]
    return apply_rank_scores(previous, margin_scores(
        previous["scores"][selected], item.probabilities[local], thresholds,
    ))


def _scenario(source, item, recipes, include_trace):
    row = item.row
    image_id = row["image_id"]
    baseline = _baseline(item, source.thresholds)
    verify_input(row)
    gt = gt_arrays(mapped_row(row))
    raw_scores = margin_scores(item.scores, item.probabilities, source.thresholds)
    arrays, paired = {}, {}
    if include_trace:
        strict = {}
        retained = set(baseline["linked_baseline_indices"][baseline["is_supplement"]])
        for index, passed, kept in zip(item.indices, item.head_pass, item.head_allow, strict=True):
            if index in retained:
                stage = "strict_retained"
            elif not passed.any():
                stage = "strict_both_below_threshold"
            elif not passed.all():
                stage = "strict_one_below_threshold"
            elif not kept.all():
                stage = "strict_single_verifier_dedup_or_quota"
            else:
                stage = "strict_joint_dedup_or_containment"
            strict[int(index)] = stage
        geometry_cases = {}
    for name, recipe in recipes.items():
        candidate, trace = admit_supplements(
            baseline, item.raw, item.indices, item.probabilities, source.thresholds, raw_scores,
            cutoff=recipe["cutoff"], geometry_guard=recipe["method"] == METHODS[1],
            max_supplements=source.study.config["max_supplements"],
            dress_dedup_iou=source.study.config["dress_dedup_iou"],
        )
        signature = tuple(candidate["linked_baseline_indices"][len(baseline["labels"]):])
        if signature not in arrays:
            arrays[signature] = admission_row(image_id, item.base, baseline, candidate, gt)
        paired[name] = arrays[signature]
        if include_trace:
            for decision in trace:
                idx = decision["local_id"]
                decision["strict_stage"] = strict[idx]
                if decision["reason"] == "geometry_guard":
                    if idx not in geometry_cases:
                        geometry_cases[idx] = _geometry_match(item, gt, idx)
                    decision["geometry_match"] = geometry_cases[idx]
            paired[name] = dict(paired[name], trace=trace)
    return paired


def _geometry_match(item, gt, index):
    from module3_class_regression import _mask_overlaps

    position = np.flatnonzero(item.indices == index).item()
    shape = dict(zip(GEOMETRY_FEATURES, item.shape_features[position].tolist(), strict=True))
    record = dict(dress_iou=0., shape_features={key: shape[key] for key in SHAPE_FIELDS})
    labels, masks, _ = gt
    dresses = np.flatnonzero(labels == 3)
    if not len(dresses):
        return record
    overlap = _mask_overlaps(item.raw["masks"][index:index + 1], masks[dresses])[0]
    j = int(np.argmax(overlap))
    record["dress_iou"] = float(overlap[j])
    if overlap[j] >= .5:
        target = item.row["objects"][dresses[j]]
        record.update(category=target["category_name"], occlusion=target.get("occlusion"),
                      viewpoint=target.get("viewpoint"), image_height_fraction=target["bbox"][3] / item.row["height"])
    return record


def _rows(source, root, role):
    if role == "calibration":
        rows = list(iter_rows(RANK / "subsets/calibration.jsonl"))
        def reader(row):
            return source.calibration(row, root)
    elif role == "independent":
        from multimodal_ecommerce.dress_admission_confirmation import load_confirmation

        rows = list(iter_rows(root / "subsets/confirmation.jsonl"))
        def reader(row):
            return load_confirmation(root, row)
    else:
        rows = source.study.rows[role]
        if role == "development":
            reader = source.development
        else:
            def reader(row):
                return source.historical(role, row)
    if (len(rows) != ROLE_COUNTS[role] or len({r["image_id"] for r in rows}) != len(rows)
            or any(row["split"] != "validation" for row in rows)):
        raise ValueError("Stage 2 input is not the frozen validation cohort: " + role)
    return rows, reader


def _measure(root, role, armpacks, *, reference=None):
    arms = {}
    decisions = {}
    for name, pairs in armpacks.items():
        result = evaluate_admission(pairs, min_precision=MIN_PRECISION)
        outcomes, strict_counts, accepted_from, geometry_matches = Counter(), Counter(), Counter(), []
        for pair in pairs:
            accepted = {item["linked_baseline_instance"]: item["outcome"] for item in pair["additional"]}
            for decision in pair.get("trace", []):
                reason, strict = decision["reason"], decision["strict_stage"]
                outcomes[reason] += 1
                strict_counts[strict] += 1
                if decision["local_id"] in accepted:
                    correctness = "correct" if accepted[decision["local_id"]] in RECOVERED else "false"
                    accepted_from[(strict, correctness)] += 1
                if reason == "geometry_guard":
                    geometry_matches.append(dict(image_id=pair["image_id"], **decision))
        if reference is not None:
            if result["baseline"]["metrics"]["per_class"] != reference["metrics"]["per_class"]:
                raise ValueError("Reconstructed baseline differs from sealed Stage 1 scores: " + role)
            if result["baseline"]["recovery"] != reference["recovery"]:
                raise ValueError("Reconstructed baseline differs from sealed Stage 1 recovery: " + role)
        arms[name] = result
        if outcomes:
            decisions[name] = dict(weighted=dict(outcomes), baseline=dict(strict_counts),
                extra_acceptance_by_baseline_gate={f"{gate}/{outcome}": count
                                                   for (gate, outcome), count in accepted_from.items()},
                geometry_veto_matches=geometry_matches)
    payload = dict(role=role, arms=arms, decisions=decisions)
    atomic_json(root / "evaluation" / f"{role}.json", payload)
    return payload


def _collect(source, root, role, recipes, *, shard=0, workers=1, include_trace=False,
             previous=None, checkpoint=None):
    rows, reader = _rows(source, root, role)
    armpacks = {key: [] for key in recipes}
    assigned = rows[shard::workers]
    done = 0
    if previous:
        done = len(previous)
        if len(recipes) != 1 or [pair["image_id"] for pair in previous] != [
            row["image_id"] for row in assigned[:done]
        ]:
            raise ValueError("The replay checkpoint no longer matches its manifest shard")
        armpacks[next(iter(recipes))] = previous
    for number, row in enumerate(assigned[done:], done + 1):
        value = reader(row)
        packed = _scenario(source, value, recipes, include_trace=include_trace)
        for name in recipes:
            armpacks[name].append(packed[name])
        if number % 100 == 0 or number == len(assigned):
            if checkpoint is not None:
                checkpoint(armpacks)
            print("ADMISSION_REPLAY", role, shard, number, len(assigned), flush=True)
    return armpacks


def _calibration_selected(payload):
    results = payload["arms"]
    recipes = _recipes()
    selected = {}
    for method in METHODS:
        names = [k for k, v in recipes.items() if v["method"] == method]
        eligible = [k for k in names if results[k]["gate"]["checks"]["total_supplement_precision"]
                    and results[k]["gate"]["checks"]["more_true_recoveries"]]

        def key(name):
            result = results[name]
            extra = result["additional"]["recovery"]
            total_precision = result["candidate"]["recovery"]["incremental_precision"]
            if eligible:
                return extra["recovered"], total_precision, -extra["added"], recipes[name]["cutoff"]
            if extra["recovered"]:
                return 1, total_precision, extra["recovered"], recipes[name]["cutoff"]
            return 0, total_precision, -extra["added"], recipes[name]["cutoff"]

        name = max(eligible or names, key=key)
        selected[method] = dict(recipes[name], calibration_supported=bool(eligible), grid_arm=name)
    return selected


def calibrate(source, root):
    result = _measure(root, "calibration", _collect(source, root, "calibration", _recipes(), include_trace=True))
    fixed = _calibration_selected(result)
    atomic_json(root / "thresholds.json", dict(recipes=fixed,
        protocol_sha256=sha256_file(root / "protocol.json"),
        evidence_sha256=sha256_file(root / "evaluation/calibration.json")))
    print("ADMISSION_FIXED_THRESHOLDS", fixed, flush=True)


def _selected_recipes(root):
    thresholds = read(root / "thresholds.json")
    if (thresholds["protocol_sha256"] != sha256_file(root / "protocol.json")
            or thresholds["evidence_sha256"] != sha256_file(root / "evaluation/calibration.json")):
        raise ValueError("Fixed thresholds do not match calibration evidence")
    return thresholds["recipes"]


def _reference(role):
    name = "development" if role == "development" else REPLAY[role]
    return read(RANK / "evaluation" / f"{name}.json")["results"]["margin"]


def develop(source, root):
    fixed = _selected_recipes(root)
    result = _measure(root, "development", _collect(source, root, "development", fixed, include_trace=True),
                      reference=_reference("development"))
    arms = result["arms"]
    passing = [name for name in fixed if arms[name]["gate"]["passed"]]

    def key(name):
        value = arms[name]
        new = value["candidate"]["metrics"]["per_class"]["3"]
        return (value["additional"]["recovery"]["recovered"], *(new[k] for k in METRICS),
                value["candidate"]["recovery"]["incremental_precision"])

    winner = max(passing, key=key, default=None)
    decision = dict(winner=winner, recipe=fixed.get(winner),
                    evidence={name: sha256_file(root / name) for name in (
                        "protocol.json", "thresholds.json", "evaluation/development.json")})
    atomic_json(root / "decision.json", decision)
    print("ADMISSION_WINNER", winner, flush=True)


def _chosen(root):
    decision = read(root / "decision.json")
    if any(sha256_file(root / name) != sha for name, sha in decision["evidence"].items()):
        raise ValueError("Stage 2 decision evidence changed")
    if decision["winner"] is None:
        raise ValueError("Stage 2 development has no eligible candidate")
    return decision


def _history_worker(source, root, role, shard, workers):
    from module3_grounded_prompt import exclusive

    decision = _chosen(root)
    winner = decision["winner"]
    path = root / "replay" / role / f"shard_{shard}.json"
    lineage = digest(dict(role=role, shard=shard, workers=workers,
                          decision=sha256_file(root / "decision.json")))
    path.parent.mkdir(parents=True, exist_ok=True)
    with exclusive(path.with_suffix(".lock")):
        previous = None
        if path.exists():
            saved = read(path)
            if saved["lineage"] != lineage:
                raise ValueError("Historical replay shard parameters changed")
            previous = saved["rows"]

        def checkpoint(packs):
            atomic_json(path, dict(lineage=lineage, rows=packs[winner]))

        _collect(source, root, role, {winner: decision["recipe"]}, shard=shard, workers=workers,
                 include_trace=True, previous=previous, checkpoint=checkpoint)


def replay(source, root, workers):
    decision = _chosen(root)
    winner = decision["winner"]
    historical = {}
    for role in REPLAY:
        directory = root / "replay" / role
        directory.mkdir(parents=True, exist_ok=True)
        processes = []
        try:
            for shard in range(workers):
                with (directory / f"worker_{shard}.log").open("a", encoding="utf-8") as handle:
                    process = subprocess.Popen([sys.executable, __file__, "history-worker", "--output", str(root),
                                                "--role", role, "--shard", str(shard), "--workers", str(workers)],
                                               stdout=handle, stderr=subprocess.STDOUT)
                processes.append(process)
            while True:
                codes = [process.poll() for process in processes]
                if any(code not in (None, 0) for code in codes):
                    raise RuntimeError(f"Historical replay failed with exit codes {codes}. See {directory}")
                if all(code == 0 for code in codes):
                    break
                time.sleep(1)
        finally:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
        pairs = [row for shard in range(workers) for row in read(directory / f"shard_{shard}.json")["rows"]]
        if len(pairs) != ROLE_COUNTS[role]:
            raise ValueError("Incomplete Stage 2 historical replay: " + role)
        outcome = _measure(root, role, {winner: pairs}, reference=_reference(role))
        gate = outcome["arms"][winner]["gate"]
        historical[role] = dict(gate=gate, evidence_sha256=sha256_file(root / "evaluation" / f"{role}.json"))
        print("ADMISSION_HISTORY", role, gate, flush=True)
    atomic_json(root / "replay.json", dict(winner=winner, historical=historical,
                                          decision_sha256=sha256_file(root / "decision.json")))


def confirmation_eligible(root):
    value = read(root / "replay.json")
    decision = _chosen(root)
    if (value["decision_sha256"] != sha256_file(root / "decision.json")
            or value["winner"] != decision["winner"] or set(value["historical"]) != set(REPLAY)):
        raise ValueError("Historical comparison is not bound to the selected Stage 2 recipe")
    for name, stage in value["historical"].items():
        if stage["evidence_sha256"] != sha256_file(root / "evaluation" / f"{name}.json"):
            raise ValueError("Historical comparison changed: " + name)
    # Historical precision is reported on both cohorts. The explicit 80% release
    # decision is made on the fresh independent cohort.
    formal = value["historical"]["formal"]["gate"]["checks"]
    return all(formal[key] for key in ("protected_metrics_exact", "dress_ap_improved",
                                      "dress_ap50_retained", "dress_ap75_retained", "more_true_recoveries"))


def confirm(source, root):
    if not confirmation_eligible(root):
        raise ValueError("Historical 5000-image replay does not support independent confirmation")
    decision = _chosen(root)
    name = decision["winner"]
    payload = _measure(root, "independent", _collect(
        source, root, "independent", {name: decision["recipe"]}, include_trace=True,
    ))
    print("ADMISSION_CONFIRMED", payload["arms"][name]["gate"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("calibrate", "develop", "history-worker", "replay", "confirm"))
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--role", choices=REPLAY, default="formal")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if not 0 <= args.shard < args.workers:
        parser.error("Invalid worker assignment")
    (args.output / "evaluation").mkdir(parents=True, exist_ok=True)
    _protocol(args.output)
    _, study, _ = load_guard_release()
    source = AdmissionInputs(study)
    if args.command == "history-worker":
        _history_worker(source, args.output, args.role, args.shard, args.workers)
    elif args.command == "replay":
        replay(source, args.output, args.workers)
    else:
        {"calibrate": calibrate, "develop": develop, "confirm": confirm}[args.command](source, args.output)


if __name__ == "__main__":
    main()
