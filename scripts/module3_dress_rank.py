"""Stage 1 experiment: calibrate only existing dress supplement scores."""

import argparse
from pathlib import Path

import numpy as np

from multimodal_ecommerce.dress_guard_release import CURRENT_GUARD, load_guard_release
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_rank_calibration import fit_platt, margin_scores, platt_scores
from multimodal_ecommerce.dress_rank_evaluation import evaluate, stage1_gate
from multimodal_ecommerce.dress_rank_study import (
    calibration_inputs, compact_row, development_rows, historical_rows, score_inputs,
)
from multimodal_ecommerce.grounded_segmentation import digest, iter_rows
from multimodal_ecommerce.segmentation import sha256_file


DEFAULT = Path("artifacts/module3_dress_rank_v1")
METRICS = ("ap", "ap50", "ap75")
LEGACY = {"formal": "candidate", "confirmation": "candidate"}


def _thresholds(study):
    protocol = read(study.reference.root / "protocol.json")
    return [item["threshold"] for item in protocol["models"]]


def _dev(root, study):
    path = root / "development_rows.json"
    frozen = study.root / "evaluation/development/metrics.json"
    identity = sha256_file(frozen)
    if not path.is_file():
        rows = list(development_rows(study))
        atomic_json(path, dict(rows=rows, input_metrics_sha256=identity,
                               feature_source="verified_existing_frozen_verifier_caches"))
    blob = read(path)
    if blob["input_metrics_sha256"] != identity or len(blob["rows"]) != 500:
        raise ValueError("Development cache does not match the sealed comparison")
    return blob["rows"]


def _fresh(root, split, thresholds):
    from multimodal_ecommerce.dress_rank_capture import capture_protocol, load_capture

    manifest = root / "subsets" / f"{split}.jsonl"
    rows = list(iter_rows(manifest))
    if len(rows) != 1000 or len({row["image_id"] for row in rows}) != 1000:
        raise ValueError("The reserved manifest must contain exactly 1000 unique images")
    directory = root / "fresh" / split
    protocol = read(directory / "protocol.json")
    expected, _, _ = capture_protocol(root, split, protocol["workers"])
    summary = read(directory / "summary.json")
    if (expected != protocol or summary["capture_identity"] != digest(protocol)
            or summary["images"] != len(rows) or summary["baseline_calls"]["dino"] != len(rows)):
        raise ValueError("Fresh prediction capture does not match its completed protocol")
    receipts = []
    for row in rows:
        prediction, receipt = load_capture(root, split, row)
        if receipt["role"] != split or receipt["historical_prediction_reused"]:
            raise ValueError("Fresh capture used data from another run")
        receipts.append(receipt)
        if not np.array_equal(prediction["verifier_thresholds"], thresholds):
            raise ValueError("Fresh verifier thresholds changed")
        n = np.count_nonzero(~prediction["is_supplement"])
        if not np.array_equal(np.flatnonzero(prediction["is_supplement"]),
                              np.arange(n, len(prediction["labels"]))):
            raise ValueError("Fresh candidate no longer has the fixed native prefix")
        base = {key: prediction[key][:n] for key in ("boxes", "labels", "masks", "scores")}
        yield compact_row(row, base, prediction, prediction["verifier_probabilities"])
    if digest(receipts) != summary["receipts_digest"]:
        raise ValueError("Fresh capture receipts changed")


def _variants(rows, thresholds, names, calibration=None):
    inputs = [score_inputs(row) for row in rows]
    values = {}
    for name in names:
        if name == "margin":
            values[name] = [margin_scores(old, probabilities, thresholds) for old, probabilities in inputs]
        elif name == "platt":
            values[name] = [platt_scores(old, probabilities, thresholds, calibration)
                            for old, probabilities in inputs]
        else:
            raise ValueError("Unknown frozen score rule: " + name)
    return values


def _stage(root, stage, rows, thresholds, names, calibration=None, reference=None):
    results = evaluate(rows, _variants(rows, thresholds, names, calibration))
    if reference is not None:
        expected = read(reference[0])[reference[1]]
        if results["baseline"]["metrics"]["per_class"] != expected["per_class"]:
            raise ValueError("Score-only replay differs from the original sealed baseline")
    gates = {name: stage1_gate(results["baseline"], results[name]) for name in names}
    output = dict(images=len(rows), results=results, gates=gates)
    atomic_json(root / "evaluation" / f"{stage}.json", output)
    print("RANK_STAGE", stage, len(rows), {k: v["passed"] for k, v in gates.items()}, flush=True)
    return output


def _fit(root, thresholds):
    path = root / "calibration.json"
    manifest_sha = sha256_file(root / "subsets/calibration.jsonl")
    if path.is_file():
        result = read(path)
        if result["manifest_sha256"] != manifest_sha or result["calibration_images"] != 1000:
            raise ValueError("Existing score calibration differs from the sealed calibration manifest")
        return result
    rows = list(_fresh(root, "calibration", thresholds))
    result = fit_platt(*calibration_inputs(rows), thresholds)
    result["calibration_images"] = len(rows)
    result["manifest_sha256"] = manifest_sha
    atomic_json(path, result)
    return result


def _decision(study, root):
    decision = read(root / "decision.json")
    if decision["baseline_release_sha256"] != sha256_file(CURRENT_GUARD):
        raise ValueError("The candidate baseline release changed")
    if any(sha256_file(Path(name)) != sha for name, sha in decision["evidence"].items()):
        raise ValueError("Rank development decision no longer matches its evidence")
    if _thresholds(study) != decision["thresholds"]:
        raise ValueError("Frozen verifier thresholds changed")
    return decision


def _chosen(study, root):
    decision = _decision(study, root)
    if not decision["winner"]:
        raise ValueError("No fixed eligible score calibration can advance")
    return decision


def develop(root, study, thresholds):
    if (root / "decision.json").is_file():
        print("RANK_WINNER", _decision(study, root)["winner"], flush=True)
        return
    calibration = _fit(root, thresholds)
    status = calibration["status"]
    rows = _dev(root, study)
    names = ["margin"] + (["platt"] if status == "fitted" else [])
    output = _stage(root, "development", rows, thresholds, names, calibration,
                    (study.root / "evaluation/development/metrics.json", "containment"))
    passing = [name for name in names if output["gates"][name]["passed"]]
    winner = max(passing, key=lambda name: tuple(
        output["results"][name]["metrics"]["per_class"]["3"][metric]
        for metric in ("ap", "ap75", "ap50")), default=None)
    files = [root / "protocol.json", root / "evaluation/development.json", root / "development_rows.json",
             root / "fresh/calibration/summary.json", root / "subsets/independence_audit.json",
             root / "calibration.json", root / "subsets/manifest.json",
             root / "subsets/calibration.jsonl", root / "subsets/confirmation.jsonl",
             Path(__file__), *sorted(Path("src/multimodal_ecommerce").glob("dress_rank_*.py"))]
    decision = dict(winner=winner, thresholds=thresholds, calibration_status=status,
                    evidence={str(file): sha256_file(file) for file in files},
                    baseline_release_sha256=sha256_file(CURRENT_GUARD))
    atomic_json(root / "decision.json", decision)
    print("RANK_WINNER", winner, flush=True)


def replay(root, study, thresholds):
    decision = _chosen(study, root)
    calibration = read(root / "calibration.json")
    comparisons = {}
    for split, arm in LEGACY.items():
        rows = list(historical_rows(study, split))
        name = f"historical_{split}"
        outcome = _stage(root, name, rows, thresholds, [decision["winner"]], calibration,
                         (study.root / "evaluation" / split / "metrics.json", arm))
        comparisons[split] = dict(passed=outcome["gates"][decision["winner"]]["passed"],
                                  evidence_sha256=sha256_file(root / "evaluation" / f"{name}.json"))
    atomic_json(root / "replay.json", dict(winner=decision["winner"], stages=comparisons,
                                          decision_sha256=sha256_file(root / "decision.json")))


def confirmation_eligible(root):
    evidence = read(root / "replay.json")
    if (evidence["decision_sha256"] != sha256_file(root / "decision.json")
            or set(evidence["stages"]) != set(LEGACY)):
        raise ValueError("Historical score replay differs from the frozen decision")
    for split, result in evidence["stages"].items():
        path = root / "evaluation" / f"historical_{split}.json"
        if sha256_file(path) != result["evidence_sha256"]:
            raise ValueError("Historical replay result changed: " + split)
        if not result["passed"]:
            return False
    return True


def confirm(root, study, thresholds):
    decision = _chosen(study, root)
    winner = decision["winner"]
    if not confirmation_eligible(root):
        raise ValueError("The frozen rank candidate failed historical replay")
    rows = list(_fresh(root, "confirmation", thresholds))
    _stage(root, "independent_confirmation", rows, thresholds, [winner],
           read(root / "calibration.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("pilot", "develop", "replay", "confirm"))
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    root = args.output
    (root / "evaluation").mkdir(parents=True, exist_ok=True)
    _, study, decision = load_guard_release()
    if decision["winner"] != "containment":
        raise ValueError("Stage 1 requires the adopted containment candidate")
    thresholds = _thresholds(study)
    if args.command == "pilot":
        _stage(root, "development_pilot", _dev(root, study), thresholds, ["margin"], reference=(
            study.root / "evaluation/development/metrics.json", "containment"))
    else:
        {"develop": develop, "replay": replay, "confirm": confirm}[args.command](root, study, thresholds)


if __name__ == "__main__":
    main()
