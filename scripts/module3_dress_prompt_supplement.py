"""Evaluate a single isolated dress prompt pass against the Stage 1 baseline."""

import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from module3_dress_admission import _baseline
from multimodal_ecommerce.dress_admission_study import AdmissionInputs
from multimodal_ecommerce.dress_guard_release import CURRENT_GUARD, load_guard_release
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_prompt_supplement import append_prompt_supplements
from multimodal_ecommerce.dress_prompt_supplement_capture import load_capture
from multimodal_ecommerce.dress_prompt_supplement_evaluation import (
    evaluate_prompt_supplements, prompt_supplement_row,
)
from multimodal_ecommerce.grounded_segmentation import digest, gt_arrays, iter_rows, mapped_row, verify_input
from multimodal_ecommerce.segmentation import sha256_file


ROOT = Path("artifacts/module3_dress_prompt_supplement_v1")
RANK = Path("artifacts/module3_dress_rank_v1")
ADMISSION = Path("artifacts/module3_dress_admission_v1")
PHRASES = ("long dress", "one-piece gown", "short dress")
CONFIDENCE_GRID = (.25, .35, .45, .55, .65)
MIN_PRECISION = .80
KNOWN = {"development": (500, "development"), "formal": (5000, "historical_formal"),
         "confirmation": (1000, "historical_confirmation")}
METHODS = {"dress_dedup": (False, 1), "novel": (True, 1), "novel_two_phrases": (True, 2)}


def recipes():
    return {f"{method}@{threshold:.2f}": dict(min_confidence=threshold, novel_only=novel_only,
            min_phrase_votes=votes) for method, (novel_only, votes) in METHODS.items()
            for threshold in CONFIDENCE_GRID}


def seal_protocol(root):
    rank = read(RANK / "result.json")
    if (rank["status"] != "passed" or rank["candidate"] != "margin"
            or rank["baseline_release_sha256"] != sha256_file(CURRENT_GUARD)):
        raise ValueError("The adopted dual-verifier release and passed Stage 1 scores are required")
    if read(ADMISSION / "result.json")["adoption"] != "experiment_only":
        raise ValueError("The Stage 2 admission disposition differs from this comparison")
    for role, evidence in rank["stages"].items():
        path = RANK / "evaluation" / f"{role}.json"
        if sha256_file(path) != evidence["evidence_sha256"]:
            raise ValueError("The Stage 1 comparison changed: " + role)
    sources = [*sorted(Path("scripts").glob("module3_dress_prompt_supplement*.py")),
               *sorted(Path("src/multimodal_ecommerce").glob("dress_prompt_supplement*.py")),
               RANK / "result.json", RANK / "decision.json", ADMISSION / "result.json", CURRENT_GUARD,
               root / "subsets/confirmation.jsonl", root / "subsets/confirmation_manifest.json"]
    protocol = dict(stage=3, baseline="strict_dual_containment_with_stage_1_margin", phrases=list(PHRASES),
                    image_trigger="every_image", supplemental_forward_count=1, recipes=recipes(),
                    min_total_precision=MIN_PRECISION, selection_roles=["development"],
                    eligible_requires_novel_filter=True,
                    evidence={str(f): sha256_file(f) for f in sources})
    path = root / "protocol.json"
    if path.exists():
        if read(path) != protocol:
            raise ValueError("The Stage 3 evaluation protocol changed")
    else:
        atomic_json(path, protocol)
    return protocol


def _chosen(root):
    path = root / "decision.json"
    if not path.exists():
        return None
    decision = read(path)
    for name, checksum in decision["evidence"].items():
        if sha256_file(root / name) != checksum:
            raise ValueError("The frozen Stage 3 decision no longer matches: " + name)
    return decision


def capture_eligible(root, split):
    root = Path(root)
    if split == "development":
        return True
    decision = _chosen(root)
    if decision is None or decision["winner"] is None:
        return False
    seal_protocol(root)
    if split in ("formal", "confirmation"):
        return True
    path = root / "replay.json"
    if split != "independent" or not path.exists():
        return False
    replay = read(path)
    if replay["decision_sha256"] != sha256_file(root / "decision.json"):
        raise ValueError("Stage 3 replay no longer matches the development winner")
    for role, item in replay["stages"].items():
        if sha256_file(root / "evaluation" / f"{role}.json") != item["evidence_sha256"]:
            raise ValueError("Stage 3 historical result changed: " + role)
    return replay["stages"]["formal"]["passed"]


def _compact(item, baseline, proposals, options, config):
    row = item.row
    verify_input(row)
    gt = gt_arrays(mapped_row(row))
    paired, memo, audit = {}, {}, {}
    for name, option in options.items():
        candidate, trace = append_prompt_supplements(
            baseline, proposals, **option, max_supplements=config["max_supplements"],
            dress_dedup_iou=config["dress_dedup_iou"],
        )
        signature = tuple(candidate["source_indices"][len(baseline["labels"]):])
        if signature not in memo:
            memo[signature] = prompt_supplement_row(row["image_id"], item.base, baseline, candidate, gt,
                                                   proposals=proposals)
        paired[name] = memo[signature]
        audit[name] = trace
    return paired, audit


def _measure(root, role, options):
    _, study, _ = load_guard_release()
    baseline_receipts = []
    baseline_capture = None
    if role == "independent":
        from multimodal_ecommerce.dress_prompt_supplement_baseline import load_baseline

        count = 1000
        rows = list(iter_rows(root / "subsets/confirmation.jsonl"))
        baseline_reference = None
        baseline_capture = root / "fresh/independent_baseline/summary.json"
        native_summary = read(baseline_capture)
        if native_summary["images"] != count or native_summary["baseline_calls"]["dino"] != count:
            raise ValueError("Stage 3 independent main detector capture is incomplete")

        def paired_input(row):
            native, baseline, receipt = load_baseline(root, row)
            baseline_receipts.append(receipt)
            return SimpleNamespace(row=row, base=native), baseline
    else:
        source = AdmissionInputs(study)
        count, reference = KNOWN[role]
        rows = study.rows[role]
        baseline_reference = read(RANK / "evaluation" / f"{reference}.json")["results"]["margin"]

        def paired_input(row):
            item = source.development(row) if role == "development" else source.historical(role, row)
            return item, _baseline(item, source.thresholds)

    if len(rows) != count or len({row["image_id"] for row in rows}) != count:
        raise ValueError("Stage 3 used the wrong image cohort")
    capture_summary = root / "fresh" / role / "summary.json"
    summary = read(capture_summary)
    if summary["images"] != count or summary["calls"]["dino"] != count:
        raise ValueError("Stage 3 missing complete single-pass supplemental capture")
    packed = {name: [] for name in options}
    decisions = {name: Counter() for name in options}
    receipts = []
    prompt_predictions = 0
    for index, row in enumerate(rows, 1):
        if row["split"] != "validation":
            raise ValueError("Only official validation is eligible")
        proposals, receipt = load_capture(root, role, row)
        receipts.append(receipt)
        prompt_predictions += len(proposals["labels"])
        item, baseline = paired_input(row)
        pairs, traces = _compact(item, baseline, proposals, options, study.config)
        for name in options:
            packed[name].append(pairs[name])
            decisions[name].update(item["reason"] for item in traces[name])
        if index % 100 == 0 or index == count:
            print("PROMPT_SUPPLEMENT_EVALUATE", role, index, count, flush=True)
    if digest(receipts) != summary["receipts_sha256"] or prompt_predictions != summary["instances"]:
        raise ValueError("Completed Stage 3 supplemental capture changed")
    if baseline_capture is not None and digest(baseline_receipts) != native_summary["receipts_sha256"]:
        raise ValueError("Completed Stage 3 independent main capture changed")
    arms = {}
    for name, pairs in packed.items():
        result = evaluate_prompt_supplements(pairs, min_precision=MIN_PRECISION)
        if baseline_reference is not None and (
            result["baseline"]["metrics"]["per_class"] != baseline_reference["metrics"]["per_class"]
            or result["baseline"]["recovery"] != baseline_reference["recovery"]
        ):
            raise ValueError("Stage 1 same-image baseline differs: " + role)
        arms[name] = result
    value = dict(role=role, images=len(rows), extra_dino_calls=summary["calls"]["dino"],
                 capture_summary_sha256=sha256_file(capture_summary), prompt_predictions=prompt_predictions,
                 arms=arms, decisions={k: dict(v) for k, v in decisions.items()})
    if baseline_capture is not None:
        value["baseline_capture_summary_sha256"] = sha256_file(baseline_capture)
    atomic_json(root / "evaluation" / f"{role}.json", value)
    return value


def develop(root):
    seal_protocol(root)
    if (root / "decision.json").exists():
        print("PROMPT_SUPPLEMENT_WINNER", _chosen(root)["winner"], flush=True)
        return
    candidates = recipes()
    result = _measure(root, "development", candidates)
    arms = result["arms"]
    eligible = [name for name, option in candidates.items() if option["novel_only"] and arms[name]["gate"]["passed"]]

    def rank(name):
        arm = arms[name]
        new = arm["candidate"]["metrics"]["per_class"]["3"]
        missing = arm["proposal_coverage"]["counts"]["missing_whole_recovered"]
        return (missing, new["ap"], new["ap50"], new["ap75"],
                arm["candidate"]["recovery"]["incremental_precision"])

    winner = max(eligible, key=rank, default=None)
    decision = dict(winner=winner, recipe=candidates.get(winner), eligible=eligible,
                    evidence={name: sha256_file(root / name) for name in ("protocol.json", "evaluation/development.json")})
    atomic_json(root / "decision.json", decision)
    print("PROMPT_SUPPLEMENT_WINNER", winner, flush=True)


def replay(root):
    seal_protocol(root)
    decision = _chosen(root)
    if decision is None or decision["winner"] is None:
        raise ValueError("No development candidate qualified for historical replay")
    name = decision["winner"]
    stages = {}
    for role in ("formal", "confirmation"):
        result = _measure(root, role, {name: decision["recipe"]})
        passed = result["arms"][name]["gate"]["passed"]
        stages[role] = dict(passed=passed, evidence_sha256=sha256_file(root / "evaluation" / f"{role}.json"))
        print("PROMPT_SUPPLEMENT_REPLAY", role, passed, flush=True)
    atomic_json(root / "replay.json", dict(stages=stages, decision_sha256=sha256_file(root / "decision.json")))


def confirm(root):
    if not capture_eligible(root, "independent"):
        raise ValueError("Stage 3 requires a passing official 5000-image replay before independent confirmation")
    decision = _chosen(root)
    name = decision["winner"]
    result = _measure(root, "independent", {name: decision["recipe"]})
    print("PROMPT_SUPPLEMENT_CONFIRM", result["arms"][name]["gate"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("develop", "replay", "confirm"))
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    (args.output / "evaluation").mkdir(parents=True, exist_ok=True)
    {"develop": develop, "replay": replay, "confirm": confirm}[args.command](args.output)


if __name__ == "__main__":
    main()
