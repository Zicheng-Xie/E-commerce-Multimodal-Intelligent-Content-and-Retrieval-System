"""Evaluate frozen multiview review of existing dress supplements."""

from __future__ import annotations

import argparse
import csv
from itertools import product
import json
from pathlib import Path
import time
from typing import Any


from module3_dress_supplement_tiers import (
    compact,
    comparison,
    complete_lines,
    credit,
    metrics,
    protected_exact,
    recovery,
    supplements,
    validate_existing_baseline,
)
from module3_grounded_prompt import exclusive
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_supplement_tiers import partition_supplements
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.segmentation import sha256_file

ROOT = Path("artifacts/module3_supplement_tiers_v2")
INITIAL = ("calibration", "mining", "development")
HISTORY = ("formal", "confirmation")
FRESH = ("image_confirmation", "group_confirmation")
METRICS = ("ap", "ap50", "ap75")
V1 = "tier_v1"
V1_POLICY = dict(high_confidence=0.55, min_area_fraction=0.0, max_independent_iou=None)


def policies() -> dict[str, dict[str, float]]:
    """Return the four fixed review rules.

    Returns:
        Arm names mapped to the disagreement penalty and formal cutoff.
    """
    return {
        f"pen{int(penalty * 100)}_cut{int(cutoff * 100)}": dict(
            penalty=penalty, cutoff=cutoff
        )
        for penalty, cutoff in product((0.0, 0.25), (0.35, 0.50))
    }


def prepare(root: Path, study: Any) -> dict:
    """Bind evaluation to the capture protocol and fixed policies.

    Args:
        root: Independent experiment directory.
        study: Capture study serving validated frozen image records.

    Returns:
        The immutable evaluation identity.
    """
    capture = study.prepare()
    sources = (
        Path(__file__),
        Path("src/multimodal_ecommerce/dress_supplement_tiers_v2.py"),
        Path("scripts/module3_dress_supplement_tiers.py"),
        Path("src/multimodal_ecommerce/regression_metrics.py"),
    )
    value = dict(
        capture_identity=digest(capture),
        source_sha256={str(p): sha256_file(p) for p in sources},
        policies=policies(),
        reference_v1=V1_POLICY,
        default_adoption=False,
        ranking_scores_changed=False,
        model_training_updates=0,
        selection_roles=list(INITIAL),
        regression_roles=list(HISTORY),
        fresh_confirmation_roles=list(FRESH),
    )
    path = root / "evaluation_identity.json"
    if path.exists() and read(path) != value:
        raise ValueError("Multiview evaluation source or policy changed")
    if not path.exists():
        atomic_json(path, value)
    return value


def review_row(entry: tuple, arms: dict) -> dict:
    """Partition one frozen current prediction without passing GT to the router.

    Args:
        entry: Example, current prediction, probabilities, support, views and metadata.
        arms: Fixed review rules to apply to this image.

    Returns:
        JSON-safe compact evaluation and separate decision audits.
    """
    from multimodal_ecommerce.dress_supplement_tiers_v2 import partition_reviewed

    item, current, probabilities, support, views, metadata = entry
    selected = supplements(current)
    correct = credit(item, selected)
    result = dict(
        image_id=item.image_id,
        source_identity=digest(metadata),
        baseline=compact(item, selected),
        baseline_recovery=recovery(item, current, selected),
        arms={},
        view_errors=metadata.get("errors", []),
    )
    variants = {V1: partition_supplements(current, probabilities, V1_POLICY)}
    variants.update(
        {
            name: partition_reviewed(current, probabilities, support, views, rule)
            for name, rule in arms.items()
        }
    )
    for name, (formal, supplemental, audit) in variants.items():
        for event in audit:
            event["correct_before"] = event["native_index"] in correct
            event["target_before"] = correct.get(event["native_index"])
        decisions = {event["native_index"]: event["decision"] for event in audit}
        formal_ids = {idx for idx, _ in supplements(formal)}
        side_ids = {idx for idx, _ in supplements(supplemental)}
        if formal_ids & side_ids or formal_ids | side_ids != {
            idx for idx, _ in selected
        }:
            raise ValueError("Partition does not conserve the current supplement pool")
        v1_low = {idx for idx, p in probabilities.items() if p < 0.55}
        result["arms"][name] = dict(
            compact=compact(item, supplements(formal)),
            recovery=recovery(item, formal, selected),
            protected_exact=protected_exact(current, formal),
            audit=audit,
            recovery_from_v1=sum(idx in formal_ids for idx in correct if idx in v1_low),
            high_score_unmatched_demoted=sum(
                idx not in correct
                and probability >= 0.90
                and decisions.get(idx) == "supplemental"
                for idx, probability in probabilities.items()
            ),
            review_failed=sum(
                event.get("reason") == "review_failed" for event in audit
            ),
        )
    return result


def evaluate_role(root: Path, study: Any, role: str, arms: dict) -> dict:
    """Capture conditional views and evaluate one complete frozen cohort.

    Args:
        root: Independent experiment directory.
        study: Frozen candidate and conditional-view collector.
        role: Dataset role defined by the capture protocol.
        arms: Candidate policies fixed for this evaluation.

    Returns:
        Current baseline, V1 control, and reviewed candidate metrics.
    """
    protocol = prepare(root, study)
    capture = study.capture(role)
    identity = dict(protocol=digest(protocol), capture=digest(capture), arms=arms)
    output = root / f"{role}.json"
    replay = root / f"{role}.replay.jsonl"
    if output.exists():
        value = read(output)
        if value["identity"] != identity or value["replay_sha256"] != sha256_file(
            replay
        ):
            raise ValueError("Completed review evaluation or capture changed " + role)
        return value
    records = complete_lines(replay)
    previous_ids = [record["image_id"] for record in records]
    if len(previous_ids) != len(set(previous_ids)):
        raise ValueError("Duplicate image in review evaluation resume")
    started = time.perf_counter()
    total = 0
    with replay.open("a", encoding="utf-8") as stream:
        for index, entry in enumerate(study.records(role)):
            total += 1
            item, _, _, _, _, metadata = entry
            if index < len(records):
                prior = records[index]
                if (
                    prior["image_id"] != item.image_id
                    or prior["identity"] != identity
                    or prior["source_identity"] != digest(metadata)
                ):
                    raise ValueError(
                        "Resumed review image or source changed " + item.image_id
                    )
                continue
            row = review_row(entry, arms)
            row["identity"] = identity
            stream.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            stream.flush()
            records.append(row)
            if total % 100 == 0:
                print("EVALUATING", role, total, flush=True)
    if total != len(records):
        raise ValueError("Review replay differs from the complete frozen cohort")
    records.sort(key=lambda row: row["image_id"])
    baseline = metrics(records)
    validate_existing_baseline(role, baseline)
    candidates = {}
    for name in (V1, *arms):
        value = metrics(records, name)
        value.update(comparison(baseline, value))
        value["recovery_from_v1"] = sum(
            r["arms"][name]["recovery_from_v1"] for r in records
        )
        value["high_score_unmatched_demoted"] = sum(
            r["arms"][name]["high_score_unmatched_demoted"] for r in records
        )
        failed = sum(r["arms"][name]["review_failed"] for r in records)
        value["review_failures"] = failed
        value["checks"]["complete_review"] = failed == 0
        value["passed"] = all(value["checks"].values())
        candidates[name] = value
    result = dict(
        role=role,
        images=total,
        identity=identity,
        baseline=baseline,
        candidates=candidates,
        replay_sha256=sha256_file(replay),
        capture=capture,
        elapsed_evaluation_seconds=time.perf_counter() - started,
        baseline_archive_exact=role in HISTORY,
        default_changed=False,
    )
    atomic_json(output, result)
    print(
        "EVALUATED",
        role,
        {
            n: dict(delta=v["delta_pp"], passed=v["passed"])
            for n, v in candidates.items()
        },
        flush=True,
    )
    return result


def calibration_eligible(natural: dict, stress: dict) -> bool:
    """Check natural-image FP reduction and retention on both calibration cohorts.

    Args:
        natural: One arm's natural calibration result.
        stress: The same arm's mined stress-cohort result.

    Returns:
        Whether the arm can be considered on the development set.
    """
    protected = (
        "protected_arrays_exact",
        "protected_curves_exact",
        "correct_supplements_preserved",
        "complete_review",
    )
    return (
        all(natural["checks"][key] and stress["checks"][key] for key in protected)
        and natural["checks"]["fewer_formal_false_positives"]
    )


def calibrate(root: Path, study: Any) -> dict:
    """Freeze eligible policies using natural calibration and mined stress records.

    Args:
        root: Independent experiment directory.
        study: Frozen candidate and conditional-view collector.

    Returns:
        Calibration evidence and the eligible fixed policies.
    """
    natural = evaluate_role(root, study, "calibration", policies())
    stress = evaluate_role(root, study, "mining", policies())
    evidence = {
        f"{role}.json": sha256_file(root / f"{role}.json")
        for role in ("calibration", "mining")
    }
    value = dict(
        eligible=[
            name
            for name in policies()
            if calibration_eligible(
                natural["candidates"][name], stress["candidates"][name]
            )
        ],
        evidence=evidence,
        natural_precision_reference="calibration",
        stratified_mining_precision_is_natural_prevalence=False,
    )
    marker = root / "calibration_decision.json"
    if marker.exists() and read(marker) != value:
        raise ValueError("Frozen calibration decision changed")
    atomic_json(marker, value)
    return value


def select(root: Path, calibration: dict, development: dict) -> dict:
    """Freeze one development winner without reading historical metric feedback.

    Args:
        root: Independent experiment directory.
        calibration: Eligible policies and calibration evidence.
        development: All fixed policies evaluated on the original 500 images.

    Returns:
        Winner or an explicit no-winner decision with ranked diagnostics.
    """
    evidence = {
        name: sha256_file(root / name)
        for name in ("calibration_decision.json", "development.json")
    }
    path = root / "decision.json"
    if path.exists():
        existing = read(path)
        if existing["evidence"] != evidence:
            raise ValueError("Frozen review selection evidence changed")
        return existing
    arms = policies()
    eligible = [
        n for n in calibration["eligible"] if development["candidates"][n]["passed"]
    ]

    def ranking(name):
        value = development["candidates"][name]
        return (
            -value["supplements"]["false_positives"],
            *(value["curves"]["per_class"]["3"][metric] for metric in METRICS),
            -arms[name]["penalty"],
            -arms[name]["cutoff"],
        )

    ordered = sorted(arms, key=ranking, reverse=True)
    winner = max(eligible, key=ranking) if eligible else None
    value = dict(
        winner=winner,
        selected_policy=arms[winner] if winner else None,
        eligible=eligible,
        diagnostic_ranking=ordered,
        status="development_passed" if winner else "stopped_after_development",
        evidence=evidence,
        automatic_adoption=False,
        no_history_or_confirmation_when_no_winner=True,
    )
    atomic_json(path, value)
    return value


def development(root: Path, study: Any) -> dict:
    """Evaluate all four policies on development images and freeze the result.

    Args:
        root: Independent experiment directory.
        study: Frozen candidate and conditional-view collector.

    Returns:
        The immutable development selection.
    """
    calibration = calibrate(root, study)
    result = evaluate_role(root, study, "development", policies())
    return select(root, calibration, result)


def regression(root: Path, study: Any) -> dict:
    """Run one frozen winner through both known historical cohorts.

    Args:
        root: Independent experiment directory.
        study: Frozen candidate and conditional-view collector.

    Returns:
        Historical gate with the evidence required for fresh confirmation.
    """
    decision = development(root, study)
    if decision["winner"] is None:
        raise ValueError("Historical regression requires a passing development winner")
    arms = {decision["winner"]: decision["selected_policy"]}
    results = {role: evaluate_role(root, study, role, arms) for role in HISTORY}
    value = dict(
        passed=all(
            results[r]["candidates"][decision["winner"]]["passed"] for r in HISTORY
        ),
        winner=decision["winner"],
        decision_sha256=sha256_file(root / "decision.json"),
        evidence={
            f"{role}.json": sha256_file(root / f"{role}.json") for role in HISTORY
        },
        default_changed=False,
    )
    path = root / "historical_gate.json"
    if path.exists() and read(path) != value:
        raise ValueError("Frozen historical review gate changed")
    atomic_json(path, value)
    return value


def confirmation(root: Path, study: Any) -> dict:
    """Evaluate the one frozen winner on both previously untouched image cohorts.

    Args:
        root: Independent experiment directory.
        study: Frozen candidate and conditional-view collector.

    Returns:
        Fresh confirmation outcomes without changing the adopted default.
    """
    gate = regression(root, study)
    if not gate["passed"]:
        raise ValueError("Fresh confirmation requires both historical cohorts to pass")
    decision = read(root / "decision.json")
    arms = {decision["winner"]: decision["selected_policy"]}
    results = {role: evaluate_role(root, study, role, arms) for role in FRESH}
    value = dict(
        passed=all(
            results[r]["candidates"][decision["winner"]]["passed"] for r in FRESH
        ),
        winner=decision["winner"],
        default_changed=False,
        evidence={f"{role}.json": sha256_file(root / f"{role}.json") for role in FRESH},
    )
    atomic_json(root / "confirmation_gate.json", value)
    return value


def report(root: Path) -> Path:
    """Write source-backed tables for all executed stages.

    Args:
        root: Independent experiment directory.

    Returns:
        The generated Markdown report path.
    """
    path = root / "decision.json"
    decision = read(path) if path.exists() else None
    lines = [
        "# 模块三分级 V2 条件复核实验",
        "",
        "本轮冻结全部模型和核验头，只对已选中的难例补报生成新的观察视图。正式输出保留原有排序分，低置信结果进入补充列表。",
        "",
    ]
    if decision:
        lines += [
            f"开发判定为 `{decision['status']}`，唯一入选方案为 `{decision['winner']}`。",
            "",
        ]
    lines += [
        "| 数据 | 方案 | 连衣裙 AP | AP50 | AP75 | 补报正确/全部 | 精度 | 正确目标降级 | 从 V1 补充救回 | 高分误报降级 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows = []
    for role in (*INITIAL, *HISTORY, *FRESH):
        result_file = root / f"{role}.json"
        if not result_file.exists():
            continue
        result = read(result_file)
        values = {"current_mainline": result["baseline"], **result["candidates"]}
        for name, value in values.items():
            score = value["curves"]["per_class"]["3"]
            counts = value["supplements"]
            numbers = " | ".join(f"{100 * score[m]:.4f}%" for m in METRICS)
            lines.append(
                f"| {role} {result['images']} | {name} | {numbers} | "
                f"{counts['correct']}/{counts['predicted']} | {100 * counts['precision']:.2f}% | "
                f"{counts['lost_correct']} | {value.get('recovery_from_v1', 0)} | "
                f"{value.get('high_score_unmatched_demoted', 0)} |"
            )
            for category, metrics_value in value["curves"]["per_class"].items():
                rows.append(
                    dict(
                        role=role,
                        images=result["images"],
                        arm=name,
                        category=category,
                        **{m: metrics_value[m] for m in METRICS},
                    )
                )
    lines += [
        "",
        "校准自然图与定向挖样图分别报告。挖样图包含特定服饰场景，其总精度受抽样比例影响。",
        "正确补报沿用父版本的唯一、明确目标匹配口径，正式 AP 使用多个 IoU 阈值独立匹配。",
        "",
        "原 5000／1000 张是已知回归图。新 2000 张用于新图确认，341 张用于相对历史 validation 的商品组确认。",
        "",
        "补充列表、降级原因、三视图分数及失败回退均保存在逐图 replay.jsonl。核验器、检测器和分割器权重均冻结。",
        "本轮产物独立保存，默认开发主线沿用当前已采用配置。",
        "",
    ]
    output = root / "report.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    with (root / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=("role", "images", "arm", "category", *METRICS)
        )
        writer.writeheader()
        writer.writerows(rows)
    return output


def run(root: Path, study: Any) -> None:
    """Execute the authorized pipeline while honoring both stopping gates.

    Args:
        root: Independent experiment directory.
        study: Frozen candidate and conditional-view collector.
    """
    prepare(root, study)
    study.pilot(limit=20)
    decision = development(root, study)
    if decision["winner"] is not None:
        gate = regression(root, study)
        if gate["passed"]:
            confirmation(root, study)
    report(root)


def main() -> None:
    """Run one explicitly selected multiview experiment stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "prepare",
            "pilot",
            "collect",
            "calibrate",
            "development",
            "regression",
            "confirmation",
            "report",
            "run",
        ),
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--role", choices=(*INITIAL, *HISTORY, *FRESH))
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.command == "report":
        report(args.root)
        return
    from module3_tier_v2_capture import Study
    import torch

    torch.set_num_threads(2)
    study = Study(args.root)
    try:
        with exclusive(args.root / "run.lock"):
            if args.command == "prepare":
                prepare(args.root, study)
            elif args.command == "pilot":
                prepare(args.root, study)
                study.pilot(limit=20)
            elif args.command == "collect":
                prepare(args.root, study)
                for role in (args.role,) if args.role else INITIAL:
                    study.capture(role)
            else:
                globals()[args.command](args.root, study)
    finally:
        close = getattr(study, "close", None)
        if close is not None:
            close()


if __name__ == "__main__":
    main()
