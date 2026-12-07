"""Replay frozen dress supplements through conservative output tiers and filters."""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import torch

from module3_dress_hard_capture import paths, receipt
from module3_dress_hard_data import COUNTS, ROOT as PARENT
from module3_grounded_prompt import exclusive
from multimodal_ecommerce.dress_hard_verifier import compact, credit, example
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_supplement_tiers import partition_supplements
from multimodal_ecommerce.dress_visual_verifier import Verifier
from multimodal_ecommerce.grounded_segmentation import (
    digest,
    gt_arrays,
    iter_rows,
    load_prediction,
    mapped_row,
    save_prediction,
    verify_input,
)
from multimodal_ecommerce.module3_conditional_release import load_conditional_release
from multimodal_ecommerce.module3_hard_release import CURRENT_HARD, load_hard_release
from multimodal_ecommerce.module3_hard_runtime import append_verified
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file

ROOT = Path("artifacts/module3_supplement_tiers_v1")
ROLES = ("calibration", "development", "formal", "confirmation")
METRICS = ("ap", "ap50", "ap75")


def policies():
    """The complete search space is frozen before any historical evaluation."""
    result = {}
    for confidence, area, overlap in product((0.55, 0.60), (0.0, 0.001), (None, 0.90)):
        name = f"p{int(confidence*100)}_a{int(area*1000)}_i{int((overlap or 0)*100)}"
        result[name] = dict(
            high_confidence=confidence,
            min_area_fraction=area,
            max_independent_iou=overlap,
        )
    return result


def prepare(root):
    load_hard_release()
    sources = (
        Path(__file__),
        Path("src/multimodal_ecommerce/dress_supplement_tiers.py"),
        Path("src/multimodal_ecommerce/module3_hard_runtime.py"),
        Path("src/multimodal_ecommerce/dress_hard_verifier.py"),
        Path("src/multimodal_ecommerce/regression_metrics.py"),
    )
    files = (
        CURRENT_HARD,
        PARENT / "capture_protocol.json",
        PARENT / "followup_protocol.json",
        *(PARENT / "subsets" / f"{role}.jsonl" for role in ROLES),
        *(PARENT / f"{role}.json" for role in ROLES),
    )
    value = dict(
        schema_version=1,
        source_sha256={str(p): sha256_file(p) for p in sources},
        input_sha256={str(p): sha256_file(p) for p in files},
        policies=policies(),
        selection_roles=["calibration", "development"],
        evaluation_roles=["formal", "confirmation"],
        counts={r: COUNTS[r] for r in ROLES},
        baseline="weighted_hard_append",
        baseline_add_threshold=0.50,
        filter_scope="already_selected_hard_verifier_only",
        quota_backfill=False,
        ranking_score_changed=False,
        training_updates=0,
        new_large_model_forwards=0,
        historical_confirmation="previously_exposed_fixed_regression",
        automatic_gate=dict(
            dress_metrics="all_three_at_least_current",
            upper_lower="predictions_and_curves_exact",
            formal_supplement_false_positives="strictly_fewer",
            original_correct_supplements="all_still_covered",
        ),
    )
    path = root / "protocol.json"
    if path.exists() and read(path) != value:
        raise ValueError("Tier replay protocol or source identity changed")
    if not path.exists():
        atomic_json(path, value)
    return value


def supplements(prediction):
    rows = np.flatnonzero(prediction["is_supplement"])
    return [
        (int(prediction["linked_baseline_indices"][i]), float(prediction["scores"][i]))
        for i in rows
    ]


def recovery(item, output, reference):
    selected = supplements(output)
    known = credit(item, reference)
    current = credit(item, selected)
    before_targets = set(known.values())
    after_targets = set(current.values())
    return dict(
        predicted=len(selected),
        correct=len(after_targets),
        false_positives=len(selected) - len(after_targets),
        lost_correct=len(before_targets - after_targets),
        correct_links={str(k): int(v) for k, v in current.items()},
    )


def protected_exact(before, after):
    """Both original instances and the old dual-verification additions are protected."""
    left = before["source"] != "hard_verifier"
    right = after["source"] != "hard_verifier"
    return all(np.array_equal(before[key][left], after[key][right]) for key in before)


def complete_lines(path):
    """Recover complete records, discarding only a final interrupted JSON line."""
    if not path.exists():
        return []
    records = []
    end = 0
    with path.open("rb") as stream:
        for raw in stream:
            if not raw.endswith(b"\n"):
                break
            records.append(json.loads(raw))
            end += len(raw)
    if path.stat().st_size != end:
        with path.open("r+b") as stream:
            stream.truncate(end)
    return records


def replay_image(row, role, study, model, identity, arms, root, *, export):
    marker = receipt(PARENT, role, row, identity)
    if marker is None:
        raise ValueError("Missing frozen capture " + row["image_id"])
    verify_input(row)
    pred_path, vec_path, _ = paths(PARENT, role, row)
    prediction = load_prediction(pred_path)
    gt = gt_arrays(mapped_row(row))
    with np.load(vec_path, allow_pickle=False) as vectors:
        item = example(row["image_id"], prediction, vectors, gt, study.config)
        current, trace = append_verified(
            prediction,
            vectors["ids"],
            vectors["x"],
            vectors["scores"],
            model,
            0.50,
            study.config["dress_dedup_iou"],
        )
    selected = supplements(current)
    credited = credit(item, selected)
    result = dict(
        image_id=row["image_id"],
        receipt_sha256=digest(marker),
        baseline=compact(item, selected),
        baseline_recovery=recovery(item, current, selected),
        arms={},
        capture_prediction=str(pred_path),
        capture_prediction_sha256=sha256_file(pred_path),
    )
    probabilities = {int(index): float(value[1]) for index, value in trace.items()}
    for name, policy in arms.items():
        formal, sidecar, audit = partition_supplements(current, probabilities, policy)
        for event in audit:
            event["correct_before"] = event["native_index"] in credited
            event["target_before"] = credited.get(event["native_index"])
        value = dict(
            compact=compact(item, supplements(formal)),
            recovery=recovery(item, formal, selected),
            protected_exact=protected_exact(current, formal),
            audit=audit,
        )
        if export and audit:
            stem = row["image_id"].replace("/", "_")
            outputs = {}
            for category, payload in (("formal", formal), ("supplemental", sidecar)):
                output = root / "exports" / role / category / f"{stem}.npz"
                output.parent.mkdir(parents=True, exist_ok=True)
                save_prediction(output, payload, current["masks"].shape[1:])
                outputs[category] = dict(path=str(output), sha256=sha256_file(output))
            value["outputs"] = outputs
        result["arms"][name] = value
    return result, marker


def metrics(records, name=None):
    values = [
        r["baseline"] if name is None else r["arms"][name]["compact"] for r in records
    ]
    counts = Counter()
    decisions = Counter()
    reasons = Counter()
    for record in records:
        part = (
            record["baseline_recovery"]
            if name is None
            else record["arms"][name]["recovery"]
        )
        counts.update(
            {
                k: part[k]
                for k in ("predicted", "correct", "false_positives", "lost_correct")
            }
        )
        if name is not None:
            for event in record["arms"][name]["audit"]:
                decisions[event["decision"]] += 1
                decisions[
                    event["decision"]
                    + ("_correct" if event["correct_before"] else "_unmatched")
                ] += 1
                reasons[event["reason"]] += 1
    counts = dict(counts)
    counts["precision"] = (
        counts["correct"] / counts["predicted"] if counts["predicted"] else 0.0
    )
    return dict(
        images=len(records),
        curves=evaluate_curves(values, "mask_ious"),
        supplements=counts,
        decisions=dict(decisions),
        reasons=dict(reasons),
        protected_arrays_exact=name is None
        or all(r["arms"][name]["protected_exact"] for r in records),
    )


def comparison(baseline, candidate):
    old = baseline["curves"]["per_class"]
    new = candidate["curves"]["per_class"]
    delta = {m: 100 * (new["3"][m] - old["3"][m]) for m in METRICS}
    checks = dict(
        protected_arrays_exact=candidate["protected_arrays_exact"],
        protected_curves_exact=all(old[c] == new[c] for c in ("1", "2")),
        dress_metrics_retained=all(delta[m] >= 0 for m in METRICS),
        fewer_formal_false_positives=candidate["supplements"]["false_positives"]
        < baseline["supplements"]["false_positives"],
        correct_supplements_preserved=candidate["supplements"]["lost_correct"] == 0,
    )
    return dict(delta_pp=delta, checks=checks, passed=all(checks.values()))


def validate_existing_baseline(role, baseline):
    if role not in ("formal", "confirmation"):
        return
    reference = read(PARENT / f"followup_{role}_evaluation.json")
    if baseline["curves"]["per_class"] != reference["candidate"]:
        raise ValueError(
            "Current baseline AP or curves differ from archived results " + role
        )
    if (
        baseline["supplements"]["predicted"] != reference["predicted"]
        or baseline["supplements"]["correct"] != reference["recovered"]
    ):
        raise ValueError(
            "Current baseline recovery differs from archived results " + role
        )


def evaluate_role(root, role, arms, study, model):
    protocol = prepare(root)
    output = root / f"{role}.json"
    cache = root / f"{role}.replay.jsonl"
    expected = dict(protocol_sha256=digest(protocol), arms=arms)
    if output.exists():
        value = read(output)
        if value["identity"] != expected or value["replay_sha256"] != sha256_file(
            cache
        ):
            raise ValueError("Tier replay identity or decisions changed " + role)
        return value
    rows = sorted(
        iter_rows(PARENT / "subsets" / f"{role}.jsonl"), key=lambda r: r["image_id"]
    )
    if len(rows) != COUNTS[role]:
        raise ValueError("Frozen cohort size changed")
    records = complete_lines(cache)
    if len(records) > len(rows):
        raise ValueError("Replay has more images than its frozen cohort")
    capture_identity = digest(read(PARENT / "capture_protocol.json"))
    markers = {}
    for row, record in zip(rows, records):
        marker = receipt(PARENT, role, row, capture_identity)
        if (
            record["image_id"] != row["image_id"]
            or record["identity"] != expected
            or marker is None
            or record["receipt_sha256"] != digest(marker)
        ):
            raise ValueError("Resumed image identity differs " + row["image_id"])
        verify_input(row)
        markers[row["image_id"]] = marker
        for value in record["arms"].values():
            for result in value.get("outputs", {}).values():
                if sha256_file(Path(result["path"])) != result["sha256"]:
                    raise ValueError("Export changed during resume")
    start = time.perf_counter()
    with cache.open("a", encoding="utf-8") as stream:
        for row in rows[len(records) :]:
            record, marker = replay_image(
                row,
                role,
                study,
                model,
                capture_identity,
                arms,
                root,
                export=role in ("formal", "confirmation"),
            )
            record["identity"] = expected
            stream.write(
                json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            stream.flush()
            records.append(record)
            markers[row["image_id"]] = marker
            if len(records) % 100 == 0:
                print("REPLAY", role, len(records), "/", len(rows), flush=True)
    original_order = list(iter_rows(PARENT / "subsets" / f"{role}.jsonl"))
    receipts = [markers[r["image_id"]] for r in original_order]
    if digest(receipts) != read(PARENT / f"{role}.json")["receipts_sha256"]:
        raise ValueError("Frozen capture receipts disagree with complete role")
    baseline = metrics(records)
    validate_existing_baseline(role, baseline)
    candidates = {}
    for name in arms:
        value = metrics(records, name)
        candidates[name] = dict(value, **comparison(baseline, value))
    result = dict(
        role=role,
        identity=expected,
        images=len(rows),
        baseline=baseline,
        candidates=candidates,
        replay_sha256=sha256_file(cache),
        elapsed_this_resume_seconds=time.perf_counter() - start,
        model_calls=dict(dino=0, sam_encode=0, sam_decode=0, verifier_training=0),
        baseline_archive_exact=role in ("formal", "confirmation"),
        diagnostic_gt_usage="evaluation_only_after_prediction_partition",
    )
    atomic_json(output, result)
    print(
        "EVALUATED",
        role,
        {
            n: (v["delta_pp"], v["supplements"]["precision"], v["passed"])
            for n, v in candidates.items()
        },
        flush=True,
    )
    return result


def select(root, calibration, development):
    evidence = {
        f"{r}.json": sha256_file(root / f"{r}.json")
        for r in ("calibration", "development")
    }
    path = root / "decision.json"
    if path.exists():
        value = read(path)
        if value["evidence"] != evidence:
            raise ValueError("Frozen development decision evidence changed")
        return value
    candidates = development["candidates"]
    eligible = [
        n
        for n in candidates
        if candidates[n]["passed"] and calibration["candidates"][n]["passed"]
    ]

    def ranking(name):
        value = candidates[name]
        return (
            value["checks"]["dress_metrics_retained"],
            value["checks"]["correct_supplements_preserved"],
            value["supplements"]["precision"],
            *(value["curves"]["per_class"]["3"][m] for m in METRICS),
            -sum(
                bool(v) for k, v in policies()[name].items() if k != "high_confidence"
            ),
            -policies()[name]["high_confidence"],
            name,
        )

    selected = max(eligible or candidates, key=ranking)
    value = dict(
        winner=selected if eligible else None,
        diagnostic=selected,
        selected_policy=policies()[selected],
        eligible=eligible,
        evidence=evidence,
        status="development_passed" if eligible else "no_auto_upgrade",
        historical_feedback_changes_policy=False,
    )
    atomic_json(path, value)
    return value


def report(root):
    decision = read(root / "decision.json")
    lines = [
        "# 模块三补报分级与简单过滤实验",
        "",
        "当前难例核验头及全部视觉模型冻结。本轮只分流已选中的难例补报。低置信候选单独保存，正式 AP 由正式输出计算。",
        "",
        f"开发决策为 `{decision['status']}`。冻结候选 `{decision['diagnostic']}`，参数为 `{decision['selected_policy']}`。",
        "",
        "| 数据 | 方案 | 连衣裙 AP | AP50 | AP75 | 正式补报正确/全部 | 精度 | 移入补充 | 规则过滤 | 原正确目标丢失 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for role in ROLES:
        path = root / f"{role}.json"
        if not path.exists():
            continue
        result = read(path)
        names = [None, *result["candidates"]]
        for name in names:
            value = result["baseline"] if name is None else result["candidates"][name]
            metrics = value["curves"]["per_class"]["3"]
            counts = value["supplements"]
            decisions = value["decisions"]
            numbers = " | ".join(f"{100*metrics[m]:.4f}%" for m in METRICS)
            lines.append(
                f"| {role} {result['images']} | {name or '当前主线'} | {numbers} | "
                f"{counts['correct']}/{counts['predicted']} | {100*counts['precision']:.2f}% | "
                f"{decisions.get('supplemental', 0)} | {decisions.get('filtered', 0)} | {counts['lost_correct']} |"
            )
    lines.extend(
        [
            "",
            "正式输出和补充候选分别保存在 exports/<数据批次>/formal 与 supplemental。",
            "原生预测和原双核验补报逐实例保护。面积按原图比例计算，独立重叠排除补报自身来源及同区域候选。",
            "",
            "逐图记录包含冻结来源哈希、核验概率、分流原因及原先正确匹配的目标。正确补报按唯一且明确的目标匹配计数，未获得该匹配的补报计为未匹配。",
            "",
            "本轮两批回归数据均已经曝光，结果适用于同图回归。缓存回放没有执行新的 GroundingDINO 或 HQ-SAM 前向。",
            "",
            "完整判定以各数据批次 JSON 的未四舍五入指标及 checks 为准。默认版本切换由采用配置单独记录。",
            "",
        ]
    )
    root.joinpath("report.md").write_text("\n".join(lines), encoding="utf-8")
    return root / "report.md"


def run(root):
    prepare(root)
    _, study, _ = load_conditional_release()
    model = Verifier.load(load_hard_release()["checkpoint"])
    calibration = evaluate_role(root, "calibration", policies(), study, model)
    development = evaluate_role(root, "development", policies(), study, model)
    decision = select(root, calibration, development)
    candidate = {decision["diagnostic"]: decision["selected_policy"]}
    for role in ("formal", "confirmation"):
        evaluate_role(root, role, candidate, study, model)
    report(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "report"))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.root.mkdir(parents=True, exist_ok=True)
    with exclusive(args.root / "run.lock"):
        if args.command == "prepare":
            prepare(args.root)
        elif args.command == "report":
            report(args.root)
        else:
            run(args.root)


if __name__ == "__main__":
    main()
