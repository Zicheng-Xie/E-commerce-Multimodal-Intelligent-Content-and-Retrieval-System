"""Run the isolated semantic, strong-teacher and garment-memory experiment."""

import argparse
import csv
from pathlib import Path

from module3_grounded_prompt import exclusive
from module3_semantic_teacher_v3 import pilot
from module3_semantic_v3_data import CONFIG, COUNTS, ROOT, Data
from module3_semantic_v3_eval import (
    MODEL_FILES,
    evaluate_role,
    policies,
    select,
    train_models,
)
from module3_semantic_v3_features import Features
from module3_semantic_v3_review import Reviews
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.semantic_tier_adapter import TipCacheAdapter
from multimodal_ecommerce.segmentation import sha256_file

INITIAL = ("calibration", "mining", "development")
HISTORY = ("formal", "confirmation")
FRESH = ("image_confirmation", "group_confirmation")


def validate_cohorts(data):
    """Protect all frozen image cohorts and train-only product-group isolation."""
    cohorts = {role: data.rows(role) for role in COUNTS}
    roles = list(cohorts)
    for number, left in enumerate(roles):
        for right in roles[number + 1 :]:
            for field in ("image_id", "image_sha256"):
                if {r[field] for r in cohorts[left]} & {
                    r[field] for r in cohorts[right]
                }:
                    raise ValueError(
                        f"Semantic cohorts overlap: {left}/{right}/{field}"
                    )
    training_roles = ("train", "calibration", "mining")
    for number, left in enumerate(training_roles):
        for right in training_roles[number + 1 :]:
            if {r["pair_id"] for r in cohorts[left]} & {
                r["pair_id"] for r in cohorts[right]
            }:
                raise ValueError(
                    f"Semantic training product groups overlap: {left}/{right}"
                )
    return dict(
        images={role: len(rows) for role, rows in cohorts.items()},
        image_id_and_bytes_disjoint=True,
        train_calibration_mining_groups_disjoint=True,
        cross_split_numeric_product_ids_not_used_for_global_group_claim=True,
    )


def prepare(data):
    source = [
        Path(__file__),
        *[
            Path("scripts") / name
            for name in (
                "module3_semantic_v3_data.py",
                "module3_semantic_v3_features.py",
                "module3_semantic_v3_eval.py",
                "module3_semantic_v3_review.py",
                "module3_semantic_v3_fresh.py",
                "module3_semantic_teacher_v3.py",
            )
        ],
        *[
            Path("src/multimodal_ecommerce") / name
            for name in (
                "semantic_tier_encoder.py",
                "semantic_tier_teacher.py",
                "semantic_tier_adapter.py",
                "semantic_tier_policy.py",
                "semantic_tier_runtime.py",
            )
        ],
    ]
    value = dict(
        schema_version=1,
        config=read(CONFIG),
        source_sha256={str(p): sha256_file(p) for p in source},
        input_sha256={
            str(p): sha256_file(p)
            for p in (
                CONFIG,
                Path(data.params["baseline_release"]),
                *[data.manifest(role) for role in COUNTS],
            )
        },
        selection_roles=list(INITIAL),
        training_split="train",
        cohort_isolation=validate_cohorts(data),
        automatic_adoption=False,
        forecast_targets=dict(false_positive_reduction=0.25, dress_ap_gain_pp=1.0),
        prediction_gt_used=False,
    )
    path = data.root / "protocol.json"
    if path.exists() and read(path) != value:
        raise ValueError("Semantic V3 source, configuration or frozen cohort changed")
    if not path.exists():
        atomic_json(path, value)
    return value


def immutable(path, value):
    if path.exists() and read(path) != value:
        raise ValueError("Frozen semantic decision changed " + str(path))
    if not path.exists():
        atomic_json(path, value)
    return value


def feature_stage(data, roles):
    collector = Features(data)
    try:
        for role in roles:
            print("COLLECTING_SEMANTICS", role, flush=True)
            collector.collect(role)
    finally:
        collector.close()


def teacher_stage(data, features, role, **kwargs):
    reviewer = Reviews(data, features)
    result = reviewer.collect(role, **kwargs)
    if result["status"] != "complete":
        raise RuntimeError(
            "Semantic teacher still has pending engineering failures " + role
        )
    jobs, _ = reviewer._jobs(
        role,
        kwargs.get("margins_by_image"),
        kwargs.get("threshold", 0),
        kwargs.get("expansion", False),
    )
    required = {(job["image_id"], job["native_index"]) for job in jobs}
    labels = reviewer.labels(role)
    if not required <= labels.keys():
        raise RuntimeError(
            "Completed semantic teacher selection lacks required evidence " + role
        )
    return {key: labels[key] for key in sorted(required)}


def margins(data, features, role, policy):
    model = (
        None
        if policy["head"] == "semantic"
        else TipCacheAdapter.load(data.root / "models" / MODEL_FILES[policy["head"]])
    )
    result = {}
    for record in data.records(role):
        vectors = features.load(role, record)
        if model is None:
            values = vectors["margin"]
        else:
            scores = model.predict_logits(
                vectors["features"],
                vectors["base_logits"],
                policy["alpha"],
                policy["beta"],
            )
            values = (scores[:, 0] - scores[:, 1]) / 100
        result[record["image_id"]] = dict(
            zip(map(int, vectors["ids"]), map(float, values), strict=True)
        )
    return result


def initial(data, features):
    train_models(data, features)
    arms = policies()
    results = {}
    for role in INITIAL:
        labels = teacher_stage(data, features, role)
        results[role] = evaluate_role(data, features, role, arms, labels)
    decision = select(results["calibration"], results["mining"], results["development"])
    decision["evidence"] = {
        f"{role}.json": sha256_file(data.root / f"{role}.json") for role in INITIAL
    }
    return immutable(data.root / "initial_decision.json", decision)


def expansion(data, features):
    initial_result = read(data.root / "initial_decision.json")
    name = initial_result["winner"] or initial_result["diagnostic_ranking"][0]
    base = read(data.root / "development.json")["identity"]["arms"][name]
    frozen = dict(
        selected=name,
        policy=base,
        diagnostic=initial_result["winner"] is None,
        evidence_sha256=sha256_file(data.root / "initial_decision.json"),
    )
    immutable(data.root / "expansion_selection.json", frozen)
    arms = {f"expanded_{cap}": dict(base, allow_new=True, cap=cap) for cap in (2, 4)}
    results = {}
    for role in INITIAL:
        values = margins(data, features, role, base)
        labels = teacher_stage(
            data,
            features,
            role,
            margins_by_image=values,
            threshold=base["threshold"],
            expansion=True,
        )
        results[role] = evaluate_role(
            data, features, role, arms, labels, output_name=f"{role}_expanded"
        )
    expanded = select(results["calibration"], results["mining"], results["development"])
    expanded["evidence"] = {
        f"{role}_expanded.json": sha256_file(data.root / f"{role}_expanded.json")
        for role in INITIAL
    }
    immutable(data.root / "expansion_decision.json", expanded)
    if expanded["winner"] is not None:
        choice = dict(
            stage="expanded",
            name=expanded["winner"],
            policy=expanded["selected_policy"],
        )
    elif initial_result["winner"] is not None:
        choice = dict(
            stage="existing_only",
            name=initial_result["winner"],
            policy=initial_result["selected_policy"],
        )
    else:
        choice = dict(stage="no_winner", name=None, policy=None)
    choice.update(
        automatic_adoption=False,
        evidence={
            p.name: sha256_file(p)
            for p in (
                data.root / "initial_decision.json",
                data.root / "expansion_decision.json",
            )
        },
    )
    return immutable(data.root / "selection.json", choice)


def seed_check(data, features, choice):
    policy = choice["policy"]
    if not policy or policy["head"] != "fit42":
        return dict(required=False, passed=True)
    train_models(data, features, include_seed7=True)
    repeat = dict(policy, head="fit7")
    values = {}
    for role in INITIAL:
        labels = (
            teacher_stage(
                data,
                features,
                role,
                margins_by_image=margins(data, features, role, repeat),
                threshold=repeat["threshold"],
                expansion=True,
            )
            if policy["allow_new"]
            else teacher_stage(data, features, role)
        )
        values[role] = evaluate_role(
            data, features, role, {"seed7": repeat}, labels, output_name=f"{role}_seed7"
        )
    checks = {r: values[r]["candidates"]["seed7"]["checks"] for r in INITIAL}
    passed = all(all(v.values()) for v in checks.values())
    return immutable(
        data.root / "seed7_check.json",
        dict(
            required=True,
            passed=passed,
            checks=checks,
            evidence={
                f"{r}_seed7.json": sha256_file(data.root / f"{r}_seed7.json")
                for r in INITIAL
            },
        ),
    )


def freeze(data, choice, seed):
    teacher = read(data.root / "teacher_pilot/decision.json")
    value = dict(
        selected_candidate=choice["name"],
        policy=choice["policy"],
        teacher_model=teacher["winner"],
        automatic_adoption=False,
        seed_check=seed,
        baseline_release=data.params["baseline_release"],
        evidence={
            p.name: sha256_file(p)
            for p in (
                data.root / "selection.json",
                data.root / "teacher_pilot/decision.json",
            )
        },
    )
    return immutable(data.root / "frozen_candidate.json", value)


def historical(data, features):
    frozen = read(data.root / "frozen_candidate.json")
    if not frozen["selected_candidate"] or not frozen["seed_check"]["passed"]:
        raise ValueError("Historical evaluation requires a passing unique candidate")
    policy = frozen["policy"]
    results = {}
    for role in HISTORY:
        feature_stage(data, [role])
        labels = teacher_stage(
            data,
            features,
            role,
            margins_by_image=margins(data, features, role, policy),
            threshold=policy["threshold"],
            expansion=policy["allow_new"],
        )
        results[role] = evaluate_role(
            data, features, role, {"candidate": policy}, labels
        )
    result = dict(
        passed=all(results[r]["candidates"]["candidate"]["passed"] for r in HISTORY),
        candidate_sha256=sha256_file(data.root / "frozen_candidate.json"),
        evidence={f"{r}.json": sha256_file(data.root / f"{r}.json") for r in HISTORY},
    )
    return immutable(data.root / "historical_gate.json", result)


def confirmation(data, features):
    from module3_semantic_v3_fresh import capture

    policy = read(data.root / "frozen_candidate.json")["policy"]
    results = {}
    for role in FRESH:
        capture(data, role)
        feature_stage(data, [role])
        labels = teacher_stage(
            data,
            features,
            role,
            margins_by_image=margins(data, features, role, policy),
            threshold=policy["threshold"],
            expansion=policy["allow_new"],
        )
        results[role] = evaluate_role(
            data, features, role, {"candidate": policy}, labels
        )
    return immutable(
        data.root / "confirmation_gate.json",
        dict(
            passed=all(results[r]["candidates"]["candidate"]["passed"] for r in FRESH),
            candidate_sha256=sha256_file(data.root / "frozen_candidate.json"),
            evidence={f"{r}.json": sha256_file(data.root / f"{r}.json") for r in FRESH},
            automatic_adoption=False,
        ),
    )


def report(data):
    lines = [
        "# 分级 V3 完整语义与服饰适配实验",
        "",
        "本轮独立保存，当前默认开发主线沿用原 0.50 版本。",
        "",
    ]
    pilot_file = data.root / "teacher_pilot/decision.json"
    if pilot_file.exists():
        pilot_result = read(pilot_file)
        lines += [
            f"教师试跑选择 `{pilot_result['winner']}`。64 个训练区域均进入评价分母，不确定单列且在准确率中计为未正确判断。",
            "",
            "| 模型 | 均衡准确率 | 不确定 | 显式误判 | 耗时 | 峰值模型驻留 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, value in pilot_result["candidates"].items():
            lines.append(
                f"| {name} | {100*value['balanced_accuracy']:.2f}% | {value['counts'].get('uncertain', 0)} | {value['counts'].get('explicit_wrong', 0)} | {value['seconds']:.1f} 秒 | {value['peak_model_resident_bytes']/1024**3:.2f} GiB |"
            )
    lines += [
        "",
        "| 数据 | 方案 | 连衣裙 AP | AP50 | AP75 | 正确补报/全部 | 正式精度 | 误降正确目标 | 新增目标 | 新增精度 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    csv_rows = []
    for name in [*INITIAL, *[r + "_expanded" for r in INITIAL], *HISTORY, *FRESH]:
        path = data.root / (name + ".json")
        if not path.exists():
            continue
        result = read(path)
        for arm, value in [
            ("current", result["baseline"]),
            *result["candidates"].items(),
        ]:
            score = value["curves"]["per_class"]["3"]
            counts = value["supplements"]
            m = " | ".join(f"{100*score[k]:.4f}%" for k in ("ap", "ap50", "ap75"))
            precision = (
                "—"
                if counts["new_precision"] is None
                else f"{100*counts['new_precision']:.2f}%"
            )
            lines.append(
                f"| {name} {result['images']} | {arm} | {m} | {counts['correct']}/{counts['predicted']} | {100*counts['precision']:.2f}% | {counts['lost_correct']} | {counts['net_new_targets']} | {precision} |"
            )
            for category, scores in value["curves"]["per_class"].items():
                csv_rows.append(
                    dict(
                        cohort=name,
                        images=result["images"],
                        arm=arm,
                        category=category,
                        **{k: scores[k] for k in ("ap", "ap50", "ap75")},
                    )
                )
    if (data.root / "selection.json").exists():
        choice = read(data.root / "selection.json")
        lines += [
            "",
            f"最终开发选择为 `{choice['stage']}`，候选 `{choice['name']}`。正式采用由用户审阅后决定。",
        ]
    lines += [
        "",
        "自然校准、定向难例和开发数据分别报告，定向数据精度受其抽样比例影响。原 5000/1000 图用于已知回归；新图确认与历史 validation 商品组确认分别记录。",
        "",
        "预测只接收图像和模型产生的候选。GT 仅用于训练、试跑选择与独立评测。两个教师回答必须一致，未知与工程失败分别保存。",
        "",
    ]
    (data.root / "report.md").write_text("\n".join(lines), encoding="utf-8")
    if csv_rows:
        with (data.root / "metrics.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)


def run(data):
    prepare(data)
    manifest = data.teacher_pilot()
    if not (data.root / "teacher_pilot/decision.json").exists():
        pilot(manifest, data.root / "teacher_pilot")
    feature_stage(data, ("train", *INITIAL))
    features = Features(data)
    try:
        initial(data, features)
        choice = expansion(data, features)
        seed = seed_check(data, features, choice)
        freeze(data, choice, seed)
        if choice["name"] is not None and seed["passed"]:
            if historical(data, features)["passed"]:
                confirmation(data, features)
        report(data)
    finally:
        features.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "prepare",
            "pilot",
            "features",
            "train",
            "reviews",
            "initial",
            "expand",
            "regression",
            "confirmation",
            "report",
            "run",
        ),
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--role", choices=tuple(COUNTS), default="calibration")
    args = parser.parse_args()
    data = Data(args.root)
    features = Features(data)
    try:
        with exclusive(data.root / "run.lock"):
            if args.command == "prepare":
                prepare(data)
            elif args.command == "pilot":
                pilot(data.teacher_pilot(), data.root / "teacher_pilot")
            elif args.command == "features":
                feature_stage(data, [args.role])
            elif args.command == "train":
                train_models(data, features)
            elif args.command == "reviews":
                teacher_stage(data, features, args.role)
            elif args.command == "initial":
                initial(data, features)
            elif args.command == "expand":
                expansion(data, features)
            elif args.command == "regression":
                historical(data, features)
            elif args.command == "confirmation":
                confirmation(data, features)
            elif args.command == "report":
                report(data)
            else:
                run(data)
    finally:
        features.close()
        data.close()
