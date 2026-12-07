"""Summarize frozen V3 evidence without inference, selection changes or adoption."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path("artifacts/module3_semantic_tiers_v3")
REPOSITORY = Path(__file__).resolve().parents[1]
DEFAULT_OVERRIDE = Path("configs/module3_selected_supplement_tiers.json")
SEMANTIC_OVERRIDE = Path("configs/module3_selected_semantic_tiers.json")
ROLES = ("calibration", "mining", "development")
HISTORY = ("formal", "confirmation")
FRESH = ("image_confirmation", "group_confirmation")
ROLE_NAMES = {
    "calibration": "自然校准集",
    "mining": "定向难例集",
    "development": "原开发集",
}
METRICS = ("ap", "ap50", "ap75")


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Evidence:
    """Record exactly which existing JSON bytes support the summary."""

    def __init__(self):
        self.hashes = {}

    def read(self, path):
        path = Path(path)
        if not path.exists():
            return None
        raw = path.read_bytes()
        self.hashes[str(path)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    def require(self, path):
        value = self.read(path)
        if value is None:
            raise ValueError(
                "Final semantic V3 conclusions are not ready: " + str(path)
            )
        return value


def check_gate(evidence, root, name, roles, frozen, counts):
    gate = evidence.require(root / f"{name}.json")
    results = {role: evidence.require(root / f"{role}.json") for role in roles}
    if (
        gate["candidate_sha256"] != evidence.hashes[str(root / "frozen_candidate.json")]
        or gate["evidence"]
        != {f"{r}.json": evidence.hashes[str(root / f"{r}.json")] for r in roles}
        or any(
            set(value["candidates"]) != {"candidate"}
            or value["identity"]["arms"] != {"candidate": frozen["policy"]}
            or (r in counts and counts[r] != value["images"])
            for r, value in results.items()
        )
        or gate["passed"]
        is not all(
            value["candidates"]["candidate"]["passed"] for value in results.values()
        )
    ):
        raise ValueError(
            "Semantic V3 follow-up does not match its frozen gate: " + name
        )
    return gate, results


def read_followup(evidence, root, selection, counts):
    roles = HISTORY + FRESH
    gates = dict(seed7_check=None, historical_gate=None, confirmation_gate=None)
    results = {}
    if selection["name"] is not None:
        frozen = evidence.require(root / "frozen_candidate.json")
        if (
            frozen["selected_candidate"] != selection["name"]
            or frozen["policy"] != selection["policy"]
        ):
            raise ValueError(
                "The runtime candidate differs from the developer selection"
            )
        seed = frozen["seed_check"]
        if seed["required"]:
            gates["seed7_check"] = evidence.require(root / "seed7_check.json")
            if gates["seed7_check"] != seed:
                raise ValueError("The seed check differs from the frozen candidate")
        if seed["passed"]:
            gates["historical_gate"], results = check_gate(
                evidence, root, "historical_gate", HISTORY, frozen, counts
            )
            if gates["historical_gate"]["passed"]:
                gates["confirmation_gate"], fresh = check_gate(
                    evidence, root, "confirmation_gate", FRESH, frozen, counts
                )
                results.update(fresh)
    for name in (*roles, "historical_gate", "confirmation_gate"):
        if (
            name not in results
            and not gates.get(name)
            and (root / f"{name}.json").exists()
        ):
            raise ValueError("Unexpected gated semantic V3 result: " + name)
    followup = {
        role: dict(
            status="已完成" if role in results else "未运行",
            images=results[role]["images"] if role in results else None,
            versions=(
                [
                    compact_version(
                        "当前默认 0.50", "baseline", None, results[role]["baseline"]
                    ),
                    compact_version(
                        "V3 冻结候选",
                        "followup",
                        selection["name"],
                        results[role]["candidates"]["candidate"],
                    ),
                ]
                if role in results
                else []
            ),
        )
        for role in roles
    }
    return followup, gates


def failed_checks(value):
    return [name for name, passed in value.get("checks", {}).items() if not passed]


def compact_version(name, stage, arm, value):
    counts = value["supplements"]
    return dict(
        label=name,
        stage=stage,
        arm=arm,
        per_class={
            category: {metric: scores[metric] for metric in METRICS}
            for category, scores in value["curves"]["per_class"].items()
            if category in ("1", "2", "3")
        },
        supplements={
            key: counts.get(key)
            for key in (
                "correct",
                "predicted",
                "false_positives",
                "precision",
                "lost_correct",
                "net_new_targets",
                "new_accepted",
                "new_correct",
                "new_precision",
                "removed_false",
                "removed_correct",
            )
        },
        teacher_failures=value.get("teacher_failures"),
        failed_checks=failed_checks(value),
        passed=value.get("passed"),
    )


def diagnostic(decision):
    if not decision:
        return None
    return decision.get("winner") or next(
        iter(decision.get("diagnostic_ranking", [])), None
    )


def percent(value):
    return "—" if value is None else f"{100 * value:.4f}%"


def fraction(correct, total):
    return "未记录" if correct is None or total is None else f"{correct}/{total}"


def produce(root=ROOT):
    """Write only conclusions.md and summary.json under the experiment root.

    Existing decisions are reported verbatim. No metric across different arms or
    cohorts is spliced into a synthetic model, and missing stages stay unrun.
    """
    root = Path(root)
    evidence = Evidence()
    protocol = evidence.require(root / "protocol.json")
    selection = evidence.require(root / "selection.json")
    decisions = {
        "initial": evidence.require(root / "initial_decision.json"),
        "expanded": evidence.require(root / "expansion_decision.json"),
    }
    selected_stage, selected_name = selection["stage"], selection["name"]
    decision_stage = "expanded" if decisions["expanded"]["winner"] else "initial"
    winner = decisions[decision_stage]["winner"]
    expected_stage = (
        "expanded"
        if decision_stage == "expanded"
        else "existing_only" if winner else "no_winner"
    )
    if (
        selected_stage != expected_stage
        or selected_name != winner
        or selection["policy"] != decisions[decision_stage].get("selected_policy")
    ):
        raise ValueError(
            "Semantic V3 final selection differs from its frozen decisions"
        )
    counts = protocol.get("cohort_isolation", {}).get("images", {})
    results, cohorts = {}, {}
    for role in ROLES:
        results[(role, "initial")] = evidence.require(root / f"{role}.json")
        results[(role, "expanded")] = evidence.require(root / f"{role}_expanded.json")
        initial, expanded = results[(role, "initial")], results[(role, "expanded")]
        if (
            initial["images"] != expanded["images"]
            or (role in counts and counts[role] != initial["images"])
            or initial["baseline"]["curves"]["per_class"]
            != expanded["baseline"]["curves"]["per_class"]
            or initial["baseline"]["supplements"] != expanded["baseline"]["supplements"]
        ):
            raise ValueError(
                "Initial and expanded comparisons have different controls: " + role
            )
        versions = [
            compact_version("当前默认 0.50", "baseline", None, initial["baseline"])
        ]
        for key, label in (("tier_v1", "V1 分级版"), ("tier_v2", "V2 分级版")):
            value = initial.get("references", {}).get(key)
            if value is not None:
                versions.append(compact_version(label, "reference", key, value))
        for stage, result in (("initial", initial), ("expanded", expanded)):
            is_selected = selected_name is not None and (
                (stage == "expanded") == (selected_stage == "expanded")
            )
            arm = selected_name if is_selected else diagnostic(decisions[stage])
            if result is not None and arm is not None:
                if arm not in result["candidates"]:
                    raise ValueError("Decision references a missing candidate: " + arm)
                label = (
                    "V3 冻结候选"
                    if is_selected
                    else f"V3 {'追加前' if stage == 'initial' else '追加后'}诊断方案"
                )
                versions.append(
                    compact_version(label, stage, arm, result["candidates"][arm])
                )
        cohorts[role] = dict(
            status="已完成", images=initial["images"], versions=versions
        )
    followup, gates = read_followup(evidence, root, selection, counts)

    training = evidence.read(root / "training.json")
    training_summary = None
    if training:
        training_summary = dict(
            images=training["images"],
            examples=training["examples"],
            **{
                key: training["training"].get(key)
                for key in (
                    "positives",
                    "negatives",
                    "hard_negatives",
                    "paired_rows",
                    "updates",
                    "seed",
                    "seconds",
                )
            },
        )
    pilot = evidence.read(root / "teacher_pilot/decision.json")
    pilot_summary = {}
    if pilot:
        for model in pilot["candidates"]:
            data = evidence.read(
                root / "teacher_pilot" / (model.replace(":", "_") + ".json")
            )
            if data is None:
                continue
            expected_hash = pilot.get("evidence", {}).get(model)
            path = root / "teacher_pilot" / (model.replace(":", "_") + ".json")
            if expected_hash and checksum(path) != expected_hash:
                raise ValueError("Teacher pilot evidence changed: " + model)
            classes = {}
            for gt in (1, 2, 3):
                rows = [r for r in data["records"] if r["gt_label"] == gt]
                expected = "dress" if gt == 3 else "non_dress"
                correct = sum(r["result"]["label"] == expected for r in rows)
                uncertain = sum(r["result"]["label"] == "uncertain" for r in rows)
                classes[str(gt)] = dict(
                    total=len(rows),
                    correct=correct,
                    uncertain=uncertain,
                    explicit_wrong=len(rows) - correct - uncertain,
                )
            pilot_summary[model] = dict(
                classes=classes,
                balanced_accuracy=data["balanced_accuracy"],
                seconds=data["seconds"],
                regions=len(data["records"]),
                prompts=sum(len(r["result"]["prompts"]) for r in data["records"]),
            )

    stages = []
    for path in sorted(root.glob("*_features.json")):
        value = evidence.read(path)
        stages.append(
            dict(
                kind="区域特征",
                role=value["role"],
                images=value["images"],
                regions=value["regions"],
                paired_rows=value.get("paired_rows"),
                reused_fg_regions=value.get("cached_regions"),
                summed_seconds=value.get("summed_image_seconds"),
                resume_seconds=value.get("elapsed_this_resume_seconds"),
                model_calls=None,
            )
        )
    for role in (
        *ROLES,
        "formal",
        "confirmation",
        "image_confirmation",
        "group_confirmation",
    ):
        records = []
        for path in sorted((root / "reviews" / role).glob("*.json")):
            value = evidence.read(path)
            if "job" in value and "result" in value:
                records.append(value)
        if records:
            prompts = {
                p["receipt_path"] for r in records for p in r["result"]["prompts"]
            }
            stages.append(
                dict(
                    kind="教师核验",
                    role=role,
                    images=len({r["job"]["image_id"] for r in records}),
                    regions=len(records),
                    summed_seconds=sum(r["result"]["seconds"] for r in records),
                    model_calls=len(prompts),
                    call_definition="去重后的已保存原始提示请求；未含失败且无完成收据的尝试",
                )
            )
    for role in ("formal", "confirmation", "image_confirmation", "group_confirmation"):
        value = evidence.read(root / f"{role}_baseline_capture.json")
        if value:
            stages.append(
                dict(
                    kind="真实主链捕获",
                    role=role,
                    images=value["images"],
                    model_calls=value.get("dino_calls"),
                    call_definition="GroundingDINO 调用；HQ-SAM 调用未在该汇总单独给出",
                    summed_seconds=None,
                )
            )
    evaluation_seconds = 0.0
    for value in results.values():
        if value:
            evaluation_seconds += value.get("seconds", 0.0)
    baseline_path = protocol.get("config", {}).get("baseline_release")
    baseline = dict(path=baseline_path, unchanged=None)
    if baseline_path:
        actual = Path(baseline_path)
        if not actual.is_absolute():
            actual = REPOSITORY / actual
        if actual.exists():
            now = checksum(actual)
            evidence.hashes[str(actual)] = now
            expected = protocol.get("input_sha256", {}).get(baseline_path)
            baseline.update(
                sha256=now,
                frozen_sha256=expected,
                unchanged=now == expected if expected else None,
            )
    override_path = REPOSITORY / DEFAULT_OVERRIDE
    override = dict(path=str(DEFAULT_OVERRIDE), present=override_path.is_file())
    if override["present"]:
        override["sha256"] = checksum(override_path)
        evidence.hashes[str(override_path)] = override["sha256"]
    semantic_path = REPOSITORY / SEMANTIC_OVERRIDE
    semantic_override = dict(
        path=str(SEMANTIC_OVERRIDE), present=semantic_path.is_file()
    )
    if semantic_override["present"]:
        semantic_override["sha256"] = checksum(semantic_path)
        evidence.hashes[str(semantic_path)] = semantic_override["sha256"]
    unchanged_default = (
        False
        if override["present"] or semantic_override["present"]
        else baseline["unchanged"]
    )
    summary = dict(
        schema_version=1,
        automatic_adoption=False,
        baseline_config=baseline,
        default_override=override,
        semantic_default_override=semantic_override,
        default_dispatch_unchanged=unchanged_default,
        selected_candidate=selected_name,
        selection_stage=selected_stage,
        decisions=decisions,
        cohorts=cohorts,
        training=training_summary,
        teacher_pilot=pilot_summary,
        stages=stages,
        followup=followup,
        gates=gates,
        timing=dict(
            feature_image_seconds_sum=sum(
                s.get("summed_seconds") or 0 for s in stages if s["kind"] == "区域特征"
            ),
            teacher_region_seconds_sum=sum(
                s.get("summed_seconds") or 0 for s in stages if s["kind"] == "教师核验"
            ),
            pilot_seconds_sum=sum(p["seconds"] for p in pilot_summary.values()),
            finite_grid_evaluation_seconds_sum=evaluation_seconds,
            end_to_end_wall_seconds=None,
        ),
        input_sha256=evidence.hashes,
        source_sha256=checksum(Path(__file__)),
    )
    lines = [
        "# 分级 V3：完整语义与服饰适配实验结论",
        "",
        "本报告从已保存证据生成，不运行模型、不重新选型、不改变当前默认版本。所有表格按同一个完整方案逐项列出，未拼接不同方案的最高分。",
        "",
        (
            f"开发选择：`{selected_name}`，阶段 `{selected_stage}`。"
            if selected_name
            else "开发没有通过全部门槛的候选；以下 V3 行为冻结排序的诊断方案，不代表已升级。"
        ),
        "",
        f"历史基线配置 SHA-256 与开跑记录{'一致' if baseline['unchanged'] is True else '不一致' if baseline['unchanged'] is False else '尚无法核对'}。正式入口优先级更高的分级配置文件{'存在，不能以旧基线哈希推断默认入口' if override['present'] else '不存在'}。本轮没有自动并入主线。",
        (
            "当前存在显式采用语义版本的默认标记；采用决策与本报告保留的实验自动判定分别记录，不能将旧基线文件未改理解为默认入口未切换。"
            if semantic_override["present"]
            else "当前没有语义版本默认标记。"
        ),
        "",
    ]
    for role, cohort in (cohorts | followup).items():
        if cohort["status"] != "已完成":
            continue
        lines += [f"## {ROLE_NAMES.get(role, role)}", ""]
        lines += [
            f"{cohort['images']} 张；该数据集单独比较，不能与其他抽样口径合并估计精度。",
            "",
            "| 完整方案 | 类别 | AP | AP50 | AP75 |",
            "|---|---|---:|---:|---:|",
        ]
        for version in cohort["versions"]:
            label = version["label"] + (
                f" `{version['arm']}`" if version["arm"] else ""
            )
            for category, name in (("1", "上装"), ("2", "下装"), ("3", "连衣裙")):
                scores = version["per_class"][category]
                lines.append(
                    f"| {label} | {name} | "
                    + " | ".join(percent(scores[m]) for m in METRICS)
                    + " |"
                )
        lines += [
            "",
            "| 完整方案 | 正确补报/全部补报 | 补报精度 | 误报 | 丢失原正确目标 | 新增正确/新增补报 | 新增精度 | 新增覆盖目标 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for version in cohort["versions"]:
            c = version["supplements"]
            lines.append(
                f"| {version['label']} `{version['arm'] or 'current'}` | {fraction(c['correct'], c['predicted'])} | {percent(c['precision'])} | {c['false_positives']} | {c['lost_correct']} | {fraction(c['new_correct'], c['new_accepted'])} | {percent(c['new_precision'])} | {c['net_new_targets']} |"
            )
        lines.append("")
        for version in cohort["versions"]:
            if version["stage"] in ("initial", "expanded"):
                lines.append(
                    f"`{version['arm']}` 未过项目："
                    + ("、".join(version["failed_checks"]) or "无")
                    + f"；教师工程失败计数 {version['teacher_failures']}。"
                )
        lines += [
            "",
            "本表的补报精度是增量找回口径：只有离线匹配明确归为连衣裙（class_targets==3）的补报，且其对应 GT 尚未被原始类别已为连衣裙的预测以 mask IoU≥0.5 覆盖，才有资格获得信用；同一 GT 在全部补报中最多记一次。分母是全部补报条数。表中“误报”沿用 false_positives 字段名，数值为全部补报减新增目标信用，包含重复补报、歧义匹配和原始预测已覆盖的目标，不等于每条都在视觉上不是连衣裙，也不等同标准检测误报。新增精度只统计本方案新增补报条目获得信用的比例。AP 另按类别、分数排序及各 IoU 阈值独立匹配，不能把这套增量信用的正确/未记信用数当作 AP 的 TP/FP。新增覆盖目标不包含当前版补报已覆盖的目标，旧目标丢失单列；正确目标的净变化应按本方案正确数减当前版正确数计算。0/0 记为无可计算比例，不记为 0% 或 100%。",
            "",
        ]
    lines += ["## 选型门槛", ""]
    for stage, decision in decisions.items():
        if decision is not None:
            arm = diagnostic(decision)
            checks = decision.get("checks", {}).get(arm, {})
            missed = [name for name, passed in checks.items() if not passed]
            lines += [
                f"- `{stage}`：winner=`{decision.get('winner')}`；展示方案 `{arm}` 的选型失败条件为"
                + ("、".join(missed) or "无")
                + "。"
            ]
    lines += ["", "## 训练和教师试跑能说明什么", ""]
    if training_summary:
        t = training_summary
        lines += [
            f"冻结训练图 {t['images']} 张，明确匹配候选 {t['examples']} 条，其中连衣裙 {t['positives']}、上下装 {t['negatives']}。实际满足旧已放行且明确错误条件的加权难负例只有 **{t['hard_negatives']} 条**；不能把难负例 2 倍权重解释成已经有大量难负例参与训练。配对监督 {t['paired_rows']} 行，更新 {t['updates']} 次，训练记录 {t['seconds']:.2f} 秒。",
            "",
        ]
    lines += [
        "教师试跑来自 train 中定向选出的难例区域，不是自然验证准确率。下表的正确数以全部该 GT 类别区域为分母，不确定仍留在分母。",
        "",
        "| 模型 | GT 类别 | 正确/全部 | 显式误判 | 不确定 |",
        "|---|---|---:|---:|---:|",
    ]
    for model, value in pilot_summary.items():
        for category, name in (("1", "上装"), ("2", "下装"), ("3", "连衣裙")):
            c = value["classes"][category]
            lines.append(
                f"| {model} | {name} | {c['correct']}/{c['total']} | {c['explicit_wrong']} | {c['uncertain']} |"
            )
    lines += [
        "",
        "教师对标注连衣裙的接受能力有限；双表述一致只说明结果稳定，不能当成类别正确的保证。掩码 IoU 达到匹配线也不证明整件完整。",
        "",
        "## 实际执行范围与耗时",
        "",
        "| 阶段 | 数据角色 | 图像/区域 | 调用数 | 累计耗时 |",
        "|---|---|---:|---:|---:|",
    ]
    for stage in stages:
        seconds = stage.get("summed_seconds")
        lines.append(
            f"| {stage['kind']} | {stage['role']} | {stage.get('images', '—')}/{stage.get('regions', '—')} | {stage['model_calls'] if stage['model_calls'] is not None else '未单独记账'} | {f'{seconds:.2f} 秒' if seconds is not None else '未汇总'} |"
        )
    lines += [
        "",
        f"两模型教师试跑共 {sum(v['regions'] for v in pilot_summary.values())} 次区域判定、{sum(v['prompts'] for v in pilot_summary.values())} 份原始提示请求，记录耗时求和 {summary['timing']['pilot_seconds_sum']:.2f} 秒。初始/扩展有限网格评测记录求和 {evaluation_seconds:.2f} 秒。",
        "",
        "区域数不是模型前向调用数。教师表按唯一已完成区域收据去重，初始与扩展核验复用的区域不重复累加。上述耗时是阶段或逐图记录之和；断点恢复、模型加载、并行和文件处理使它不能等同整轮墙钟耗时，当前没有可靠的端到端墙钟总计。原生检测/掩码缓存复用不被计成本轮真实检测或分割。",
        "",
    ]
    for role, status in followup.items():
        lines.append(
            f"- `{role}`：{status['status']}"
            + (
                f"，{status['images']} 张。"
                if status["images"] is not None
                else "；未产生对应评测结果，不预报指标。"
            )
        )
    for name, gate in gates.items():
        if gate is not None:
            lines.append(f"- `{name}` {'通过' if gate['passed'] else '未通过'}。")
    lines += [
        "",
        "未启动的历史回归或新图确认继续受开发及历史门槛约束。官方 test 未进入本报告。所有输入文件哈希、固定方案名、逐项失败条件和原始数值保存于 `summary.json`。",
        "",
    ]
    root.mkdir(parents=True, exist_ok=True)
    (root / "conclusions.md").write_text("\n".join(lines), encoding="utf-8")
    (root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    result = produce(args.root)
    print(
        json.dumps(
            dict(
                selected=result["selected_candidate"],
                output=str(args.root / "conclusions.md"),
            ),
            ensure_ascii=False,
        )
    )
