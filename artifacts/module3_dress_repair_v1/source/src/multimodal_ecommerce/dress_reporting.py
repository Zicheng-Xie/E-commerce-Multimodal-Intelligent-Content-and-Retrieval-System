"""Evidence-backed reporting, complete-cache recovery and gated mainline adoption."""

from __future__ import annotations

import html
import subprocess
import sys
import time
from pathlib import Path

from multimodal_ecommerce.dress_inference import (
    completed,
    progress,
    read,
    verify,
)
from multimodal_ecommerce.grounded_segmentation import digest, dump, iter_rows
from multimodal_ecommerce.segmentation import sha256_file


def replace_block(path, marker, text):
    path = Path(path)
    content = path.read_text(encoding="utf-8")
    start = f"<!-- {marker}:begin -->"
    end = f"<!-- {marker}:end -->"
    block = start + "\n" + text.strip() + "\n" + end
    if start in content:
        before, rest = content.split(start, 1)
        _, after = rest.split(end, 1)
        content = before + block + after
    else:
        first, sep, tail = content.partition("\n")
        content = first + "\n\n" + block + "\n" + sep + tail
    path.write_text(content, encoding="utf-8")


def table(metrics):
    lines = ["|方案／类别|AP|AP50|AP75|GT数|预测数|", "|---|---:|---:|---:|---:|---:|"]
    for name, values in metrics.items():
        for c, label in [("1", "上装"), ("2", "下装"), ("3", "连衣裙")]:
            v = values["per_class"][c]
            lines.append(
                f"|{name}／{label}|{100*v['ap']:.2f}%|{100*v['ap50']:.2f}%|{100*v['ap75']:.2f}%|{v['ground_truth']}|{v['predictions']}|"
            )
    return "\n".join(lines)


def report(root):
    root = Path(root)
    p = progress(root)
    lines = [
        "# 连衣裙专项：原规模真实推理与服饰适配",
        "",
        "本轮固定原512张train、500张开发、5000张历史诊断图；两套大模型权重冻结，但每张图实际重新执行GroundingDINO和原生HQ-only。旧实验预测仅用于一致性比较，不作为推理输入。",
        "",
        "|清单|实际完成|总数|",
        "|---|---:|---:|",
    ]
    for s, v in p.items():
        lines.append(f"|{s}|{v['done']}|{v['total']}|")
    if (root / "decision.json").exists():
        d = read(root / "decision.json")
        lines += [
            "",
            f"开发集冻结候选：**{d['selected']}**；开发升级条件通过：**{d['development_gate_passed']}**；种子7改善方向一致：**{d['seed7_direction_agrees']}**。",
            "",
            table(
                {
                    "本轮H1_AP50": d["baseline"],
                    d["selected"]: d["candidates"][d["selected"]],
                }
            ),
            "",
            "开发集用于选型，不是独立未见验收；只有唯一冻结候选进入5000图。若开发条件未通过，后续5000图仍属于诊断，不允许据此升级。",
        ]
        (root / "development_metrics.csv").write_text(
            _csv_rows(d["baseline"], d["candidates"][d["selected"]]), encoding="utf-8"
        )
    for split in ("development", "formal"):
        output = root / "evaluation" / split
        if not (output / "metrics.json").exists():
            continue
        metrics = read(output / "metrics.json")
        gate = read(output / "gate.json")
        summary = read(output / "dress_summary.json")
        receipt = read(output / "run_receipt.json")
        lines += [
            "",
            f"## {split}完整结果",
            "",
            table(metrics),
            "",
            f"总体AP：当前版本 **{metrics['baseline']['mean_ap']*100:.4f}%** → 候选 **{metrics['candidate']['mean_ap']*100:.4f}%**；升级条件通过：**{gate['passed']}**。",
            "",
            f"真实DINO调用{receipt['actual_calls']['dino']}次，HQ-SAM编码{receipt['actual_calls']['sam_encode']}次、解码{receipt['actual_calls']['sam_decode']}批。每进程耗时相加为{receipt['process_seconds_sum']/60:.2f}分钟，不等于并行墙钟时间。",
            "",
            "### 连衣裙逐目标覆盖诊断（非一对一AP漏检）",
            "",
            "|事件|当前版本|候选|",
            "|---|---:|---:|",
        ]
        reasons = sorted(
            set(summary["baseline"]["counts"]) | set(summary["candidate"]["counts"])
        )
        for reason in reasons:
            chinese = {
                "no_correct_mask50": "缺少类别正确且轮廓达标的候选",
                "whole_dress_wrong_class": "存在整件轮廓达标但错类的候选",
                "whole_wrong_without_correct": "没有正确候选，但已有整件错类候选",
                "split_geometric_candidate": "疑似被拆成上下装（几何筛查）",
                "split_without_correct_geometric": "没有正确候选且疑似拆分（几何筛查）",
                "correct_candidate_present": "已有类别正确且轮廓达标的候选",
                "no_covering_box50": "缺少覆盖整件的候选框",
                "same_class_box_mask_low": "同类框覆盖，但轮廓未达标",
            }.get(reason, reason)
            lines.append(
                f"|{chinese}|{summary['baseline']['counts'].get(reason, 0)}|{summary['candidate']['counts'].get(reason, 0)}|"
            )
        lines += [
            "",
            "拆分与反向误判由固定几何规则筛查，自动数量不等于视觉核查确认。细类统计属于错误分布，不是13类AP。",
            "",
            f"[完整指标]({('evaluation/'+split+'/metrics.json')}) · [逐目标事件]({('evaluation/'+split+'/dress_events.json')}) · [案例页]({('evaluation/'+split+'/cases/index.html')})",
        ]
        (output / "metrics.csv").write_text(
            _csv_rows(metrics["baseline"], metrics["candidate"]), encoding="utf-8"
        )
        _case_index(output)
    adoption = (
        read(root / "adoption.json") if (root / "adoption.json").exists() else None
    )
    if adoption:
        lines += [
            "",
            "## 主线结论",
            "",
            adoption["conclusion"],
            "",
            "完整5000图为已曝光历史诊断集；原1000图及test未运行。本轮未租服务器、未训练大模型、未上传GitHub。",
        ]
    lines += [
        "",
        "## 复现与恢复",
        "",
        "```bash",
        "PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_repair.py resume",
        "```",
        "",
        "相同协议只跳过本轮已提交且哈希匹配的真实预测；旧实验缓存不能替代未运行的图片。协议、模型或代码变更拒绝复用。",
        "",
        "鞋包帽预研见[数据与小目标方案](../../docs/module3_accessory_preparation.md)。新增六类识别尚未执行，不计入三类成绩。",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    state = "已完成" if adoption else "执行中"
    short = f"""## 连衣裙专项真实推理：{state}

本轮沿用原512／500／5000张清单，重新运行GroundingDINO和原生HQ-only；分别完成{p['train']['done']}／512、{p['development']['done']}／500、{p['formal']['done']}／5000张。D1补充连衣裙评分，D2验证连衣裙与上下装类别纠正；不直接合并上下装mask。大模型权重冻结，轻量头只在官方train拟合。

{adoption['conclusion'] if adoption else '默认仍为H1_AP50，新分支尚未完成整体评测，不提前宣称改善或升级。'}

[本轮报告](../artifacts/module3_dress_repair_v1/report.md) · [鞋包帽准备](module3_accessory_preparation.md)
"""
    replace_block("docs/module3_status.md", "module3-dress-study", short)
    return lines


def _csv_rows(baseline, candidate):
    rows = ["scheme,category,AP,AP50,AP75,GT,predictions"]
    for name, metrics in [("H1_AP50_fresh", baseline), ("candidate", candidate)]:
        for c, v in metrics["per_class"].items():
            rows.append(
                f"{name},{c},{v['ap']:.12f},{v['ap50']:.12f},{v['ap75']:.12f},{v['ground_truth']},{v['predictions']}"
            )
    return "\n".join(rows) + "\n"


def _case_index(output):
    folder = output / "cases"
    selection = read(folder / "selection.json")
    lines = [
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>连衣裙固定案例</title>',
        "<style>body{font:16px Arial,sans-serif;max-width:1450px;margin:32px auto;color:#223}img{width:100%;border:1px solid #ddd}figure{margin:24px 0}code{background:#f2f5f8}</style>",
        "<h1>连衣裙固定案例：原图 / GT / 当前版本 / 候选</h1>",
        "<p>按每种事件与结果的图像ID取前六张；几何拆分候选未经人工确认时不写为已证实。</p>",
    ]
    for image_id in selection["image_ids"]:
        name = image_id.replace("/", "_") + ".png"
        tags = [k for k, v in selection["groups"].items() if image_id in v]
        lines.append(
            f'<figure><figcaption>{html.escape(image_id)} · {html.escape(", ".join(tags))}</figcaption><img src="{name}"></figure>'
        )
    lines.append("</html>")
    (folder / "index.html").write_text("\n".join(lines), encoding="utf-8")


def recovery_check(root):
    """Verify all 6012 committed forwards without constructing/fitting any model."""
    import unittest.mock as mock

    root = Path(root)
    spec = verify(root)
    identity = digest(spec)
    from multimodal_ecommerce.grounded_segmentation import (
        file_bundle_identity,
        verify_input,
    )

    for kind in ("dino", "sam"):
        current = file_bundle_identity(spec["parent_selection"]["base"][kind + "_path"])
        if current != spec["models"][kind]:
            raise ValueError("Frozen pretrained model identity changed")
    tracked = list((root / "fresh").rglob("*.npz")) + list(
        (root / "fresh").rglob("*.json")
    )
    tracked += list((root / "checkpoints").glob("*"))
    before = {str(p): sha256_file(p) for p in tracked if p.is_file()}
    started = time.perf_counter()
    counts = {}
    with (
        mock.patch(
            "multimodal_ecommerce.selected_segmentation.SelectedPredictor.__init__",
            side_effect=AssertionError("No model construction on recovery"),
        ),
        mock.patch(
            "multimodal_ecommerce.dress_study.fit_head",
            side_effect=AssertionError("No fitting on recovery"),
        ),
        mock.patch(
            "multimodal_ecommerce.dress_study.fit_classifier",
            side_effect=AssertionError("No fitting on recovery"),
        ),
    ):
        for split, expected in spec["config"]["counts"].items():
            rows = list(iter_rows(root / "subsets" / (split + ".jsonl")))
            for row in rows:
                verify_input(row)
            counts[split] = sum(
                completed(root, split, row, identity) is not None for row in rows
            )
            if counts[split] != expected:
                raise ValueError("Incomplete full-scale recovery")
        from multimodal_ecommerce.dress_study import load_candidate

        load_candidate(read(root / "decision.json"))
    after = {str(p): sha256_file(p) for p in tracked if p.is_file()}
    if before != after:
        raise ValueError("Recovery changed committed files")
    result = dict(
        status="passed",
        images=counts,
        files_unchanged=len(before),
        seconds=time.perf_counter() - started,
        inference_constructed=False,
        training_repeated=False,
    )
    dump(root / "resume_receipt.json", result)
    return result


def finish(root):
    """Promote only a complete, tested candidate; preserve existing release otherwise."""
    root = Path(root)
    recovery_check(root)
    runtime_smoke(root)
    tests = [
        "tests/test_module3_dress_repair.py",
        "tests/test_module3_ap50.py",
        "tests/test_module3_adopted.py",
        "tests/test_module3_selected.py",
    ]
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        *tests,
        "--junitxml",
        str(root / "tests.xml"),
    ]
    result = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    (root / "tests.log").write_text(result.stdout, encoding="utf-8")
    dump(
        root / "test_receipt.json",
        dict(
            status="passed" if result.returncode == 0 else "failed",
            returncode=result.returncode,
            tests=tests,
        ),
    )
    decision = read(root / "decision.json")
    formal = root / "evaluation/formal"
    gate = read(formal / "gate.json")
    receipt = read(formal / "run_receipt.json")
    passed = (
        decision["development_gate_passed"]
        and decision["seed7_direction_agrees"]
        and gate["passed"]
        and receipt["images"] == 5000
        and receipt["actual_calls"]["dino"] == 5000
        and result.returncode == 0
    )
    if passed:
        evidence = [
            root / "decision.json",
            root / "experiment_protocol.json",
            root / "inference_protocol.json",
            formal / "gate.json",
            formal / "run_receipt.json",
            formal / "metrics.json",
            root / "test_receipt.json",
            root / "resume_receipt.json",
        ]
        evidence += [Path(v["path"]) for v in decision["checkpoints"].values()]
        config = dict(
            schema_version=3,
            selected_candidate="H1_AP50_DRESS_" + decision["selected"],
            effective_mask_mode="hq_only",
            parent_release="configs/module3_selected_v2.json",
            decision=str(root / "decision.json"),
            formal_gate=str(formal / "gate.json"),
            formal_receipt=str(formal / "run_receipt.json"),
            evidence={str(p): sha256_file(p) for p in evidence},
            adoption=dict(
                basis="gated_development_and_known5000",
                passed=True,
                test_used=False,
                confirmation_status="not_run_known_diagnostic_only",
            ),
        )
        dump(Path("configs/module3_selected_v3.json"), config)
        from multimodal_ecommerce.segmentation_release import load_release

        load_release(Path("configs/module3_selected_v3.json"))
        # This public default changes only after every full-scale gate is passed.
        entry = Path("scripts/module3_selected.py")
        text = (
            entry.read_text(encoding="utf-8")
            .replace(
                'default=Path("configs/module3_selected_v2.json")',
                'default=Path("configs/module3_selected_v3.json")',
            )
            .replace(
                'default=Path("artifacts/module3_selected_v2/predictions")',
                'default=Path("artifacts/module3_selected_v3/predictions")',
            )
        )
        entry.write_text(text, encoding="utf-8")
        conclusion = f"开发集与完整5000图均通过既定条件，种子7方向一致，默认采用{config['selected_candidate']}；历史H1_AP50保留。"
    else:
        conclusion = f"本轮冻结候选{decision['selected']}未同时满足全部升级条件，默认保留H1_AP50。完整真实推理与诊断结果保留，不降低原门槛。"
    dump(
        root / "adoption.json",
        dict(
            adopted=bool(passed),
            conclusion=conclusion,
            development_passed=decision["development_gate_passed"],
            formal_passed=gate["passed"],
            seed7_direction_agrees=decision["seed7_direction_agrees"],
            tests_passed=result.returncode == 0,
        ),
    )
    report(root)
    text = f"## 连衣裙专项接入结果\n\n{conclusion}\n\n本轮真实运行512／500／5000张，未读取原保留1000图或test。新功能已接入统一实验入口，未通过门槛的分支保持可选，不替换默认推理。\n\n[实测报告](../artifacts/module3_dress_repair_v1/report.md) · [鞋包帽准备](module3_accessory_preparation.md)"
    replace_block("docs/module3_mainline.md", "module3-dress-pending", text)
    architecture = Path("docs/module3_architecture.md")
    architecture_text = architecture.read_text(encoding="utf-8").replace(
        "连衣裙适配与真实推理（评测中）", "连衣裙适配与真实推理（已完成）"
    )
    architecture_text = architecture_text.replace(
        "以下是本轮实验工程，默认发布仍为H1_AP50；只有500图开发、5000图完整回归及种子复验通过后才开启新的默认适配。",
        "本轮实验工程已完成。" + conclusion,
    )
    if passed:
        architecture_text = architecture_text.replace(
            "### 当前已发布H1_AP50架构", "### 父版本H1_AP50架构（保留对照）"
        )
        status = Path("docs/module3_status.md")
        status.write_text(
            status.read_text(encoding="utf-8").replace(
                "## 当前采用版本\n", "## 上一阶段采用版本（历史对照）\n", 1
            ),
            encoding="utf-8",
        )
        mainline = Path("docs/module3_mainline.md")
        mainline_text = (
            mainline.read_text(encoding="utf-8")
            .replace(
                "# 模块三当前主线：HQ-only＋上装/下装评分",
                "# 模块三当前主线：HQ-only＋服饰评分与连衣裙适配",
                1,
            )
            .replace(
                "当前默认版本为`H1_AP50`，配置为`configs/module3_selected_v2.json`。",
                "以下为父版本历史说明；当前默认版本与配置见本页顶部连衣裙专项接入结果。",
                1,
            )
        )
        mainline.write_text(mainline_text, encoding="utf-8")
    architecture.write_text(architecture_text, encoding="utf-8")
    status = Path("docs/module3_status.md")
    status_text = status.read_text(encoding="utf-8")
    beginning = status_text.index("## 下一步\n")
    ending = status_text.index("\n## ", beginning + 4)
    next_text = (
        "## 下一步\n\n连衣裙专项原512／500／5000图真实推理与对照已完成。" + conclusion
    )
    next_text += "后续按本轮整件错类、缺少覆盖框、疑似拆分及视觉核查结果安排独立优化；评分提高不能替代检测召回或轮廓修复。鞋包帽在数据标注边界确认后建立独立基线，13类二级预测仍待接入。原保留1000图与test继续隔离，不在已完成5000图继续调参。\n"
    status.write_text(
        status_text[:beginning] + next_text + status_text[ending:], encoding="utf-8"
    )
    if result.returncode != 0:
        raise RuntimeError(
            "Regression checks failed; inspect tests.log before completion"
        )
    return bool(passed)


def runtime_smoke(root):
    """Two additional real forwards validate the annotation-free runtime wrapper."""
    import numpy as np
    from multimodal_ecommerce.dress_inference import instrument
    from multimodal_ecommerce.dress_runtime import DressPredictor
    from multimodal_ecommerce.grounded_segmentation import load_prediction
    from multimodal_ecommerce.segmentation_release import load_heads, load_release

    root = Path(root)
    if (root / "runtime_smoke.json").exists():
        record = read(root / "runtime_smoke.json")
        if (
            record["decision_sha256"] != sha256_file(root / "decision.json")
            or record["status"] != "passed"
        ):
            raise ValueError("Runtime smoke identity changed")
        return record
    spec = verify(root)
    baseline = load_release(Path(spec["config"]["baseline_release"]))
    runtime = DressPredictor(
        dict(parent=baseline["parent"], dress_decision=read(root / "decision.json")),
        load_heads(baseline),
    )
    counters = instrument(runtime.predictor)
    results = []
    for row in list(iter_rows(root / "subsets/development.jsonl"))[:2]:
        for key in counters:
            counters[key] = 0
        actual, timing = runtime.predict(row["image_path"])
        expected = load_prediction(
            root
            / "evaluation/development/predictions"
            / (row["image_id"].replace("/", "_") + ".npz")
        )
        fields = {
            k: bool(np.array_equal(actual[k], expected[k]))
            for k in (
                "labels",
                "boxes",
                "masks",
                "scores",
                "original_labels",
                "original_detection_scores",
            )
        }
        if not all(fields.values()) or counters["dino"] != 1:
            raise ValueError(
                "Real image-only dress runtime differs from evaluated candidate"
            )
        results.append(
            dict(
                image_id=row["image_id"],
                checks=fields,
                calls=dict(counters),
                timing=timing,
            )
        )
    record = dict(
        status="passed",
        images=2,
        additional_qa_forwards=2,
        unique_campaign_images=6012,
        decision_sha256=sha256_file(root / "decision.json"),
        results=results,
        gt_used_at_inference=False,
    )
    dump(root / "runtime_smoke.json", record)
    return record
