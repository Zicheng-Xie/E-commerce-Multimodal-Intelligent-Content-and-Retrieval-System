"""Evidence tables, recovery checks and conditional release for dress quality v2."""

from __future__ import annotations

import html
from pathlib import Path
import subprocess
import sys
import time
from unittest import mock

from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.dress_quality_inference import branches_for, completed, progress, stem, verify
from multimodal_ecommerce.grounded_segmentation import digest, dump, iter_rows
from multimodal_ecommerce.segmentation import sha256_file


def replace_block(path, marker, text):
    path = Path(path)
    old = path.read_text(encoding="utf-8")
    start, end = f"<!-- {marker}:begin -->", f"<!-- {marker}:end -->"
    block = start+"\n"+text.strip()+"\n"+end
    if start in old:
        a, b = old.index(start), old.index(end)+len(end)
        new = old[:a]+block+old[b:]
    else:
        first, rest = old.split("\n", 1)
        new = first+"\n\n"+block+"\n"+rest
    path.write_text(new, encoding="utf-8")


def table(metrics):
    lines = ["|方案|连衣裙AP|AP50|AP75|总体AP|", "|---|---:|---:|---:|---:|"]
    for name, m in metrics.items():
        c = m["per_class"]["3"]
        lines.append(f"|{name}|{c['ap']*100:.4f}%|{c['ap50']*100:.4f}%|{c['ap75']*100:.4f}%|{m['mean_ap']*100:.4f}%|")
    return "\n".join(lines)


def report(root):
    root = Path(root)
    counts = progress(root)
    d = read(root / "decision.json") if (root / "decision.json").exists() else None
    adoption = read(root / "adoption.json") if (root / "adoption.json").exists() else None
    lines = ["# 模块三：连衣裙精细评分与轮廓优化", "",
             "## 承接与方法", "",
             "以当前v3连衣裙线性评分为基线，保持GroundingDINO与原生HQ-SAM HQ-only。比较原框、宽高扩大5%、扩大10%，以及IoU≥0.5二元评分与0.50至0.95十阈值质量分档。上装、下装完整保留。",
             "", "## 数据与实际进度", "",
             "|用途|本轮完成|固定总数|", "|---|---:|---:|"]
    for s, r in counts.items():
        lines.append(f"|{s}|{r['done']}|{r['total']}|")
    lines += ["", "同一原始清单，不重新抽样。每图重新检测，有候选时重新编码与解码；仅在本轮共享图像编码。开发500图用于选型，已知5000图用于冻结方案回归，二者均已曝光；不是全量validation或未见确认集。保留1000图与test未使用。"]
    if d:
        lines += ["", "## 六组开发对照", "", table(d["candidates"]), "",
                  f"唯一冻结候选：**{d['selected']}**；开发条件通过：**{d['development_gate_passed']}**；种子7三项方向一致：**{d['seed7_direction_agrees']}**。",
                  "", "未通过开发条件的最佳候选仍完成5000图诊断，但不能因此自动升级。"]
        csv = ["scheme,category,AP,AP50,AP75,GT,predictions"]
        for n, m in d["candidates"].items():
            for c, v in m["per_class"].items():
                csv.append(f"{n},{c},{v['ap']:.12f},{v['ap50']:.12f},{v['ap75']:.12f},{v['ground_truth']},{v['predictions']}")
        (root / "development_metrics.csv").write_text("\n".join(csv)+"\n", encoding="utf-8")
    for split in ("development", "formal"):
        output = root / "evaluation" / split
        if not (output / "metrics.json").exists():
            continue
        metrics, g, geom = (read(output / name) for name in ("metrics.json", "gate.json", "geometry.json"))
        receipt = read(output / "run_receipt.json")
        lines += ["", f"## {split}：当前v3与冻结候选", "", table(metrics), "",
                  "|类别|当前AP|候选AP|当前AP50|候选AP50|当前AP75|候选AP75|", "|---|---:|---:|---:|---:|---:|---:|"]
        csv = ["scheme,category,AP,AP50,AP75,GT,predictions"]
        for c, cn in (("1", "上装"), ("2", "下装"), ("3", "连衣裙")):
            a, b = metrics["baseline"]["per_class"][c], metrics["candidate"]["per_class"][c]
            lines.append(f"|{cn}|{a['ap']*100:.4f}%|{b['ap']*100:.4f}%|{a['ap50']*100:.4f}%|{b['ap50']*100:.4f}%|{a['ap75']*100:.4f}%|{b['ap75']*100:.4f}%|")
        for n, m in metrics.items():
            for c, v in m["per_class"].items():
                csv.append(f"{n},{c},{v['ap']:.12f},{v['ap50']:.12f},{v['ap75']:.12f},{v['ground_truth']},{v['predictions']}")
        (output / "metrics.csv").write_text("\n".join(csv)+"\n", encoding="utf-8")
        lines += ["", "### 不依赖评分排序的连衣裙轮廓检查", "",
                  "|指标|当前v3|候选|", "|---|---:|---:|"]
        for k, cn in (("mean_best_iou", "逐GT最佳同类mask IoU"), ("mean_best_dice", "对应Dice"), ("coverage50", "同类mask覆盖率@0.5")):
            lines.append(f"|{cn}|{geom['baseline']['3'][k]:.6f}|{geom['candidate']['3'][k]:.6f}|")
        lines += ["", "该检查允许逐GT独立查找最佳候选，缺失记0；用于区分实际轮廓变化和评分排序变化，不替代一对一AP。检测框保持原值，扩大的是分割提示框。",
                  "", f"升级条件：**{g['passed']}**。真实DINO调用{receipt['actual_calls']['dino']}次，HQ-SAM编码{receipt['actual_calls']['sam_encode']}次，解码{receipt['actual_calls']['sam_decode']}批。",
                  f"进程耗时相加{receipt['process_seconds_sum']/60:.2f}分钟；观测执行跨度{receipt['observed_span_seconds']/60:.2f}分钟，可能包含暂停和等待。单进程历史峰值RSS {receipt['max_worker_rss_bytes']/2**30:.2f}GiB。",
                  "", f"[逐项门槛](evaluation/{split}/gate.json) · [分组指标](evaluation/{split}/groups.json) · [错误分类](evaluation/{split}/prediction_errors.json) · [固定案例](evaluation/{split}/cases/index.html)"]
        selection = read(output / "cases/selection.json")
        page = ["<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>连衣裙质量优化案例</title>",
                "<style>body{max-width:1500px;margin:32px auto;font:16px Arial,sans-serif;color:#233}img{width:100%;border:1px solid #ddd}figure{margin:30px 0}</style>",
                "<h1>原图 / GT / 当前v3 / 本轮候选</h1><p>按图像ID固定选择改善、无变化、退步和错误事件案例；自动拆分筛查不等于人工确认。</p>"]
        for image_id in selection["image_ids"]:
            tags = [k for k, v in selection["groups"].items() if image_id in v]
            page.append(f"<figure><figcaption>{html.escape(image_id)} · {html.escape(', '.join(tags))}</figcaption><img loading='lazy' src='{image_id.replace('/', '_')}.png'></figure>")
        page.append("</html>")
        (output / "cases/index.html").write_text("\n".join(page), encoding="utf-8")
    if adoption:
        lines += ["", "## 主线结论", "", adoption["conclusion"]]
    lines += ["", "## 复现与恢复", "", "```bash",
              "PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_dress_quality.py resume",
              "```", "", "配置、源码、权重、图片、标注、分支与预测文件均绑定哈希。同协议恢复仅复用本轮已完成结果。大模型权重冻结，仅训练train侧linear头；未租服务器，未上传GitHub。"]
    (root / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    state = "已完成" if adoption else "执行中"
    summary = f"## 连衣裙精细评分与轮廓优化：{state}\n\n当前v3作为基线；本轮固定原512／500／5000张，新增十阈值质量评分与5%／10%分割提示框对照。真实推理完成train {counts['train']['done']}/512、开发 {counts['development']['done']}/500、已知回归 {counts['formal']['done']}/5000。\n\n"
    summary += adoption["conclusion"] if adoption else "尚未完成最终评测，默认仍为v3，不提前采用候选。"
    summary += "\n\n[本轮报告](../artifacts/module3_dress_quality_v2/report.md) · [实现说明](module3_dress_quality.md)"
    replace_block("docs/module3_status.md", "dress-quality-v2", summary)
    return lines


def recovery_check(root):
    from multimodal_ecommerce.grounded_segmentation import file_bundle_identity, verify_input
    root = Path(root)
    p = verify(root)
    for name in ("dino", "sam"):
        if file_bundle_identity(p["parent_selection"]["base"][name+"_path"]) != p["models"][name]:
            raise ValueError("Pretrained model identity changed")
    files = [f for f in (root / "fresh").rglob("*") if f.is_file()]
    files += [f for f in (root / "checkpoints").glob("*") if f.is_file()]
    before = {str(f): sha256_file(f) for f in files}
    counts = {}
    started = time.perf_counter()
    with mock.patch("multimodal_ecommerce.dress_quality_inference.BranchPredictor", side_effect=AssertionError("No new model on recovery")), mock.patch("multimodal_ecommerce.dress_quality_study.fit_head", side_effect=AssertionError("No retraining on recovery")):
        for split, n in p["config"]["counts"].items():
            branches = branches_for(root, split)
            rows = list(iter_rows(root / "subsets" / (split+".jsonl")))
            for row in rows:
                verify_input(row)
            counts[split] = sum(completed(root, split, row, digest(p), branches) is not None for row in rows)
            if counts[split] != n:
                raise ValueError("Incomplete full-scale recovery")
        from multimodal_ecommerce.dress_quality_study import training
        training(root)
    if before != {str(f): sha256_file(f) for f in files}:
        raise ValueError("Recovery modified frozen predictions/checkpoints")
    result = dict(status="passed", counts=counts, files_unchanged=len(files),
                  seconds=time.perf_counter()-started, model_reloaded=False, retrained=False)
    dump(root / "resume_receipt.json", result)
    return result


def runtime_check(root):
    import numpy as np
    from multimodal_ecommerce.dress_quality_runtime import QualityRuntime
    from multimodal_ecommerce.dress_inference import instrument
    from multimodal_ecommerce.grounded_segmentation import load_prediction
    root = Path(root)
    p = verify(root)
    runtime = QualityRuntime(p["config"]["baseline_release"], root / "decision.json")
    calls = instrument(runtime.predictor)
    results = []
    for row in list(iter_rows(root / "subsets/development.jsonl"))[:2]:
        for k in calls:
            calls[k] = 0
        actual, timing = runtime.predict(row["image_path"])
        expected = load_prediction(root / "evaluation/development/candidate" / (row["image_id"].replace("/", "_")+".npz"))
        checks = {k: bool(np.array_equal(actual[k], expected[k])) for k in ("labels", "boxes", "masks", "scores", "prompt_boxes")}
        if not all(checks.values()) or calls["dino"] != 1:
            raise ValueError("Image-only runtime differs from evaluated candidate")
        results.append(dict(image_id=row["image_id"], checks=checks, calls=dict(calls), timing=timing))
    dump(root / "runtime_check.json", dict(status="passed", additional_qa_images=2,
                                           gt_used=False, results=results))


def finish(root):
    root = Path(root)
    recovery_check(root)
    runtime_check(root)
    tests = ["tests/test_module3_dress_quality.py", "tests/test_module3_dress_repair.py",
             "tests/test_module3_ap50.py", "tests/test_module3_adopted.py", "tests/test_module3_selected.py"]
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", *tests,
                           "--junitxml", str(root / "tests.xml")], text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (root / "tests.log").write_text(proc.stdout, encoding="utf-8")
    dump(root / "test_receipt.json", dict(status="passed" if proc.returncode == 0 else "failed",
                                         returncode=proc.returncode, files=tests))
    if proc.returncode:
        raise RuntimeError("Regression tests failed; no default change")
    d = read(root / "decision.json")
    formal = read(root / "evaluation/formal/gate.json")
    passed = d["development_gate_passed"] and d["seed7_direction_agrees"] and formal["passed"]
    conclusion = (f"候选{d['selected']}通过开发集、种子复验、完整5000图及工程检查，发布v4；历史v3保留。" if passed
                  else f"候选{d['selected']}未同时通过全部升级条件，默认保留v3。完整6012张真实推理与诊断已完成，不降低门槛。")
    if passed:
        evidence = [root / name for name in ("decision.json", "inference_protocol.json", "experiment_protocol.json",
                    "evaluation/formal/gate.json", "evaluation/formal/run_receipt.json",
                    "evaluation/formal/metrics.json", "runtime_check.json", "resume_receipt.json", "test_receipt.json")]
        evidence.append(Path(d["checkpoint"]["path"]))
        dump(Path("configs/module3_selected_v4.json"), dict(schema_version=4,
             selected_candidate="H1_AP50_DRESS_QUALITY_"+d["selected"],
             baseline_release="configs/module3_selected_v3.json", decision=str(root / "decision.json"),
             evidence={str(f): sha256_file(f) for f in evidence}, passed=True,
             known_regression_only=True, test_used=False,
             adoption=dict(basis="gated_development_and_known5000", passed=True,
                           confirmation_status="not_run_known_diagnostic_only")))
        from multimodal_ecommerce.dress_quality_runtime import load_quality_release
        load_quality_release(Path("configs/module3_selected_v4.json"))
        # Add routing only at adoption; historical loaders and evidence remain unchanged.
        entry = Path("scripts/module3_selected.py")
        text = entry.read_text(encoding="utf-8")
        text = text.replace('default=Path("configs/module3_selected_v3.json")', 'default=Path("configs/module3_selected_v4.json")')
        text = text.replace('default=Path("artifacts/module3_selected_v3/predictions")', 'default=Path("artifacts/module3_selected_v4/predictions")')
        text = text.replace(
            'from multimodal_ecommerce.segmentation_release import AdoptedPredictor, load_release',
            'from multimodal_ecommerce.dress_quality_runtime import AnyQualityPredictor as AdoptedPredictor, load_any_release as load_release')
        entry.write_text(text, encoding="utf-8")
    dump(root / "adoption.json", dict(adopted=bool(passed), conclusion=conclusion,
                                     development_passed=d["development_gate_passed"],
                                     seed7_direction_agrees=d["seed7_direction_agrees"], formal_passed=formal["passed"]))
    report(root)
    replace_block("docs/module3_mainline.md", "dress-quality-v2", "## 连衣裙精细评分与轮廓优化\n\n"+conclusion+"\n\n[完整报告](../artifacts/module3_dress_quality_v2/report.md)")
    return passed
