"""Fixed development selection, known regression and reporting for dress correction."""

import csv
from pathlib import Path
import os

import numpy as np

from multimodal_ecommerce.dress_binary import apply_binary, binary_targets, fit_binary, probability
from multimodal_ecommerce.dress_class_evaluation import attribution, diagnostics, ground_truth, selection_gate, summarize
from multimodal_ecommerce.dress_class_inference import (
    completed, image_stem, load_fresh, prepare, progress, verify
)
from multimodal_ecommerce.dress_class_workers import run_on_host
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_quality import score_branch
from multimodal_ecommerce.dress_quality_study import baseline_heads
from multimodal_ecommerce.grounded_segmentation import digest, iter_rows, load_prediction
from multimodal_ecommerce.regression_metrics import evaluate_curves, prediction_errors
from multimodal_ecommerce.segmentation import sha256_file


def frozen_evaluation(root, spec):
    package = Path(__file__).parent
    files = [Path(__file__), *(package / f"{name}.py" for name in (
        "dress_binary", "dress_class_evaluation", "regression_metrics", "dress_repair",
        "dress_quality_study", "dress_class_cases")),
        Path("scripts/module3_class_regression.py"), Path("scripts/module3_grounded.py"),
        Path("scripts/module3_dress_class.py"), package / "dress_class_workers.py"]
    length_review = root / "length_audit/visual_review.json"
    if length_review.exists():
        files.append(length_review)
    p = dict(inference_identity=digest(spec), files={str(f): sha256_file(f) for f in files})
    path = root / "evaluation_protocol.json"
    if path.exists() and read(path) != p:
        raise ValueError("Frozen evaluation code changed")
    if not path.exists():
        atomic_json(path, p)
    return digest(p)


def heads(spec):
    import torch

    release = read(spec["config"]["baseline_release"])
    fixed, _ = baseline_heads(dict(config=dict(baseline_release=release["baseline_release"])))
    cp = read(release["decision"])["checkpoint"]
    if sha256_file(Path(cp["path"])) != cp["sha256"]:
        raise ValueError("Frozen v4 dress head changed")
    torch.set_num_threads(spec["base"]["threads"])
    return fixed, torch.load(cp["path"], map_location="cpu", weights_only=True)


def parity(root, spec, fixed, dress):
    parent = Path(spec["config"]["parent_study"])
    suite = []
    for row in list(iter_rows(root / "subsets/development.jsonl"))[:5]:
        raw, x = load_fresh(root, "development", "v4", row, digest(spec))
        name = image_stem(root, "development", "v4", row).with_suffix(".npz").name
        old = load_prediction(parent / "fresh/development/G0" / name)
        scored = load_prediction(parent / "evaluation/development/candidate" / name)
        result = score_branch(raw, x, raw, x, fixed, dress)
        checks = {k: bool(np.array_equal(raw[k], old[k])) for k in
                  ("masks", "labels", "alias_indices", "leaf_category_ids")}
        checks.update({k: bool(np.allclose(raw[k], old[k], atol=1e-6, rtol=0)) for k in
                       ("boxes", "scores", "alias_scores", "sam_quality")})
        checks["v4_final_scores"] = bool(np.allclose(result["scores"], scored["scores"], atol=1e-6, rtol=0))
        suite.append(dict(image_id=row["image_id"], checks=checks))
    ok = all(all(r["checks"].values()) for r in suite)
    atomic_json(root / "parity.json", dict(identity=digest(spec), comparison_only=True,
                                         status="passed" if ok else "failed", images=suite))
    if not ok:
        raise ValueError("The fresh original prompt differs from historical v4")


def train(root, spec, evaluation_id):
    import torch
    from module3_class_regression import _mask_overlaps

    cfg = spec["config"]
    cp_dir = root / "checkpoints"
    cp_dir.mkdir(parents=True, exist_ok=True)
    path = root / "training.json"
    if path.exists():
        saved = read(path)
        if saved["evaluation_identity"] != evaluation_id:
            raise ValueError("Training receipt identity mismatch")
        return saved, checkpoints(saved)
    rows = list(iter_rows(root / "subsets/train.jsonl"))
    xs, ys, sources = [], [], {}
    hard_negatives = 0
    for row in rows:
        raw, x = load_fresh(root, "train", "v4", row, digest(spec))
        gt, masks, _ = ground_truth(row)
        overlaps = _mask_overlaps(raw["masks"], masks)
        y = binary_targets(raw["labels"], gt, overlaps)
        if (gt == 3).any():
            hard_negatives += int((y == 0).sum())
        xs.append(x)
        ys.append(y)
        sources[row["image_id"]] = sha256_file(image_stem(root, "train", "v4", row).with_suffix(".json"))
    x, y = np.concatenate(xs), np.concatenate(ys)
    records, models = {}, {}
    for seed in cfg["seeds"]:
        model, stats = fit_binary(x, y, cfg, seed)
        if model is not None:
            cp = cp_dir / f"binary_{seed}.pt"
            temp = cp.with_suffix(".tmp.pt")
            torch.save(model, temp)
            os.replace(temp, cp)
            stats["checkpoint"] = dict(path=str(cp), sha256=sha256_file(cp))
            models[seed] = model
        records[str(seed)] = stats
    saved = dict(evaluation_identity=evaluation_id, images=len(rows), instances=len(y),
                 ignored=int((y < 0).sum()), negative_candidates_on_dress_images=hard_negatives,
                 candidate_counts=np.bincount(y[y >= 0], minlength=2).tolist(),
                 train_only=True, sources=sources, seeds=records)
    atomic_json(path, saved)
    return saved, models


def checkpoints(training):
    import torch

    models = {}
    for seed, stats in training["seeds"].items():
        if not stats["supported"]:
            continue
        ck = stats["checkpoint"]
        if sha256_file(Path(ck["path"])) != ck["sha256"]:
            raise ValueError("Binary checkpoint hash mismatch")
        models[int(seed)] = torch.load(ck["path"], map_location="cpu", weights_only=True)
    return models


def candidate_name(arm, threshold=None):
    return arm if threshold is None else f"{arm}_binary_{round(threshold*100)}"


def predict_variant(root, spec, row, split, variant, fixed, dress, model, cache):
    arm = variant["prompt"]
    if arm not in cache:
        raw, x = load_fresh(root, split, arm, row, digest(spec))
        cache[arm] = score_branch(raw, x, raw, x, fixed, dress), x
    pred, x = cache[arm]
    threshold = variant.get("threshold")
    if threshold is None:
        return pred, None
    p = probability(x, model)
    corrected, _ = apply_binary(pred, x, p, threshold, dress)
    return corrected, p


def evaluate(root, spec, split, variants, fixed, dress, models):
    rows = sorted(iter_rows(root / "subsets" / f"{split}.jsonl"), key=lambda r: r["image_id"])
    arms = list(dict.fromkeys(v["prompt"] for v in variants.values()))
    receipts = {arm: [] for arm in arms}
    compact = {name: [] for name in variants}
    diagnoses = {name: [] for name in variants}
    comparisons = {name: [] for name in variants}
    for i, row in enumerate(rows, 1):
        cache = {}
        gt = ground_truth(row)
        for arm in arms:
            receipt = completed(root, split, arm, row, digest(spec))
            if receipt is None:
                raise ValueError("Cannot evaluate incomplete model forward")
            receipts[arm].append(receipt)
        for name, variant in variants.items():
            pred, p = predict_variant(root, spec, row, split, variant, fixed, dress,
                                      models.get(variant.get("seed")), cache)
            data, diag = diagnostics(row, pred, gt)
            compact[name].append(data)
            diagnoses[name].append(diag)
            if name == "v4":
                baseline, base_diag = pred, diag
            else:
                comparisons[name].append(attribution(row, baseline, pred, base_diag, diag, data, p))
        if i % 100 == 0:
            print("EVALUATE", split, i, len(rows), flush=True)
    metrics = {name: evaluate_curves(data, "mask_ious") for name, data in compact.items()}
    old_metrics = read(Path(spec["config"]["parent_study"]) / "evaluation" / split / "metrics.json")["candidate"]
    max_ap_error = max(
        abs(metrics["v4"]["per_class"][c][m] - old_metrics["per_class"][c][m])
        for c in ("1", "2", "3") for m in ("ap", "ap50", "ap75"))
    if max_ap_error > 1e-12:
        raise ValueError(f"Fresh v4 metric parity failed on {split}: {max_ap_error:g}")
    summaries = {name: summarize(d, comparisons[name]) for name, d in diagnoses.items()}
    gates = {name: selection_gate(metrics["v4"], m, summaries["v4"], summaries[name], spec["config"])
             for name, m in metrics.items() if name != "v4"}
    output = root / "evaluation" / split
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "metrics.json", metrics)
    atomic_json(output / "diagnostics.json", summaries)
    atomic_json(output / "events.json", diagnoses)
    atomic_json(output / "changes.json", comparisons)
    atomic_json(output / "prediction_errors.json", {k: prediction_errors(v) for k, v in compact.items()})
    atomic_json(output / "gates.json", gates)
    length_review = root / "length_audit/visual_review.json"
    if split == "development" and length_review.exists():
        from collections import Counter
        keys = {(r["image_id"], r["target"]): r["length"] for r in read(length_review)["targets"]}
        grouped = {}
        for name, items in diagnoses.items():
            groups = {k: Counter() for k in ("above_knee", "at_or_below_knee", "unknown")}
            for row in items:
                for event in row["targets"]:
                    group = groups[keys[(event["image_id"], event["target"])]]
                    group.update(event["reasons"])
                    group["gt"] += 1
            grouped[name] = {k: dict(v, same_class_mask_coverage50=v["correct_candidate_present"]/v["gt"])
                             for k, v in groups.items() if v["gt"]}
        atomic_json(output / "visual_length_coverage.json", grouped)
    atomic_json(output / "run_receipt.json", dict(
        images=len(rows), max_v4_ap_parity_error=max_ap_error, variants=variants,
        arms={arm: dict(calls={key: sum(r["calls"][key] for r in recs)
                               for key in ("dino", "sam_encode", "sam_decode")},
                        summed_image_seconds=sum(r["wall_seconds"] for r in recs),
                        max_worker_rss_bytes=max(r["max_rss_bytes"] for r in recs))
              for arm, recs in receipts.items()}, historical_predictions_reused=False,
        inference_gt_used=False))
    write_csv(output, metrics, gates)
    return metrics, summaries, gates, comparisons


def write_csv(output, metrics, gates):
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["variant", "class_id", "AP", "AP50", "AP75", "gt", "predictions", "gate_passed"])
        for name, m in metrics.items():
            for c, item in m["per_class"].items():
                w.writerow([name, c, item["ap"], item["ap50"], item["ap75"], item["ground_truth"],
                            item["predictions"], gates.get(name, {}).get("passed", "")])


def select(root, spec, evaluation_id, fixed, dress, models):
    path = root / "decision.json"
    if path.exists():
        decision = read(path)
        if decision["evaluation_identity"] != evaluation_id:
            raise ValueError("Selection identity mismatch")
        for file, sha in decision["evidence"].items():
            if sha256_file(Path(file)) != sha:
                raise ValueError("Frozen selection evidence changed")
        return decision
    variants = {arm: dict(prompt=arm) for arm in spec["config"]["prompts"]}
    for seed in models:
        for t in spec["config"]["thresholds"]:
            name = candidate_name("v4", t)
            variants[name if seed == 42 else name + "_seed7"] = dict(prompt="v4", seed=seed, threshold=t)
    metrics, summaries, gates, changes = evaluate(root, spec, "development", variants, fixed, dress, models)

    def requires_seed(name):
        if variants[name].get("seed") != 42:
            return True
        return all(gates[name+"_seed7"]["deltas"]["3"][k] >= (1e-12 if k != "ap75" else -1e-12)
                   for k in ("ap", "ap50", "ap75"))

    def order(name):
        result = metrics[name]["per_class"]["3"]
        false = summaries[name]["counts"].get("incorrect_or_ambiguous_dress", 0)
        arm = variants[name]["prompt"]
        path = root / "evaluation/development/run_receipt.json"
        seconds = read(path)["arms"][arm]["summed_image_seconds"]
        return -result["ap"], -result["ap50"], false, seconds, "binary" in name, name

    eligible = [n for n, g in gates.items() if not n.endswith("_seed7") and g["passed"] and requires_seed(n)]
    prompts = [n for n in eligible if n in ("one_piece", "long_one_piece")]
    binaries = [n for n in eligible if n.startswith("v4_binary")]
    seed_checked = {n: requires_seed(n) for n, v in variants.items() if v.get("seed") == 42}
    if prompts and binaries:
        prompt, binary = min(prompts, key=order), min(binaries, key=order)
        t = variants[binary]["threshold"]
        combo = candidate_name(prompt, t)
        variants[combo] = dict(prompt=prompt, seed=42, threshold=t)
        variants[combo+"_seed7"] = dict(prompt=prompt, seed=7, threshold=t)
        metrics, summaries, gates, changes = evaluate(root, spec, "development", variants, fixed, dress, models)
        seed_checked[combo] = requires_seed(combo)
        if gates[combo]["passed"] and seed_checked[combo]:
            eligible.append(combo)
    name = min(eligible, key=order) if eligible else None
    from multimodal_ecommerce.dress_class_cases import comparison_cases
    comparison_cases(root, spec, "development", variants, changes, fixed, dress, models)
    out = root / "evaluation/development"
    files = [out / f for f in ("metrics.json", "diagnostics.json", "gates.json", "run_receipt.json")]
    if name and variants[name].get("seed"):
        files.append(root / "training.json")
    decision = dict(
        name=name, selected=variants[name] if name else None, eligible=eligible,
        seed_direction=seed_checked, inference_identity=digest(spec), evaluation_identity=evaluation_id,
        evidence={str(f): sha256_file(f) for f in files},
        known_regression_only=True, confirmation_used=False, test_used=False)
    atomic_json(path, decision)
    return decision


def report(root, spec):
    decision_path = root / "decision.json"
    p = progress(root)
    lines = ["# 连衣裙整件错类纠正", "", "当前默认版本为 v4。", "",
             "## 本轮真实推理", ""]
    for split, arms in p.items():
        lines.append(f"- {split}：{', '.join(f'{k} {v} 张' for k,v in arms.items())}")
    visual = root / "split_audit/visual_review.json"
    if visual.exists():
        review = read(visual)
        lines.extend(["", f"历史疑似拆分逐图复核 {len(review['records'])} 件，见 [复核记录](split_audit/visual_review.json)。"])
    length = root / "length_audit/visual_review.json"
    if length.exists():
        lines.extend(["", "开发图裙长按可见裙摆与膝盖的关系复核，裁切、挂拍及无法判断的保留 unknown。",
                      "[裙长复核](length_audit/visual_review.json)"])
    if decision_path.exists():
        d = read(decision_path)
        for split in ("development", "formal"):
            e = root / "evaluation" / split
            if not (e / "gates.json").exists():
                continue
            metrics, gates = read(e / "metrics.json"), read(e / "gates.json")
            diag = read(e / "diagnostics.json")
            lines += ["", f"## {split}", "",
                      "|方案|连衣裙 AP|AP50|AP75|未解决整件错类|恢复错类 / 找回新候选|误改或新增不确定 / 重复|门槛|",
                      "|---|---:|---:|---:|---:|---:|---:|---|"]
            for name, m in metrics.items():
                dress = m["per_class"]["3"]
                counts = diag[name]["counts"]
                lines.append(
                    f"|{name}|{dress['ap']:.4%}|{dress['ap50']:.4%}|{dress['ap75']:.4%}|"
                    f"{counts.get('whole_wrong_without_correct',0)}|"
                    f"{counts.get('whole_wrong_class_recovered',0)} / {counts.get('whole_candidate_recovered',0)}|"
                    f"{counts.get('incorrect_or_ambiguous_dress',0)} / {counts.get('redundant_dress',0)}|"
                    f"{'—' if name == 'v4' else '通过' if gates[name]['passed'] else '未通过'}|"
                )
            lines += ["", f"[逐类指标](evaluation/{split}/metrics.csv) · "
                      f"[门槛详情](evaluation/{split}/gates.json) · "
                      f"[实例变更](evaluation/{split}/changes.json) · [对照案例](evaluation/{split}/cases/index.html)"]
            if (e / "visual_length_coverage.json").exists():
                lines += ["", f"[按可见裙长分组的覆盖率](evaluation/{split}/visual_length_coverage.json)"]
        lines += ["", f"开发阶段冻结候选：{d['name'] or '无达标方案，按协议结束开发对照，不进入 5000 图'}。"]
    else:
        lines += ["", "固定开发对照尚未结束，暂无可比较的整组候选指标。"]
    if (root / "training.json").exists():
        fit = read(root / "training.json")
        negative, positive = fit["candidate_counts"]
        lines += ["", f"512 图训练候选：连衣裙正例 {positive}、上下装负例 {negative}，"
                  f"其中同图有连衣裙的上下装例 {fit['negative_candidates_on_dress_images']}。"
                  " [训练记录](training.json)"]
    edge = root / "edge_audit/decision.json"
    if edge.exists():
        lines += ["", "边缘适配决策见 [边缘样本核查](edge_audit/decision.json)。"]
    lines += ["", "5000 图为已知回归集。保留 1000 图及官方 test 维持隔离。", ""]
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8")


def update_progress_doc(root):
    from multimodal_ecommerce.dress_quality_reporting import replace_block

    result = read(root / "classification_result.json")
    selected = result["candidate"]
    edge_path = root / "edge_audit/decision.json"
    edge = read(edge_path) if edge_path.exists() else {}
    edge_note = {
        "insufficient_screened_samples": "边缘样本数量不足，暂缓适配。",
        "insufficient_boundary_annotation_fidelity": "可用的细边缘标注不足，暂缓 LoRA。",
        "insufficient_verified_samples": "视觉核查后可用边缘样本不足，暂缓 LoRA。",
        "pilot_completed": "已完成解码器 LoRA 小样本试跑，结果见实验报告。",
    }.get(edge.get("status"), "边缘试验进度见实验报告。")
    if not selected:
        outcome = "提示词和二分类候选均未达到开发筛选条件，按协议结束于 500 图。"
    elif not result["known5000_passed"]:
        outcome = f"候选 {selected} 已完成原 5000 图回归，未通过升级条件。"
    else:
        outcome = f"候选 {selected} 已通过原 5000 图回归，列为升级候选。"
    replace_block(Path("docs/module3_status.md"), "dress-class-v1",
        "## 连衣裙整件错类专项\n\n"
        "已完成固定 512／500 图的真实推理、定向二分类与区分性文本对照。"
        f"{outcome}当前默认版本仍为 v4。{edge_note}\n\n"
        "[实验报告](../artifacts/module3_dress_class_v1/report.md) · "
        "[运行与筛选规则](module3_dress_class.md)")


def dispatch(args):
    from module3_grounded_prompt import exclusive

    root = args.output
    if args.command == "report":
        report(root, verify(root))
        return
    if args.command == "edges":
        from multimodal_ecommerce.dress_class_edges import run_edge_stage
        with exclusive(root / "locks/queue"):
            run_edge_stage(root, verify(root))
        return
    with exclusive(root / "locks/queue"):
        spec = prepare(root, args.config)
        eval_id = frozen_evaluation(root, spec)
        fixed, dress = heads(spec)
        run_on_host(root, "development", "v4", args.workers, stop=5)
        parity(root, spec, fixed, dress)
        run_on_host(root, "development", "v4", args.workers)
        run_on_host(root, "train", "v4", args.workers)
        for arm in ("one_piece", "long_one_piece"):
            run_on_host(root, "development", arm, args.workers)
        _, models = train(root, spec, eval_id)
        d = select(root, spec, eval_id, fixed, dress, models)
        formal_passed = False
        if d["selected"]:
            from multimodal_ecommerce.dress_class_cases import comparison_cases
            for arm in dict.fromkeys(("v4", d["selected"]["prompt"])):
                run_on_host(root, "formal", arm, args.workers)
            variants = dict(v4=dict(prompt="v4"))
            variants[d["name"]] = d["selected"]
            _, _, gates, changes = evaluate(root, spec, "formal", variants, fixed, dress, models)
            comparison_cases(root, spec, "formal", variants, changes, fixed, dress, models)
            formal_passed = gates[d["name"]]["passed"]
        atomic_json(root / "classification_result.json", dict(
            status="completed", candidate=d["name"], known5000_passed=formal_passed,
            release_candidate=d["name"] if formal_passed else None, default="v4",
            confirmation_used=False, test_used=False))
        report(root, spec)
        from multimodal_ecommerce.dress_class_edges import run_edge_stage
        run_edge_stage(root, spec)
        report(root, spec)
        update_progress_doc(root)
