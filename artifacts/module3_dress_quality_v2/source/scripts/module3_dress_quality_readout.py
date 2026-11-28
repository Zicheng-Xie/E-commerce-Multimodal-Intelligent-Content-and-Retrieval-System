"""Post-selection explanation of the fixed dress-quality arms; no model forwards."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import html

import numpy as np

from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.dress_quality import score_branch
from multimodal_ecommerce.dress_quality_inference import load_fresh, verify
from multimodal_ecommerce.dress_quality_study import baseline_heads
from multimodal_ecommerce.grounded_scoring_report import _draw
from multimodal_ecommerce.grounded_segmentation import digest, dump, iter_rows
from multimodal_ecommerce.segmentation import sha256_file


def explain(root):
    import torch
    root = Path(root)
    p = verify(root)
    d = read(root / "decision.json")
    compact = read(root / "development_compact.json")
    fixed, base_head = baseline_heads(p)
    by_id = {r["image_id"]: r for r in iter_rows(root / "subsets/development.jsonl")}
    baseline = {r["image_id"]: r for r in compact["G0_binary"]}
    output = root / "development_explanation"
    summary = {}
    for branch in ("G5", "G10"):
        targets, groups = [], defaultdict(set)
        for row in compact[branch+"_binary"]:
            old = baseline[row["image_id"]]
            labels, gt = np.asarray(row["labels"]), np.asarray(row["gt_labels"])
            a = np.asarray(old["mask_ious"]).reshape(len(labels), len(gt))
            b = np.asarray(row["mask_ious"]).reshape(a.shape)
            for k in np.flatnonzero(gt == 3):
                before = float(max(a[labels == 3, k], default=0.))
                after = float(max(b[labels == 3, k], default=0.))
                delta = after-before
                outcome = "improved" if delta > 1e-12 else "regressed" if delta < -1e-12 else "unchanged"
                record = dict(image_id=row["image_id"], target=int(k), baseline_iou=before,
                              candidate_iou=after, delta=delta, outcome=outcome)
                targets.append(record)
                groups[outcome].add(row["image_id"])
        counts = dict(Counter(t["outcome"] for t in targets))
        selected = {k: sorted(v)[:6] for k, v in groups.items()}
        summary[branch] = dict(targets=len(targets), outcomes=counts,
                               mean_iou_delta=float(np.mean([t["delta"] for t in targets])),
                               mean_dice_delta=float(np.mean([
                                   2*t["candidate_iou"]/(1+t["candidate_iou"])-
                                   2*t["baseline_iou"]/(1+t["baseline_iou"]) for t in targets])),
                               cases=selected)
        dump(output / (branch+"_targets.json"), targets)
        cp = root / "checkpoints" / (branch+"_binary_42.pt")
        head = torch.load(cp, map_location="cpu", weights_only=True)
        for image_id in sorted({x for values in selected.values() for x in values}):
            row = by_id[image_id]
            base, bx = load_fresh(root, "development", row, digest(p), ["G0", "G5", "G10"], "G0")
            raw, x = load_fresh(root, "development", row, digest(p), ["G0", "G5", "G10"], branch)
            a = score_branch(base, bx, base, bx, fixed, base_head)
            b = score_branch(raw, x, base, bx, fixed, head)
            figure = output / "cases" / (branch+"_"+image_id.replace("/", "_")+".png")
            if not figure.exists():
                _draw(row, [("Current v3", a), (branch+" binary control", b)], figure)
    dump(output / "summary.json", dict(
        source=str(Path(__file__).relative_to(Path.cwd())) if Path(__file__).is_absolute() else __file__,
        source_sha256=sha256_file(Path(__file__)), decision_sha256=sha256_file(root / "decision.json"),
        stage="post_selection_explanation_only", candidate_changed=False,
        model_forwards=0, rule="first six image IDs per branch and target-IoU outcome", branches=summary))
    lines = ["# 扩框分支的逐目标解释", "", "此分析在候选冻结后执行，不重新选择模型，不新增推理或改阈值。", "",
             "|分支|连衣裙GT|最佳同类IoU提高|降低|不变|平均IoU变化|平均Dice变化|", "|---|---:|---:|---:|---:|---:|---:|"]
    for branch, v in summary.items():
        c = v["outcomes"]
        lines.append(f"|{branch}|{v['targets']}|{c.get('improved',0)}|{c.get('regressed',0)}|{c.get('unchanged',0)}|{v['mean_iou_delta']:+.6f}|{v['mean_dice_delta']:+.6f}|")
    lines += ["", "扩大提示框对个别目标可能有帮助，但开发集平均轮廓质量下降，不能据此统一扩大所有连衣裙提示框。统计属于自动逐GT诊断，不等于一对一AP或人工错误确认。", "", "[分支与案例清单](summary.json) · [改善与退步图册](cases/index.html)"]
    (output / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    page = ["<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>扩框改善与退步案例</title>",
            "<style>body{font:16px Arial,sans-serif;color:#233;max-width:1500px;margin:32px auto}img{width:100%;border:1px solid #ddd}figure{margin:28px 0}</style>",
            "<h1>连衣裙扩框：改善、退步与无变化</h1><p>原图 / GT / 当前v3 / 扩框二元评分对照。每分支、每种逐GT最佳IoU变化按图像ID取前六张；不按效果大小挑选。</p>"]
    for branch, v in summary.items():
        page.append(f"<h2>{branch}</h2>")
        ids = sorted({i for values in v["cases"].values() for i in values})
        for image_id in ids:
            tags = [k for k, values in v["cases"].items() if image_id in values]
            name = branch+"_"+image_id.replace("/", "_")+".png"
            page.append(f"<figure><figcaption>{html.escape(image_id)} · {html.escape(', '.join(tags))}</figcaption><img loading='lazy' src='{name}'></figure>")
    page.append("</html>")
    (output / "cases/index.html").write_text("\n".join(page), encoding="utf-8")
    return summary


def rank_cases(root, split):
    """Explain fixed score changes; image AP is not the dataset AP contribution."""
    from multimodal_ecommerce.regression_metrics import evaluate_curves
    from multimodal_ecommerce.grounded_segmentation import load_prediction
    root = Path(root)
    folder = root / "evaluation" / split
    rows = read(folder / "compact.json")
    grouped, outcomes = defaultdict(list), Counter()
    selected = {}
    for a, b in zip(rows["baseline"], rows["candidate"]):
        if a["image_id"] != b["image_id"]:
            raise ValueError("Paired image IDs differ")
        if 3 not in a["gt_labels"]:
            continue
        ma = evaluate_curves([a], "mask_ious")["per_class"]["3"]
        mb = evaluate_curves([b], "mask_ious")["per_class"]["3"]
        delta = mb["ap"]-ma["ap"]
        tag = "improved" if delta > 1e-12 else "regressed" if delta < -1e-12 else "unchanged"
        outcomes[tag] += 1
        if len(grouped[tag]) < 6:
            grouped[tag].append(a["image_id"])
            selected[a["image_id"]] = dict(outcome=tag,
                baseline={k:ma[k] for k in ("ap", "ap50", "ap75")},
                candidate={k:mb[k] for k in ("ap", "ap50", "ap75")})
    targets = {r["image_id"]:r for r in iter_rows(root / "subsets" / (split+".jsonl"))}
    page = ["<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>固定评分改善与退步案例</title>",
            "<style>body{font:16px Arial,sans-serif;color:#233;max-width:1500px;margin:32px auto}img{width:100%;border:1px solid #ddd}figure{margin:28px 0}</style>",
            "<h1>评分对照：改善、无变化与退步</h1><p>只在有连衣裙GT的图像上计算单图连衣裙AP，按每种结果的图像ID取前六张。单图AP不是全数据集AP的可加贡献；跨图排序的影响需看完整指标。mask和类别保持不变。</p>"]
    for image_id, values in selected.items():
        name = image_id.replace("/", "_")
        a = load_prediction(folder / "baseline" / (name+".npz"))
        b = load_prediction(folder / "candidate" / (name+".npz"))
        _draw(targets[image_id], [("Current v3", a), ("G0 quality score", b)],
              folder / "rank_cases" / (name+".png"))
        page.append(f"<figure><figcaption>{html.escape(image_id)} · {values['outcome']} · 单图连衣裙AP {values['baseline']['ap']*100:.2f}% → {values['candidate']['ap']*100:.2f}%</figcaption><img loading='lazy' src='{name}.png'></figure>")
    page.append("</html>")
    dump(folder / "rank_cases/selection.json", dict(
        counts=dict(outcomes), groups=dict(grouped), selected=selected,
        rule="first six sorted image IDs per per-image dress AP outcome; GT-present images only",
        note="Per-image AP does not decompose dataset AP; not used for candidate selection",
        decision_sha256=sha256_file(root / "decision.json"), model_calls=0))
    (folder / "rank_cases/index.html").write_text("\n".join(page), encoding="utf-8")
    return dict(outcomes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/module3_dress_quality_v2"))
    parser.add_argument("--rank-cases", action="store_true")
    args = parser.parse_args()
    result = ({s:rank_cases(args.output,s) for s in ("development", "formal")}
              if args.rank_cases else explain(args.output))
    print(json.dumps(result, ensure_ascii=False, indent=2))
