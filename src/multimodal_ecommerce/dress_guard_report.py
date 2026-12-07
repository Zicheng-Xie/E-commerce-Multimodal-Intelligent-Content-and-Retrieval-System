"""Write the protected-dress scorecard and a paired error gallery from sealed outputs."""

from collections import Counter
from html import escape
from pathlib import Path

from multimodal_ecommerce.dress_class_cases import triptych
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import load_prediction


METRICS = ("ap", "ap50", "ap75")
NAMES = {"1": "上装", "2": "下装", "3": "连衣裙"}
OUTCOMES = {
    "recovered_new_mask": "找回整件掩码",
    "recovered_wrong_class": "补回原有整件错类",
    "real_upper_or_lower": "真实上下装补报错误",
    "redundant": "重复补报",
    "other_or_ambiguous": "局部碎片或其他未匹配",
}


def differences(data):
    def keyed(rows):
        return {(r["image_id"], r["linked_baseline_instance"], r["source"], r["instance"]): r
                for r in rows}

    # Linked regions may shift later rows left when an earlier addition is removed.
    def key_without_index(rows):
        return {(img, link, source, idx if link < 0 else -1): rec
                for (img, link, source, idx), rec in keyed(rows).items()}

    old, new = (key_without_index(data[arm]) for arm in ("dual", "candidate"))
    return ([old[key] for key in sorted(old.keys()-new.keys())],
            [new[key] for key in sorted(new.keys()-old.keys())])


def stage_gallery(study, split):
    base = study.root / "evaluation" / split
    data = read(base / "additions.json")
    removed, added = differences(data)
    selections = [(event, "双核验有，候选拦截") for event in removed]
    selections += [(event, "候选新增") for event in added]
    chosen = sorted(data["candidate"], key=lambda rec: rec["image_id"])
    for outcome in OUTCOMES:
        samples = [rec for rec in chosen if rec["outcome"] == outcome][:6]
        selections.extend((rec, "候选保留") for rec in samples)
    rows = {row["image_id"]: row for row in study.rows[split]}
    folder = base / "cases"
    folder.mkdir(exist_ok=True)
    entries, cards, seen = [], [], set()
    for event, action in selections:
        key = event["image_id"]
        if key in seen:
            continue
        seen.add(key)
        stem = key.replace("/", "_")
        stage = study.root / "fresh" / split
        dual, candidate = [load_prediction(stage / f"{stem}.{arm}.npz") for arm in ("dual", "candidate")]
        filename = f"{stem}.jpg"
        triptych(rows[key], dual, candidate, focus=event["target"]).save(folder / filename, quality=90)
        caption = f'{action} · {OUTCOMES[event["outcome"]]} · {key}'
        cards.append(f'<article><h2>{escape(caption)}</h2><img src="{filename}" alt="{escape(caption)}"></article>')
        entries.append(dict(event, action=action, file=filename))
    atomic_json(folder / "index.json", dict(removed=removed, added=added, cases=entries))
    (folder / "index.html").write_text(
        '<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        '<title>连衣裙保护方案对照</title><style>body{font:16px system-ui;color:#18304a;background:#f2f6fa;'
        'margin:30px auto;max-width:1260px;padding:0 14px}article{background:white;margin:16px 0;padding:12px;'
        'border-radius:8px}img{display:block;width:100%}h2{font-size:1.06rem}</style>'
        '<h1>连衣裙保护方案对照</h1><p>从左到右是原图、标注、双核验、新候选。'
        '橙色为上装，蓝色为下装，绿色为连衣裙。</p>' + "".join(cards) + "</html>",
        encoding="utf-8")
    return dict(removed=Counter(e["outcome"] for e in removed), added=Counter(e["outcome"] for e in added),
                case_images=len(entries))


def write_guard_report(study):
    from multimodal_ecommerce.dress_guard_release import CURRENT_GUARD, load_guard_release

    root = study.root
    result = read(root / "result.json") if (root / "result.json").is_file() else {}
    decision = read(root / "decision.json") if (root / "decision.json").is_file() else {}
    training = read(root / "training.json")
    current = result.get("default", "v4")
    adoption = []
    if CURRENT_GUARD.is_file() and Path(read(CURRENT_GUARD)["study"]).resolve() == root.resolve():
        release, _, _ = load_guard_release(CURRENT_GUARD)
        current = f"dress_guard_v1（{release['selected_candidate']}）"
        policy = release["adoption"]
        if policy["basis"] == "explicit_user_acceptance":
            adoption = [
                f"按用户明确决定启用候选。独立确认新增精度为 "
                f"{policy['confirmation_precision']:.2%}，验收线为 "
                f"{policy['required_confirmation_precision']:.2%}。本次采用记录为人工决定，"
                "原自动验收结论仍为独立确认精度未通过。",
                "", "[默认推理采用记录](../../configs/module3_selected_guard.json)", "",
            ]
    lines = ["# 模块三连衣裙九项保护实验", "",
             f"开发选定候选为 {decision.get('winner') or '未选定'}。"
             f"当前默认版本为 {current}。", "", *adoption,
             "原 512 张官方 train 用于类别核验，原 500 张开发图用于选型。"
             "5000 张已知回归和保留 1000 张独立确认按阶段分别记录。", "",
             f"整件核验五折使用 {training['positives']} 个整件正例、"
             f"{training['negatives']} 个负例。折外校准池有 {training['incremental_positives']} 个可补回正例。"
             + ("有符合条件的折外阈值。" if training["operating_point"] else
                f"至少接受 8 个候选时的最高折外精度为 "
                f"{max(t['best_precision_at_min_support'] for t in training['trials']):.2%}，低于 85%。"),
             "", "[训练收据](training.json)", ""]
    for split, title in (("development", "原 500 张开发图"), ("formal", "原 5000 张真实回归"),
                         ("confirmation", "1000 张独立确认")):
        folder = root / "evaluation" / split
        if not (folder / "metrics.json").is_file():
            continue
        metrics, summaries, gates = [read(folder / f"{f}.json") for f in ("metrics", "summary", "gates")]
        lines += [f"## {title}", "", "| 方案 | 上装 AP／AP50／AP75 | 下装 AP／AP50／AP75 | 连衣裙 AP／AP50／AP75 | 找回／新增 |",
                  "|---|---:|---:|---:|---:|"]
        for arm, values in metrics.items():
            table = ["／".join(f"{values['per_class'][c][m]:.4%}" for m in METRICS) for c in NAMES]
            summary = summaries[arm]
            lines.append(f"|{arm}|{'|'.join(table)}|{summary['recovered']}／{summary['added']}|")
        lines += ["", f"[未四舍五入的指标](evaluation/{split}/metrics.json) · "
                  f"[逐项门槛](evaluation/{split}/gates.json) · [补报明细](evaluation/{split}/additions.json)", ""]
        for name, gate in gates.items():
            labels = {"new_candidate_precision": "新增纠正精度"}
            failures = "、".join(labels.get(k, k) for k, v in gate["checks"].items() if not v)
            lines.append(f"- {name} {'通过全部条件' if gate['passed'] else '未通过 ' + failures}。")
        lines.append("")
        if split != "development":
            receipts = read(folder / "run_receipt.json")
            lines += [f"实际完成 {receipts['images']} 张图，GroundingDINO 原提示调用 "
                      f"{receipts['baseline_calls']['dino']} 次。[运行收据](evaluation/{split}/run_receipt.json)", ""]
            dual, candidate = summaries["dual"], summaries["candidate"]
            lines += [f"新增纠正精度由双核验的 {dual['incremental_precision']:.2%} "
                      f"提高至候选的 {candidate['incremental_precision']:.2%}，验收线为 80%。", ""]
            if (folder / "seal.json").is_file():
                cases = stage_gallery(study, split)
                removed = "、".join(f"{OUTCOMES[key]} {n} 个" for key, n in sorted(cases["removed"].items()))
                lines += [f"与双核验相比拦截的候选包括 {removed or '零个'}。"
                          f" [同图对照图册](evaluation/{split}/cases/index.html)", ""]
    if (root / "evaluation/development/branches.json").exists():
        lines += ["[独立提示和 LoRA 分支状态](evaluation/development/branches.json)", ""]
    edge_root = Path(study.params["edge_root"])
    if (edge_root / "result.json").is_file():
        edge = read(edge_root / "result.json")
        if "groups" in edge:
            lines += ["## 裙摆 LoRA", "",
                      f"训练 {edge['sample_counts']['train']} 件，96 个更新步。"
                      f"边缘难例和普通对照各 {edge['sample_counts']['edge']} 件。", "",
                      "| 开发对照 | 裙摆 F1 | 整件 IoU | AP75 |",
                      "|---|---:|---:|---:|"]
            for key, name in (("edge", "边缘难例"), ("ordinary", "普通连衣裙")):
                group = edge["groups"][key]
                numbers = [f"{group[m+'_before']:.4%} → {group[m+'_after']:.4%}" for m in ("f1", "iou", "ap75")]
                lines.append(f"|{name}|{'|'.join(numbers)}|")
            rel = edge_root.name
            lines += ["", f"[边缘小样本结果](../{rel}/result.json) · [训练与案例](../{rel}/report.md)", ""]
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8")
