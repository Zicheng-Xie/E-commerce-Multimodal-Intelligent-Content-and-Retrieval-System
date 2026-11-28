"""Post-hoc global-ranking case gallery; never selects or changes a candidate."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np

from multimodal_ecommerce.ap50_head import rescore
from multimodal_ecommerce.dress_inference import paths, read, verify
from multimodal_ecommerce.grounded_scoring_report import _draw
from multimodal_ecommerce.grounded_segmentation import dump, iter_rows, load_prediction
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.segmentation_release import load_heads, load_release


def rank_cases(root: Path, split: str) -> dict:
    output = root / "evaluation" / split
    compact = read(output / "compact.json")
    baseline, candidate = compact["baseline"], compact["candidate"]
    ranks = {}
    for name, rows in compact.items():
        items = [
            (float(r["scores"][j]), r["image_id"], j)
            for r in rows
            for j, c in enumerate(r["labels"])
            if c == 3
        ]
        items.sort(key=lambda x: (-x[0], x[1], x[2]))
        ranks[name] = {(image_id, j): k + 1 for k, (_, image_id, j) in enumerate(items)}
    examples = {
        k: []
        for k in (
            "quality_candidate_moved_up",
            "low_quality_candidate_moved_down",
            "quality_candidate_moved_down",
            "low_quality_candidate_moved_up",
        )
    }
    for a, b in zip(baseline, candidate):
        if a["image_id"] != b["image_id"]:
            raise ValueError("Image order mismatch")
        overlaps = np.asarray(a["mask_ious"]).reshape(
            len(a["labels"]), len(a["gt_labels"])
        )
        gt_dress = np.asarray(a["gt_labels"]) == 3
        for j, c in enumerate(a["labels"]):
            if c != 3 or b["labels"][j] != 3:
                continue
            key = (a["image_id"], j)
            old, new = ranks["baseline"][key], ranks["candidate"][key]
            if new == old:
                continue
            quality = max(overlaps[j, gt_dress], default=0.0) >= 0.5
            kind = (
                ("quality" if quality else "low_quality")
                + "_candidate_moved_"
                + ("up" if new < old else "down")
            )
            if len({e["image_id"] for e in examples[kind]}) < 6 and not any(
                e["image_id"] == key[0] for e in examples[kind]
            ):
                examples[kind].append(
                    dict(
                        image_id=key[0],
                        instance=j,
                        before_rank=old,
                        after_rank=new,
                        before_score=a["scores"][j],
                        after_score=b["scores"][j],
                        same_class_geometric_quality50=bool(quality),
                    )
                )
    spec = verify(root)
    fixed = load_heads(load_release(Path(spec["config"]["baseline_release"])))
    records = {
        r["image_id"]: r for r in iter_rows(root / "subsets" / (split + ".jsonl"))
    }
    folder = output / "ranking_cases"
    folder.mkdir(exist_ok=True)
    selected = sorted({e["image_id"] for group in examples.values() for e in group})
    for image_id in selected:
        row = records[image_id]
        stem = paths(root, split, row)
        raw = load_prediction(stem.with_suffix(".npz"))
        with np.load(stem.with_suffix(".features.npz")) as data:
            current = rescore(raw, data["features"], fixed, 0.5)
        selected_prediction = load_prediction(
            output / "predictions" / (image_id.replace("/", "_") + ".npz")
        )
        _draw(
            row,
            [("H1_AP50 fresh", current), ("Frozen candidate", selected_prediction)],
            folder / (image_id.replace("/", "_") + ".png"),
        )
    receipt = dict(
        purpose="posthoc_global_ranking_illustration_not_model_selection",
        split=split,
        source_sha256=sha256_file(Path(__file__)),
        decision_sha256=sha256_file(root / "decision.json"),
        compact_sha256=sha256_file(output / "compact.json"),
        rule="first six image IDs in each rank-movement category; one instance per image",
        quality_is_independent_coverage_not_one_to_one_AP=True,
        examples=examples,
    )
    dump(folder / "selection.json", receipt)
    titles = {
        "quality_candidate_moved_up": "轮廓与类别达标候选：排序提前",
        "low_quality_candidate_moved_down": "轮廓或类别未达标候选：排序后移",
        "quality_candidate_moved_down": "退步案例：达标候选排序后移",
        "low_quality_candidate_moved_up": "退步案例：未达标候选排序提前",
    }
    lines = [
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>连衣裙全局排序案例</title>',
        "<style>body{font:16px Arial,sans-serif;max-width:1450px;margin:30px auto;color:#223}img{width:100%}table{border-collapse:collapse}td,th{border:1px solid #ccd;padding:8px}</style>",
        "<h1>分割轮廓不变，为什么AP会提高？</h1><p>本页展示整个评测集内的连衣裙候选排序变化。排名1最高；同分按图像ID与实例编号。",
        "这里的“达标”指同类mask IoU≥0.5的独立覆盖，不等于AP一对一真阳性；单图AP可能不变。完整AP以独立评测器结果为准。</p>",
    ]
    for kind, values in examples.items():
        lines += [
            f"<h2>{titles[kind]}</h2>",
            "<table><tr><th>图像／候选</th><th>原排名</th><th>新排名</th><th>原分数</th><th>新分数</th></tr>",
        ]
        for e in values:
            lines.append(
                f'<tr><td>{html.escape(e["image_id"])} / {e["instance"]}</td><td>{e["before_rank"]}</td><td>{e["after_rank"]}</td><td>{e["before_score"]:.4f}</td><td>{e["after_score"]:.4f}</td></tr>'
            )
        lines.append("</table>")
        for e in values:
            lines.append(
                f'<p>{html.escape(e["image_id"])}</p><img src="{e["image_id"].replace("/", "_")}.png">'
            )
    lines.append("</html>")
    (folder / "index.html").write_text("\n".join(lines), encoding="utf-8")
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output", type=Path, default=Path("artifacts/module3_dress_repair_v1")
    )
    p.add_argument("--split", choices=["development", "formal"], default="development")
    args = p.parse_args()
    result = rank_cases(args.output, args.split)
    print(json.dumps({k: len(v) for k, v in result["examples"].items()}))
