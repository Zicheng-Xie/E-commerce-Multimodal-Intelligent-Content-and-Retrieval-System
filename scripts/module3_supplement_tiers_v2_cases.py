"""Render deterministic V1/V2 routing cases from the completed initial cohorts."""

from __future__ import annotations

import argparse
from collections import Counter
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from module3_supplement_tier_cases import COLORS, _font, _overlay, _panel
from module3_supplement_tiers_v2 import INITIAL, V1_POLICY, policies
from module3_tier_v2_capture import Study
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_supplement_tiers import partition_supplements
from multimodal_ecommerce.dress_supplement_tiers_v2 import partition_reviewed
from multimodal_ecommerce.grounded_segmentation import gt_arrays, mapped_row
from multimodal_ecommerce.segmentation import sha256_file

ROOT = Path("artifacts/module3_supplement_tiers_v2")
NAMES = {
    "rescued_vs_v1_correct": "V2 正式保留、V1 降级的正确补报",
    "demoted_unmatched": "条件复核降级的未匹配补报",
    "demoted_correct": "条件复核降级的正确补报",
    "retained_unmatched": "条件复核后正式保留的未匹配补报",
}
COHORTS = {
    "calibration": "自然校准 1024 图",
    "mining": "定向难例 3072 图",
    "development": "开发 500 图",
}


def collect(root: Path) -> tuple[list[dict], dict, dict]:
    """Select the first two distinct source events for each error or rescue type.

    Args:
        root: Complete experimental result directory.

    Returns:
        Selected events, available counts and the checked replay hashes.
    """
    events = {name: [] for name in NAMES}
    evidence = {}
    counts = Counter()
    for role in INITIAL:
        result = read(root / f"{role}.json")
        replay = root / f"{role}.replay.jsonl"
        checksum = sha256_file(replay)
        if checksum != result["replay_sha256"]:
            raise ValueError("V2 case replay changed " + role)
        evidence[str(replay)] = checksum
        rows = [
            json.loads(line) for line in replay.read_text(encoding="utf-8").splitlines()
        ]
        if len(rows) != result["images"]:
            raise ValueError("Incomplete V2 case replay " + role)
        for row in rows:
            for arm in policies():
                for event in row["arms"][arm]["audit"]:
                    is_correct = event["correct_before"]
                    category = None
                    if event["decision"] == "supplemental":
                        category = (
                            "demoted_correct" if is_correct else "demoted_unmatched"
                        )
                    elif not is_correct:
                        category = "retained_unmatched"
                    elif event["p0"] < 0.55:
                        category = "rescued_vs_v1_correct"
                    if category is not None:
                        counts[category] += 1
                        events[category].append(
                            dict(
                                category=category,
                                image_id=row["image_id"],
                                native_index=event["native_index"],
                                role=role,
                                arm=arm,
                                event=event,
                            )
                        )
    selected = []
    for category, options in events.items():
        seen = set()
        for option in sorted(
            options,
            key=lambda r: (r["image_id"], r["native_index"], r["arm"], r["role"]),
        ):
            key = option["role"], option["image_id"], option["native_index"]
            if key in seen:
                continue
            seen.add(key)
            selected.append(option)
            if len(seen) == 2:
                break
    return selected, dict(counts), evidence


def _routing_overlay(image, formal, side):
    masks = np.concatenate((formal["masks"][formal["labels"] == 3], side["masks"]))
    colors = [COLORS["formal"]] * np.count_nonzero(formal["labels"] == 3) + [
        COLORS["supplemental"]
    ] * len(side["labels"])
    return _overlay(image, masks, colors)


def draw_case(row, v1, v2, event, arm, role, output):
    with Image.open(row["image_path"]) as source:
        image = source.convert("RGB")
    labels, masks, _ = gt_arrays(mapped_row(row))
    truths = masks[labels == 3]
    first, first_side = v1
    second, second_side = v2
    canvas = Image.new("RGB", (1400, 800), "white")
    draw = ImageDraw.Draw(canvas)
    name = event["category"]
    record = event["event"]
    draw.text((26, 18), NAMES[name], fill="#18263a", font=_font(28))
    draw.text(
        (26, 55),
        f"{row['image_id']}  |  {COHORTS[role]}  |  {arm}",
        fill="#647088",
        font=_font(17),
    )
    _panel(
        canvas, 26, "原图", image, [("各栏使用相同原图与掩码坐标", "#647088", False)]
    )
    _panel(
        canvas,
        368,
        "连衣裙正确标注",
        _overlay(image, truths, [COLORS["gt"]] * len(truths)),
        [(f"标注连衣裙 {len(truths)} 件", "#397e55", False)],
    )
    for x, title, payload, side in (
        (710, "V1 正式与补充", first, first_side),
        (1052, "V2 正式与补充", second, second_side),
    ):
        _panel(
            canvas,
            x,
            title,
            _routing_overlay(image, payload, side),
            [
                (
                    f"绿色正式 {np.count_nonzero(payload['labels'] == 3)} 件",
                    "#009386",
                    False,
                ),
                (f"橙色补充 {len(side['labels'])} 条", "#b77a12", False),
                (f"来源实例 {record['native_index']}", "#253246", False),
            ],
        )
    draw.line((26, 649, 1378, 649), fill="#dce2e9", width=1)
    values = record["view_scores"]
    score_text = (
        "直接保留，未触发新增视图"
        if values is None
        else "V0 / V1 / V2 = " + " / ".join(f"{p:.4f}" for p in values)
    )
    draw.text((26, 667), score_text, fill="#4f5d73", font=_font(20))
    policy = policies()[arm]
    scored = record["review_score"]
    detail = "直接保留" if scored is None else f"复核分 {scored:.4f}"
    draw.text(
        (26, 702),
        f"{detail}，分歧惩罚 {policy['penalty']:.2f}，准入线 {policy['cutoff']:.2f}。框、掩码与原排序分相同。",
        fill="#4f5d73",
        font=_font(19),
    )
    outcome = (
        "原补报取得唯一明确匹配"
        if record["correct_before"]
        else "原补报未取得唯一明确匹配"
    )
    draw.text(
        (26, 740),
        f"离线核查为{outcome}。正确标注仅用于评测与展示；V2 保留为实验。",
        fill="#4f5d73",
        font=_font(18),
    )
    canvas.save(output)


def render(root: Path) -> Path:
    """Render the case PNGs, HTML index and immutable-source manifest.

    Args:
        root: Completed initial V2 evaluation directory.

    Returns:
        The generated case manifest path.
    """
    selected, counts, evidence = collect(root)
    study = Study(root)
    study.prepare()
    rows = {role: {r["image_id"]: r for r in study.rows(role)} for role in INITIAL}
    output = root / "cases"
    output.mkdir(exist_ok=True)
    records = []
    for selection in selected:
        role = selection["role"]
        row = rows[role][selection["image_id"]]
        _, _, current, probabilities, support, review, marker = study._load(role, row)
        views = {}
        for index in review:
            value = study._view(role, row, index, marker)
            if value is not None:
                views[index] = value["scores"]
        first, first_side, _ = partition_supplements(current, probabilities, V1_POLICY)
        second, second_side, audit = partition_reviewed(
            current,
            probabilities,
            support,
            views,
            policies()[selection["arm"]],
        )
        event = next(a for a in audit if a["native_index"] == selection["native_index"])
        expected = {
            k: v
            for k, v in selection["event"].items()
            if k not in ("correct_before", "target_before")
        }
        if event != expected:
            raise ValueError("Case decision differs from frozen V2 replay")
        stem = f"{selection['category']}_{role}_{selection['image_id'].replace('/', '_')}_{selection['native_index']}_{selection['arm']}.png"
        target = output / stem
        draw_case(
            row,
            (first, first_side),
            (second, second_side),
            selection,
            selection["arm"],
            role,
            target,
        )
        records.append(dict(selection, filename=stem, sha256=sha256_file(target)))
    manifest = dict(
        selected=records,
        counts=counts,
        count_unit="candidate-policy events; a source can appear in several policy arms",
        replay_evidence=evidence,
        script_sha256=sha256_file(Path(__file__)),
        model_forward_calls=0,
        selection="two earliest distinct native sources per category across four fixed arms",
    )
    atomic_json(output / "manifest.json", manifest)
    cards = "\n".join(
        f"<article><h2>{html.escape(NAMES[r['category']])}</h2><p>{html.escape(r['image_id'])} · {html.escape(r['arm'])}</p><img src='{html.escape(r['filename'])}' alt='{html.escape(NAMES[r['category']])}'></article>"
        for r in records
    )
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>分级 V2 条件复核案例</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;color:#243247;background:#f5f7fb;margin:24px auto;max-width:1440px;padding:0 20px}}article{{background:white;padding:18px;margin:22px 0;border:1px solid #dce2e9;border-radius:9px}}img{{width:100%;height:auto}}h2{{font-size:20px;margin:0}}p{{margin:8px 0}}</style>
<h1>分级 V2 条件复核案例</h1><p>对照当前选中的难例补报，展示 V1 与四组固定 V2 规则的正式与补充去向。每类按图像 ID、来源实例和方案名排序，选前两个不同来源实例。正确按既有唯一明确目标匹配口径核查，未匹配补报单列。</p>
<p>校准、定向难例和开发图分开标明。每张图所用方案写在图中，案例来自不同对照方案。新确认集保持封存。</p>{cards}</html>"""
    (output / "index.html").write_text(page, encoding="utf-8")
    return output / "manifest.json"


def main() -> None:
    """Render fixed cases from a completed V2 experimental directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(render(args.root))


if __name__ == "__main__":
    main()
