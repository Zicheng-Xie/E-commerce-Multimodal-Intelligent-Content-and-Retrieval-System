"""Render fixed semantic-tier cases from completed replay, without model calls."""

from __future__ import annotations

import argparse
from collections import Counter
import html
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from module3_semantic_v3_review import Reviews
from module3_supplement_tier_cases import _font, _overlay, _panel
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import (
    digest,
    gt_arrays,
    iter_rows,
    load_prediction,
    mapped_row,
)
from multimodal_ecommerce.segmentation import sha256_file

ROOT = Path("artifacts/module3_semantic_tiers_v3")
MANIFEST = Path("artifacts/module3_dress_hard_verifier_v1/subsets/development.jsonl")
NAMES = {
    "false_hard_demoted": "未获独有 GT 信用的旧补报被降级",
    "correct_hard_demoted": "已获独有 GT 信用的旧补报被降级",
    "false_old_retained": "未获独有 GT 信用的旧补报仍保留",
    "new_correct": "新增补报获得独有 GT 信用",
    "new_false": "新增补报未获独有 GT 信用",
}
CLASS_NAMES = {1: "上装", 2: "下装", 3: "连衣裙"}
CLASS_COLORS = {1: (64, 111, 190), 2: (146, 96, 175), 3: (0, 143, 125)}
GT_COLOR = (55, 148, 85)
SIDE_COLOR = (220, 139, 25)
FOCUS_COLOR = (242, 182, 44)
TYPE_NAMES = {
    "one_piece_dress": "一件式连衣裙",
    "upper_garment": "上装",
    "lower_garment": "下装",
    "separates_outfit": "独立上下装搭配",
    "uncertain": "不确定",
}
WAIST_NAMES = {
    "continuous": "连续",
    "separate": "分离",
    "occluded": "被遮挡",
    "uncertain": "不确定",
}
COMPLETE_NAMES = {"yes": "完整", "no": "局部", "uncertain": "不确定"}


def _category(event: dict) -> str | None:
    if event["kind"] == "existing":
        if event["decision"] == "supplemental":
            return (
                "correct_hard_demoted"
                if event["correct_before"]
                else "false_hard_demoted"
            )
        if event["decision"] == "formal" and not event["correct_after"]:
            return "false_old_retained"
    elif event["kind"] == "new" and event["decision"] == "formal":
        return "new_correct" if event["correct_after"] else "new_false"
    return None


def _choice(root: Path) -> tuple[dict, dict]:
    path = root / "selection.json"
    choice = read(path)
    evidence = {str(path): sha256_file(path)}
    for filename, checksum in choice.get("evidence", {}).items():
        source = root / filename
        if sha256_file(source) != checksum:
            raise ValueError("Semantic case selection evidence changed")
        evidence[str(source)] = checksum
    stage = choice.get("stage")
    if stage in ("expanded", "existing_only") and choice.get("name"):
        selected = dict(
            arm=choice["name"],
            stem="development_expanded" if stage == "expanded" else "development",
            diagnostic=False,
            selection_stage=stage,
        )
    elif stage == "no_winner":
        source = root / "expansion_decision.json"
        expansion = read(source)
        ranking = expansion.get("diagnostic_ranking", [])
        if not ranking:
            raise ValueError("No completed semantic diagnostic arm is available")
        evidence[str(source)] = sha256_file(source)
        selected = dict(
            arm=ranking[0],
            stem="development_expanded",
            diagnostic=True,
            selection_stage=stage,
        )
    else:
        raise ValueError("Semantic cases require a completed frozen selection")
    return selected, evidence


def collect(root: Path, *, per_type: int = 4, total: int = 12) -> dict:
    """Select ID-sorted, source-deduplicated events from one completed policy.

    Args:
        root: Independent V3 artifact directory containing a final selection.
        per_type: Maximum distinct native sources shown for each case type.
        total: Maximum total cases, assigned round-robin across available types.

    Returns:
        Selected events, complete available counts and verified frozen identities.
    """
    if not 1 <= per_type <= 4 or not 1 <= total <= 12:
        raise ValueError("Cases permit one to four per type and at most twelve total")
    root = Path(root)
    choice, evidence = _choice(root)
    stem, arm = choice["stem"], choice["arm"]
    marker, replay = root / (stem + ".json"), root / (stem + ".replay.jsonl")
    summary = read(marker)
    if sha256_file(replay) != summary["replay_sha256"]:
        raise ValueError("Semantic case replay differs from completed evaluation")
    if arm not in summary["identity"]["arms"]:
        raise ValueError("Selected semantic arm is absent from its replay")
    if not choice["diagnostic"]:
        selected_policy = read(root / "selection.json")["policy"]
        if summary["identity"]["arms"][arm] != selected_policy:
            raise ValueError("Selected semantic case policy changed")
    catalog_path = root / "catalog/development.jsonl"
    catalog_marker = root / "catalog/development.json"
    catalog_receipt = read(catalog_marker)
    if sha256_file(catalog_path) != catalog_receipt["sha256"]:
        raise ValueError("Semantic case catalog changed")
    catalog = {r["image_id"]: r for r in iter_rows(catalog_path)}
    rows = list(iter_rows(replay))
    if (
        len(rows) != summary["images"]
        or len(rows) != len(catalog)
        or len({r["image_id"] for r in rows}) != len(rows)
    ):
        raise ValueError("Semantic case replay is incomplete or repeats an image")
    events: dict[str, list] = {name: [] for name in NAMES}
    counts: Counter = Counter()
    for row in rows:
        source = catalog.get(row["image_id"])
        if (
            source is None
            or row["identity"] != summary["identity"]
            or row["record_sha256"] != digest(source)
        ):
            raise ValueError("Semantic case replay source identity changed")
        for event in row["arms"][arm]["audit"]:
            category = _category(event)
            if category is not None:
                counts[category] += 1
                events[category].append(
                    dict(
                        category=category,
                        image_id=row["image_id"],
                        native_index=int(event["native_index"]),
                        event=event,
                    )
                )
    for options in events.values():
        options.sort(key=lambda r: (r["image_id"], r["native_index"]))
    selected, seen, chosen_counts = [], set(), Counter()
    # A first pass gives each available event type visibility before more examples.
    for _ in range(per_type):
        for category, options in events.items():
            while options:
                event = options.pop(0)
                key = (event["image_id"], event["native_index"])
                if key in seen:
                    continue
                selected.append(event)
                seen.add(key)
                chosen_counts[category] += 1
                break
            if len(selected) >= total:
                break
        if len(selected) >= total:
            break
    evidence.update(
        {str(p): sha256_file(p) for p in (marker, replay, catalog_path, catalog_marker)}
    )
    return dict(
        **choice,
        policy=summary["identity"]["arms"][arm],
        selected=selected,
        available_counts={name: counts[name] for name in NAMES},
        selected_counts=dict(chosen_counts),
        evidence=evidence,
        selection_rule="image_id,native_index sorted; round-robin types; unique sources",
    )


def _validate_compact(
    record: dict, sources: list[int], scores: list[float], value: dict
):
    n = record["native_count"]
    labels = [*record["labels"], *([3] * len(sources))]
    expected_scores = np.asarray([*record["native_scores"], *scores], dtype=np.float32)
    if (
        len(record["labels"]) != n
        or value["labels"] != labels
        or not np.array_equal(expected_scores, np.asarray(value["scores"], np.float32))
    ):
        raise ValueError("Rendered semantic rows differ from frozen compact replay")


def _load_views(record: dict, replay: dict, arm: str) -> dict:
    prediction = load_prediction(record["prediction_path"])
    n = record["native_count"]
    if not np.array_equal(prediction["labels"][:n], record["labels"]):
        raise ValueError("Rendered semantic native categories changed")
    old = [(int(i), float(s)) for i, s in record["current_supplements"]]
    audit = replay["arms"][arm]["audit"]
    demoted = {
        int(e["native_index"])
        for e in audit
        if e["kind"] == "existing" and e["decision"] == "supplemental"
    }
    candidate = [(i, s) for i, s in old if i not in demoted]
    candidate.extend(
        (int(e["native_index"]), float(e["final_score"]))
        for e in audit
        if e["kind"] == "new" and e["decision"] == "formal"
    )
    for rows, compact in (
        (old, replay["baseline"]),
        (candidate, replay["arms"][arm]["compact"]),
    ):
        _validate_compact(record, [i for i, _ in rows], [s for _, s in rows], compact)
    native = prediction["masks"][:n]
    labels = np.asarray(record["labels"], dtype=np.int64)

    def arrays(rows):
        indices = [i for i, _ in rows]
        masks = np.concatenate((native, native[indices]), axis=0)
        return dict(labels=np.r_[labels, np.full(len(indices), 3)], masks=masks)

    return dict(
        native_masks=native,
        baseline=arrays(old),
        candidate=arrays(candidate),
        baseline_supplements=len(old),
        candidate_supplements=len(candidate),
    )


def _teacher_review(root: Path, event: dict) -> dict:
    path = (
        root
        / "reviews/development"
        / (
            event["image_id"].replace("/", "_")
            + "_"
            + str(event["native_index"])
            + ".json"
        )
    )
    value = Reviews(SimpleNamespace(root=root))._validated(path)
    if (
        value["job"]["image_id"] != event["image_id"]
        or value["job"]["native_index"] != event["native_index"]
        or value["label"] != event["event"]["teacher_label"]
        or len(value["result"]["responses"]) != 2
    ):
        raise ValueError("Case teacher evidence differs from replay")
    return dict(path=str(path), sha256=sha256_file(path), **value)


def _outlined(image: Image.Image, mask: np.ndarray, color: tuple) -> Image.Image:
    binary = Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255)
    expanded = np.asarray(binary.filter(ImageFilter.MaxFilter(5)), dtype=np.uint8)
    eroded = np.asarray(binary.filter(ImageFilter.MinFilter(3)), dtype=np.uint8)
    pixels = np.asarray(image.convert("RGB")).copy()
    pixels[expanded != eroded] = color
    return Image.fromarray(pixels)


def _colored(image: Image.Image, value: dict) -> Image.Image:
    return _overlay(
        image, value["masks"], [CLASS_COLORS[int(c)] for c in value["labels"]]
    )


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: Any, width: int) -> list[str]:
    lines, line = [], ""
    for character in text:
        if character == "\n" or draw.textlength(line + character, font=font) > width:
            lines.append(line)
            line = "" if character == "\n" else character
        else:
            line += character
    return [*lines, line] if line or not lines else lines


def draw_case(
    source: dict,
    truth: tuple,
    views: dict,
    selection: dict,
    teacher: dict,
    output: Path,
):
    """Show model evidence and offline matching in separate labeled figure regions."""
    with Image.open(source["image_path"]) as opened:
        original = opened.convert("RGB")
    event, index = selection["event"], selection["native_index"]
    mask = views["native_masks"][index]
    label = (
        "诊断方案 · 未通过自动升级"
        if selection["diagnostic"]
        else "入选实验方案 · 尚未并入主线"
    )
    canvas = Image.new("RGB", (1400, 1400), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((26, 16), NAMES[selection["category"]], font=_font(28), fill="#203149")
    draw.text(
        (26, 53),
        f"{label}  |  {source['image_id']}  |  {selection['arm']}",
        font=_font(16),
        fill="#5c6a7e",
    )
    truth_labels, truth_masks, _ = truth
    truth_view = _overlay(original, truth_masks, [GT_COLOR] * len(truth_masks))
    after = _colored(original, views["candidate"])
    focus_color = SIDE_COLOR if event["decision"] == "supplemental" else FOCUS_COLOR
    panels = (
        (
            26,
            "原图与核验区域",
            _outlined(original, mask, FOCUS_COLOR),
            [(f"原生来源 #{index}，金色细线标出核验区域", "#5c6a7e", False)],
        ),
        (
            368,
            "正确标注 · 仅用于离线核查",
            truth_view,
            [
                (
                    "／".join(
                        f"{CLASS_NAMES[c]} {int(np.count_nonzero(truth_labels == c))}"
                        for c in (1, 2, 3)
                    ),
                    "#397e55",
                    False,
                )
            ],
        ),
        (
            710,
            "当前主线正式预测",
            _outlined(_colored(original, views["baseline"]), mask, FOCUS_COLOR),
            [
                (
                    f"原生预测完整保留，补报 {views['baseline_supplements']} 条",
                    "#5c6a7e",
                    False,
                )
            ],
        ),
        (
            1052,
            "诊断／候选正式预测",
            _outlined(after, mask, focus_color),
            [
                (f"正式补报 {views['candidate_supplements']} 条", "#5c6a7e", False),
                (
                    (
                        "橙色轮廓为移入补充的核验区域"
                        if event["decision"] == "supplemental"
                        else "金色轮廓为本例核验区域"
                    ),
                    "#b77a12",
                    False,
                ),
            ],
        ),
    )
    for x, title, image, lines in panels:
        _panel(canvas, x, title, image, lines)
    draw.line((26, 633, 1374, 633), fill="#dce2e9", width=1)
    margin = event.get("margin")
    margin_text = "缺失" if margin is None else f"{margin:+.6f}"
    draw.text(
        (26, 650),
        f"预测证据  |  语义差值 {margin_text}  |  双次裁决 {event['teacher_label']}  |  去向 {event['decision']}",
        font=_font(20),
        fill="#253246",
    )
    draw.text(
        (26, 684),
        f"决策原因 {event['reason']}  |  上装蓝色、下装紫色、连衣裙青色；绿色只表示 GT。",
        font=_font(18),
        fill="#5c6a7e",
    )
    y, font = 728, _font(19)
    for number, response in enumerate(teacher["result"]["responses"], 1):
        text = (
            f"模型第 {number} 次可见依据  |  类型 {TYPE_NAMES[response['garment_type']]}，"
            f"腰部 {WAIST_NAMES[response['waist_connection']]}，区域 {COMPLETE_NAMES[response['region_complete']]}。"
            f"{response['evidence_cn']}"
        )
        for line in _wrap(draw, text, font, 1348):
            draw.text((26, y), line, font=font, fill="#253246")
            y += 27
        y += 12
    outcome = (
        f"离线 GT 信用  |  原方案 {event['correct_before']}，候选方案 {event['correct_after']}；"
        f"对应目标 {event.get('baseline_target')} → {event.get('candidate_target')}。"
        "独有信用要求明确匹配连衣裙，且目标未被原生连衣裙或先处理的补报覆盖。"
        "未获信用可能是重复、已有目标的更佳轮廓或匹配不明确，不能直接认定发生错类。标注未进入模型提问。"
    )
    y += 6
    for line in _wrap(draw, outcome, _font(18), 1348):
        draw.text((26, y), line, font=_font(18), fill="#5c6a7e")
        y += 26
    if y > canvas.height - 15:
        raise ValueError("Case evidence exceeded its canvas instead of being truncated")
    canvas.crop((0, 0, 1400, max(920, y + 22))).save(output)


def render(root: Path = ROOT, *, manifest: Path = MANIFEST) -> Path:
    """Build PNG cases, a readable HTML index and a provenance JSON index.

    Args:
        root: Completed independent experiment root.
        manifest: Frozen development source rows containing offline annotations.

    Returns:
        The JSON case index. No model is loaded or called during rendering.
    """
    root, manifest = Path(root), Path(manifest)
    selection = collect(root)
    catalog = {r["image_id"]: r for r in iter_rows(root / "catalog/development.jsonl")}
    source_receipt = read(root / "catalog/development.json")
    if sha256_file(manifest) != source_receipt["identity"]["manifest_sha256"]:
        raise ValueError("Semantic case GT manifest identity changed")
    sources = {r["image_id"]: r for r in iter_rows(manifest)}
    replays = {
        r["image_id"]: r
        for r in iter_rows(root / (selection["stem"] + ".replay.jsonl"))
    }
    output = root / "cases"
    output.mkdir(exist_ok=True)
    records = []
    for event in selection["selected"]:
        record = catalog[event["image_id"]]
        source = sources[event["image_id"]]
        if (
            source["split"] != "validation"
            or source["image_path"] != record["image_path"]
            or sha256_file(Path(source["image_path"])) != record["image_sha256"]
            or sha256_file(Path(source["annotation_path"]))
            != source["annotation_sha256"]
        ):
            raise ValueError("Semantic case image or offline GT bytes changed")
        views = _load_views(record, replays[event["image_id"]], selection["arm"])
        teacher = _teacher_review(root, event)
        option = dict(event, arm=selection["arm"], diagnostic=selection["diagnostic"])
        filename = f"{event['category']}_{event['image_id'].replace('/', '_')}_{event['native_index']}.png"
        target = output / filename
        draw_case(source, gt_arrays(mapped_row(source)), views, option, teacher, target)
        records.append(
            dict(
                option,
                filename=filename,
                sha256=sha256_file(target),
                teacher=dict(path=teacher["path"], sha256=teacher["sha256"]),
            )
        )
    index = dict(
        selection,
        selected=records,
        model_forward_calls=0,
        inference_gt_used=False,
        gt_use="offline unique-target credit and the separately labeled ground-truth panel only",
        default_changed=False,
        automatic_adoption=False,
        script_sha256=sha256_file(Path(__file__)),
        manifest_sha256=sha256_file(manifest),
        count_unit="unique source candidate events for one frozen selected policy",
    )
    atomic_json(output / "index.json", index)
    cards = "\n".join(
        f"<article><h2>{html.escape(NAMES[r['category']])}</h2><p>{html.escape(r['image_id'])} · source {r['native_index']}</p><img src='{html.escape(r['filename'])}' alt='{html.escape(NAMES[r['category']])}'></article>"
        for r in records
    )
    tag = (
        "诊断方案，未通过自动升级"
        if selection["diagnostic"]
        else "入选实验方案，尚未并入主线"
    )
    empty = (
        "<p>本方案没有符合固定案例类型的事件，未补造案例。</p>" if not records else ""
    )
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>分级 V3 语义裁决案例</title>
<style>body{{font:16px/1.65 system-ui,sans-serif;color:#26364b;background:#f5f7fa;max-width:1440px;margin:28px auto;padding:0 18px}}article{{background:white;border:1px solid #dbe2eb;border-radius:10px;padding:18px;margin:24px 0}}img{{width:100%;height:auto}}h2{{font-size:21px}}.tag{{color:#8c5727;font-weight:600}}</style>
<h1>分级 V3 语义裁决案例</h1><p class="tag">{html.escape(tag)} · {html.escape(selection['arm'])}</p>
<p>原 500 张开发图。每类按图像 ID 与来源实例排序，轮流选择，最多每类 4 个、合计 12 个不同来源。绿色标注只参与离线核查，教师只见原图及预测区域。正式输出保留原生上下装，候选中文证据保持原文。</p>
<p>“独有 GT 信用”沿用既有离线口径。候选须明确匹配连衣裙、mask IoU 至少为 0.5，且对应目标尚未被原生连衣裙或先处理的补报覆盖，每件 GT 最多记一条补报信用。“未获信用”也可能来自重复补报、已有目标的更佳掩码或匹配歧义，不能直接解释为视觉错类或错误轮廓；AP 的独立排序与匹配计算仍以完整评测为准。</p>
<p>本页同时展示不同去向，案例不代表总体比例。模型前向调用为 0，来自冻结回放和真实裁决收据。</p>{empty}{cards}</html>"""
    (output / "index.html").write_text(page, encoding="utf-8")
    return output / "index.json"


def main() -> None:
    """Render cases only after the frozen development selection completes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    print(render(args.root, manifest=args.manifest))


if __name__ == "__main__":
    main()
