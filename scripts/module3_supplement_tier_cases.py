"""Render deterministic same-image cases from frozen supplement-tier replay."""

from __future__ import annotations

import argparse
from collections import Counter
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from module3_dress_hard_capture import paths, receipt
from module3_dress_hard_data import ROOT as PARENT
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_supplement_tiers import partition_supplements
from multimodal_ecommerce.dress_visual_verifier import Verifier
from multimodal_ecommerce.grounded_segmentation import (
    digest,
    gt_arrays,
    iter_rows,
    load_prediction,
    mapped_row,
    verify_input,
)
from multimodal_ecommerce.module3_conditional_release import load_conditional_release
from multimodal_ecommerce.module3_hard_release import load_hard_release
from multimodal_ecommerce.module3_hard_runtime import append_verified
from multimodal_ecommerce.segmentation import sha256_file

ROOT = Path("artifacts/module3_supplement_tiers_v1")
ROLES = ("development", "formal", "confirmation")
CATEGORIES = (
    "supplemental_unmatched",
    "supplemental_correct",
    "filtered_unmatched",
    "filtered_correct",
    "formal_unmatched",
    "formal_correct",
)
NAMES = {
    "supplemental_unmatched": "移入补充的未匹配候选",
    "supplemental_correct": "移入补充的正确补报",
    "filtered_unmatched": "规则过滤的未匹配候选",
    "filtered_correct": "规则过滤的正确补报",
    "formal_unmatched": "正式保留的未匹配候选",
    "formal_correct": "正式保留的正确补报",
}
REASONS = {
    "high_confidence": "达到正式门槛",
    "low_confidence": "移入补充列表",
    "empty_mask": "空掩码",
    "small_area": "面积过小",
    "independent_upper_lower_overlap": "独立上下装高度重叠",
}
COLORS = dict(
    gt=(57, 151, 91),
    old=(69, 113, 195),
    formal=(0, 147, 134),
    supplemental=(211, 145, 28),
)
CHINESE_FONT = Path("/System/Library/Fonts/STHeiti Light.ttc")
ARIAL_FONT = Path("/System/Library/Fonts/Supplemental/Arial.ttf")


def _font(size: int, *, ascii_text: bool = False) -> ImageFont.FreeTypeFont:
    path = ARIAL_FONT if ascii_text else CHINESE_FONT
    return ImageFont.truetype(str(path), size)


def _overlay(image: Image.Image, masks: np.ndarray, colors: list[tuple]) -> Image.Image:
    base = image.convert("RGBA")
    for mask, color in zip(masks, colors, strict=True):
        pixels = np.zeros((*mask.shape, 4), dtype=np.uint8)
        pixels[mask] = (*color, 86)
        base = Image.alpha_composite(base, Image.fromarray(pixels))
    return base.convert("RGB")


def _panel(canvas, x, title, image, lines):
    draw = ImageDraw.Draw(canvas)
    draw.text((x, 82), title, font=_font(23), fill="#253246")
    frame = (x, 121, x + 326, 533)
    draw.rounded_rectangle(frame, radius=7, fill="#f1f3f7", outline="#dbe1e9")
    fitted = ImageOps.contain(image, (324, 410), Image.Resampling.LANCZOS)
    canvas.paste(
        fitted, (x + (326 - fitted.width) // 2, 122 + (410 - fitted.height) // 2)
    )
    for index, (text, color, ascii_text) in enumerate(lines):
        draw.text(
            (x, 549 + index * 28),
            text,
            font=_font(18, ascii_text=ascii_text),
            fill=color,
        )


def draw_case(row, current, formal, supplemental, event, output, category, role):
    """Render comparable original-resolution masks without changing geometry."""
    with Image.open(row["image_path"]) as image:
        original = image.convert("RGB")
    gt_labels, gt_masks, _ = gt_arrays(mapped_row(row))
    gt = gt_masks[gt_labels == 3]
    hard = current["masks"][current["source"] == "hard_verifier"]
    accepted = formal["masks"][formal["labels"] == 3]
    extra = supplemental["masks"]
    combined = np.concatenate((accepted, extra), axis=0)
    canvas = Image.new("RGB", (1400, 740), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((26, 18), NAMES[category], fill="#18263a", font=_font(29))
    batch = {
        "development": "开发 500 图",
        "formal": "已知回归 5000 图",
        "confirmation": "已用确认 1000 图",
    }[role]
    draw.text(
        (26, 55), f"{row['image_id']}  |  {batch}", fill="#647088", font=_font(17)
    )
    reason = REASONS[event["reason"]]
    probability = event["probability"]
    source = event["native_index"]
    _panel(
        canvas,
        26,
        "原图",
        original,
        [("与其他三栏使用相同图像和尺度", "#647088", False)],
    )
    _panel(
        canvas,
        368,
        "连衣裙正确标注",
        _overlay(original, gt, [COLORS["gt"]] * len(gt)),
        [(f"连衣裙标注共 {len(gt)} 件", "#397e55", False)],
    )
    _panel(
        canvas,
        710,
        "分级前的难例补报",
        _overlay(original, hard, [COLORS["old"]] * len(hard)),
        [
            (f"图中难例补报 {len(hard)} 条", "#4571c3", False),
            (f"source {source}  |  confidence {probability:.4f}", "#253246", True),
        ],
    )
    colors = [COLORS["formal"]] * len(accepted) + [COLORS["supplemental"]] * len(extra)
    _panel(
        canvas,
        1052,
        "冻结方案的正式与补充",
        _overlay(original, combined, colors),
        [
            (f"绿色为正式 {len(accepted)} 件", "#009386", False),
            (f"橙色为补充 {len(extra)} 条", "#b77a12", False),
            (reason, "#253246", False),
        ],
    )
    draw.line((26, 649, 1378, 649), fill="#dce2e9", width=1)
    draw.text(
        (26, 667),
        "核验置信分决定输出去向。对照共用相同检测框、轮廓和原排序分。",
        fill="#4f5d73",
        font=_font(20),
    )
    outcome = (
        "原补报取得唯一明确匹配"
        if event["correct_before"]
        else "原补报未取得唯一明确匹配"
    )
    draw.text(
        (26, 701),
        f"离线核查为{outcome}。正确标注仅用于评测和本图展示。",
        fill="#4f5d73",
        font=_font(18),
    )
    canvas.save(output)


def collect(root: Path, candidate: str):
    """Read completed replay files and select two earliest distinct events per kind."""
    events = {name: [] for name in CATEGORIES}
    evidence = {}
    totals = Counter()
    for role in ROLES:
        path = root / f"{role}.replay.jsonl"
        summary = read(root / f"{role}.json")
        checksum = sha256_file(path)
        if checksum != summary["replay_sha256"]:
            raise ValueError(
                "Case replay hash differs from completed evaluation " + role
            )
        rows = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        ]
        if len(rows) != summary["images"]:
            raise ValueError(
                "Case replay count differs from completed evaluation " + role
            )
        evidence[str(path)] = checksum
        for record in rows:
            for event in record["arms"][candidate]["audit"]:
                category = event["decision"] + (
                    "_correct" if event["correct_before"] else "_unmatched"
                )
                totals[category] += 1
                events[category].append(
                    (record["image_id"], int(event["native_index"]), role, event)
                )
    selected = []
    seen = set()
    for category in CATEGORIES:
        count = 0
        for image_id, native_index, role, event in sorted(
            events[category], key=lambda value: value[:3]
        ):
            key = image_id, native_index
            if key in seen:
                continue
            selected.append(
                dict(
                    category=category,
                    image_id=image_id,
                    native_index=native_index,
                    role=role,
                    event=event,
                )
            )
            seen.add(key)
            count += 1
            if count == 2:
                break
    return selected, dict(totals), evidence


def render(root: Path) -> Path:
    """Create deterministic PNGs, their HTML index and a hashed case manifest.

    Args:
        root: Completed supplement-tier experiment directory.

    Returns:
        The case manifest path. Reconstruction uses frozen prediction and feature
        caches and performs no detector, segmenter or visual-encoder inference.
    """
    decision = read(root / "decision.json")
    candidate = decision["diagnostic"]
    policy = decision["selected_policy"]
    selected, totals, evidence = collect(root, candidate)
    release = load_hard_release()
    model = Verifier.load(release["checkpoint"])
    _, study, _ = load_conditional_release()
    capture_identity = digest(read(PARENT / "capture_protocol.json"))
    row_maps = {
        role: {
            row["image_id"]: row
            for row in iter_rows(PARENT / "subsets" / f"{role}.jsonl")
        }
        for role in ROLES
    }
    folder = root / "cases"
    folder.mkdir(parents=True, exist_ok=True)
    for record in selected:
        row = row_maps[record["role"]][record["image_id"]]
        verify_input(row)
        marker = receipt(PARENT, record["role"], row, capture_identity)
        if marker is None:
            raise ValueError("Case capture receipt is absent")
        pred_path, vec_path, _ = paths(PARENT, record["role"], row)
        prediction = load_prediction(pred_path)
        with np.load(vec_path, allow_pickle=False) as vectors:
            current, trace = append_verified(
                prediction,
                vectors["ids"],
                vectors["x"],
                vectors["scores"],
                model,
                0.50,
                study.config["dress_dedup_iou"],
            )
        probabilities = {int(index): float(value[1]) for index, value in trace.items()}
        formal, supplemental, audit = partition_supplements(
            current, probabilities, policy
        )
        observed = next(
            event for event in audit if event["native_index"] == record["native_index"]
        )
        if any(observed[key] != record["event"][key] for key in observed):
            raise ValueError(
                "Case replay decision differs from reconstructed frozen output"
            )
        filename = f"{record['category']}_{record['image_id'].replace('/', '_')}_{record['native_index']}.png"
        draw_case(
            row,
            current,
            formal,
            supplemental,
            record["event"],
            folder / filename,
            record["category"],
            record["role"],
        )
        record.update(
            png=filename,
            png_sha256=sha256_file(folder / filename),
            image_sha256=row["image_sha256"],
            capture_sha256=sha256_file(pred_path),
        )
    evidence[str(root / "decision.json")] = sha256_file(root / "decision.json")
    evidence[str(Path(__file__))] = sha256_file(Path(__file__))
    manifest = dict(
        candidate=candidate,
        policy=policy,
        selected=selected,
        totals=totals,
        evidence=evidence,
        selection="two_earliest_image_ids_per_event_category",
        large_model_forwards=0,
        cohorts_previously_exposed=True,
    )
    atomic_json(folder / "manifest.json", manifest)
    blocks = []
    for category in CATEGORIES:
        figures = [record for record in selected if record["category"] == category]
        body = "".join(
            f'<figure><img loading="lazy" src="{html.escape(record["png"])}" '
            f'alt="{html.escape(NAMES[category])}"><figcaption>'
            f'{html.escape(record["image_id"])}，来源实例 {record["native_index"]}'
            "</figcaption></figure>"
            for record in figures
        )
        if not figures:
            body = "<p>冻结候选在三批图中未出现此类事件。</p>"
        blocks.append(
            f"<section><h2>{NAMES[category]}（全量 {totals.get(category, 0)} 条）</h2>{body}</section>"
        )
    document = (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>连衣裙补报分级案例</title><style>"
        "body{max-width:1420px;margin:30px auto;padding:0 18px;color:#253246;"
        'font:17px/1.7 Arial,"Songti SC",serif;background:#f6f8fb}'
        "figure{margin:18px 0;background:white;padding:8px;border:1px solid #dce2e9}"
        "img{display:block;width:100%;height:auto}figcaption{padding:4px 12px}"
        "h1{font-size:28px}h2{font-size:23px;margin-top:32px}</style>"
        "<h1>连衣裙补报分级与过滤案例</h1>"
        "<p>按图像 ID、来源实例排序，每种事件最多展示两条。开发 500 图、历史 5000 图和后续 1000 图均已曝光，"
        "本页用于解释同图回归。冻结候选的展示不表示已经切换默认版本。</p>"
        "<p>“正确”沿用评测中的唯一且明确目标匹配口径，未取得该匹配的候选计为未匹配，"
        "其中可能包含重复补报。绿色为正式连衣裙，橙色为低置信补充候选，蓝色为分级前难例补报。"
        "正式指标读取正式输出，补充列表用于展示和复查。</p>"
        f'<p>冻结候选 {html.escape(candidate)}，正式核验门槛 {policy["high_confidence"]:.2f}。'
        '<a href="manifest.json">查看逐条来源与 SHA-256</a></p>'
        + "".join(blocks)
        + "</html>"
    )
    (folder / "index.html").write_text(document, encoding="utf-8")
    return folder / "manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(render(args.root))


if __name__ == "__main__":
    main()
