"""Source-backed SVG/PNG curves and plain-language regression report."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

NAMES = {"1": "Upper garments", "2": "Lower garments", "3": "Dresses"}
COLORS = {"legacy": "#C77735", "grounded": "#2877A8"}


def _plot(root: Path, results: dict, kind: str) -> None:
    canvas = Image.new("RGB", (1320, 410), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=15)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="410" viewBox="0 0 1320 410">',
        '<rect width="1320" height="410" fill="white"/>',
    ]

    def _text(x, y, value, color="#273444"):
        draw.text((x, y), value, fill=color, font=font)
        svg.append(
            f'<text x="{x}" y="{y+14}" font-family="Arial,sans-serif" font-size="15" fill="{color}">{html.escape(value)}</text>'
        )

    def _line(points, color, width=2):
        draw.line(points, fill=color, width=width)
        coords = " ".join(f"{x:.3f},{y:.3f}" for x, y in points)
        svg.append(
            f'<polyline points="{coords}" stroke="{color}" stroke-width="{width}" fill="none"/>'
        )

    title = (
        "Mask AP by matching IoU"
        if kind == "ap_iou"
        else "Mask precision-recall at IoU " + ("0.50" if kind == "pr50" else "0.75")
    )
    _text(30, 10, title + " | same 5,000 historical validation images")
    for i, model in enumerate(COLORS):
        _line([(890 + i * 190, 20), (920 + i * 190, 20)], COLORS[model], 3)
        _text(
            926 + i * 190,
            10,
            "Old Mask R-CNN" if model == "legacy" else "DINO + HQ-SAM",
            COLORS[model],
        )
    for column, category in enumerate(NAMES):
        left, top, width, height = 55 + column * 435, 85, 350, 250
        _text(left, 49, NAMES[category])
        for t in range(6):
            y = top + height * (1 - t / 5)
            _line([(left, y), (left + width, y)], "#E6EAF0", 1)
            _text(left - 35, y - 8, f"{t/5:.1f}")
            x = left + width * t / 5
            _text(
                x - 10,
                top + height + 10,
                f"{0.5+0.45*t/5:.2f}" if kind == "ap_iou" else f"{t/5:.1f}",
            )
        _line(
            [(left, top), (left, top + height), (left + width, top + height)],
            "#758195",
            1,
        )
        _text(
            left + 105,
            top + height + 36,
            "Matching mask IoU" if kind == "ap_iou" else "Recall",
        )
        for model in COLORS:
            data = results[model]["mask_ious"]
            value = data["per_class"][category]
            if kind == "ap_iou":
                xs = [(v["iou"] - 0.5) / 0.45 for v in value["curves"]]
                ys = [v["ap"] for v in value["curves"]]
            else:
                xs = data["recall_grid"]
                ys = value["curves"][0 if kind == "pr50" else 5]["precision"]
            _line(
                [(left + width * x, top + height * (1 - y)) for x, y in zip(xs, ys)],
                COLORS[model],
                3,
            )
    _text(
        30,
        389,
        "AP/precision range: 0-1. Project evaluator; 101-point interpolation; not the full COCO protocol.",
    )
    folder = root / "figures"
    folder.mkdir(exist_ok=True)
    canvas.save(folder / (kind + ".png"))
    (folder / (kind + ".svg")).write_text(
        "\n".join(svg) + "\n</svg>\n", encoding="utf-8"
    )


def write_report(root: Path, results: dict) -> None:
    """Write figures, metric tables and auxiliary comparisons from real results.

    Args:
        root: Independent diagnosis output directory.
        results: Verified old/new original results and separate auxiliary results.
    """
    for kind in ("ap_iou", "pr50", "pr75"):
        _plot(root, results, kind)
    lines = [
        "# 模块三：上装与下装5000图退步归因",
        "",
        "本轮承接提示词及打分核查，只重算历史缓存，没有模型推理、训练、SAM 3实测或1000图确认。新旧各5000张、8192个GT，官方split不变。两组原始mask AP及逐类AP/AP50均与历史值一致（容差1e-12）。",
        "",
        "## 原始结果与更严格匹配",
        "",
        "|类别|方案|mask AP|AP50|AP75|box AP50|box AP75|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for c in NAMES:
        for name in COLORS:
            m = results[name]["mask_ious"]["per_class"][c]
            b = results[name]["box_ious"]["per_class"][c]
            lines.append(
                f"|{NAMES[c]}|{name}|{m['ap']:.2%}|{m['ap50']:.2%}|{m['ap75']:.2%}|{b['ap50']:.2%}|{b['ap75']:.2%}|"
            )
    lines += [
        "",
        "AP使用项目内101点类感知匹配，不是完整COCO评测。box AP不等于已有覆盖率。新旧方案保留各自冻结的缩放和阈值，不能把方案差异直接解释成单一模型组件的因果效果。",
        "",
        "![各IoU阈值AP](figures/ap_iou.png)",
        "",
        "![AP50曲线](figures/pr50.png)",
        "",
        "![AP75曲线](figures/pr75.png)",
        "",
        "## GT辅助反事实：估计可改进空间，不是模型成绩",
        "",
        "|方案|类别|原AP50|只纠类别|只改排序|只去重复|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name in COLORS:
        for c in NAMES:
            values = [results[name]["mask_ious"]["per_class"][c]["ap50"]] + [
                results[name]["auxiliary"][v]["per_class"][c]["ap50"]
                for v in ("label_oracle", "rank_oracle", "duplicate_oracle")
            ]
            lines.append(
                f"|{name}|{NAMES[c]}|" + "|".join(f"{v:.2%}" for v in values) + "|"
            )
    lines += [
        "",
        "类别辅助：仅对与任一GT mask IoU≥0.5的预测，改为最高IoU目标的类别；框、mask和原分数不变。排序辅助：类别和几何不变，以同类GT最大mask IoU排序，原分数打破同分。去重复辅助：在原分数顺序下只移除已被更高分预测匹配的同类IoU≥0.5候选；低重叠额外预测保留。",
        "",
        "三项分别运行，不可相加；它们不是可直接部署的方案、完整TIDE或严格理论上界。类别辅助可能改变类间匹配，去重复依据0.5阈值，不保证所有高IoU阈值的匹配最优。GT始终在诊断侧，未回写预测或加入预测接口。",
        "",
        "## 排名前100的预测：相同数量口径",
        "",
        "|方案|类别|前100中匹配|错类重叠|重复|同类低IoU|其他未匹配|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    from collections import Counter

    for name in COLORS:
        for c in NAMES:
            counts = Counter(
                r["reason"]
                for r in results[name]["prediction_errors"][c]["ranked_first100"]
            )
            lines.append(
                f"|{name}|{NAMES[c]}|"
                + "|".join(
                    str(counts[k])
                    for k in (
                        "matched",
                        "wrong_class_overlap",
                        "duplicate",
                        "same_class_low_iou",
                        "other_unmatched",
                    )
                )
                + "|"
            )
    lines += [
        "",
        "按每类全体预测原分数排序，原图ID/实例顺序打破同分。这里的matched按每图完整原分数贪心匹配；前100是诊断窗口，不是另一项AP。不同模型的分数尺度不同，不能用相同0.9阈值直接判断谁更自信或更可靠。低重叠未匹配也不全部称为背景误检。",
        "",
        "## 分组与交付",
        "",
        "遮挡、视角、scale、zoom_in按图像包含属性值选图，整图全部目标保留，可重叠；另给出单/多目标与存在小框（面积/整图<0.1）、大框（≥0.5）的分组。这些是原始预测分组，不在各组单独调阈值。完整分组指标见两个analysis.json与groups.csv。",
        "",
        "辅助结果用于决定下一轮至多2—3个候选，不直接改B0默认。历史5000图已用于诊断，不能作为新独立验收；106图仍只适合接线与快速淘汰。保留1000图未使用，后续开发选优与独立确认分开。",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (root / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "model",
                "geometry",
                "variant",
                "class",
                "AP",
                "AP50",
                "AP75",
                "GT",
                "predictions",
            ]
        )
        for name, res in results.items():
            items = [("mask", res["mask_ious"]), ("box", res["box_ious"])] + [
                ("mask", v) for v in res["auxiliary"].values()
            ]
            for geometry, value in items:
                for c, m in value["per_class"].items():
                    writer.writerow(
                        [
                            name,
                            geometry,
                            value["variant"],
                            c,
                            *[
                                m[k]
                                for k in (
                                    "ap",
                                    "ap50",
                                    "ap75",
                                    "ground_truth",
                                    "predictions",
                                )
                            ],
                        ]
                    )
    with (root / "groups.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["model", "group", "images", "class", "GT", "AP", "AP50", "AP75"]
        )
        for name, res in results.items():
            for group, value in res["groups"].items():
                for c, m in value["per_class"].items():
                    writer.writerow(
                        [
                            name,
                            group,
                            value["images"],
                            c,
                            *[m[k] for k in ("ground_truth", "ap", "ap50", "ap75")],
                        ]
                    )
    (root / "comparison.json").write_text(
        json.dumps(
            {
                n: {k: v for k, v in r.items() if k != "prediction_errors"}
                for n, r in results.items()
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
