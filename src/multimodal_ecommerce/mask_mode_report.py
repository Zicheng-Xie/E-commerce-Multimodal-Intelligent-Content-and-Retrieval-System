"""Readable nine-metric reports, source-backed curves and cache-aware costs."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from multimodal_ecommerce.grounded_segmentation import digest, dump
from multimodal_ecommerce.segmentation import sha256_file

NAMES = {"1": "Upper garments", "2": "Lower garments", "3": "Dresses"}
COLORS = {"B0": "#2877A8", "H1": "#D77E35"}


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _plot(folder: Path, curves: dict, kind: str) -> None:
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
        else "Mask PR at IoU " + ("0.50" if kind == "pr50" else "0.75")
    )
    _text(30, 10, title + " | " + folder.parent.name + " paired development images")
    for i, candidate in enumerate(COLORS):
        _line([(935 + i * 180, 20), (960 + i * 180, 20)], COLORS[candidate], 3)
        _text(
            968 + i * 180,
            10,
            "B0 SAM+HQ" if candidate == "B0" else "H1 HQ-only",
            COLORS[candidate],
        )
    for column, category in enumerate(NAMES):
        left, top, width, height = 55 + column * 435, 85, 350, 250
        _text(left, 49, NAMES[category])
        for tick in range(6):
            y = top + height * (1 - tick / 5)
            _line([(left, y), (left + width, y)], "#E6EAF0", 1)
            _text(left - 35, y - 8, f"{tick/5:.1f}")
            x = left + width * tick / 5
            _text(
                x - 10,
                top + height + 10,
                f"{0.5 + 0.45*tick/5:.2f}" if kind == "ap_iou" else f"{tick/5:.1f}",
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
        for candidate in COLORS:
            data = curves[candidate]["mask_ious"]
            metrics = data["per_class"][category]
            if kind == "ap_iou":
                xs = [(v["iou"] - 0.5) / 0.45 for v in metrics["curves"]]
                ys = [v["ap"] for v in metrics["curves"]]
            else:
                xs = data["recall_grid"]
                ys = metrics["curves"][0 if kind == "pr50" else 5]["precision"]
            _line(
                [(left + width * x, top + height * (1 - y)) for x, y in zip(xs, ys)],
                COLORS[candidate],
                3,
            )
    _text(
        30,
        389,
        "Fixed boxes, classes and scores. Project 101-point evaluator; not full COCO or business acceptance.",
    )
    folder.mkdir(parents=True, exist_ok=True)
    canvas.save(folder / (kind + ".png"))
    (folder / (kind + ".svg")).write_text(
        "\n".join(svg) + "\n</svg>\n", encoding="utf-8"
    )


def write_report(root: Path) -> None:
    """Write reports from completed stages without changing inference results.

    Args:
        root: Experiment directory with frozen protocol and committed stage results.
    """
    if not (root / "protocol.json").exists():
        return
    state = (
        _read(root / "state.json")
        if (root / "state.json").exists()
        else dict(status="prepared", stage="prepared")
    )
    spec = _read(root / "protocol.json")
    lines = [
        "# 模块三：免训练同框轮廓对照",
        "",
        "承接：5000图基线 → 提示与打分对照 → 上装/下装退步归因 → 当前B0/HQ-only对照。",
        "",
        f"当前状态：`{state['status']}`；阶段：`{state['stage']}`。默认B0保持。本轮不训练、不租GPU、不运行SAM 3、不使用保留1000图或test、不上传GitHub。",
        "",
        "只改变`hq_token_only`，B0为SAM+HQ融合，H1为HQ-only。检测框、类别、检测分数、顺序及其他参数逐图一致；AP排序不使用原生SAM质量分。",
    ]
    for stage in ("quick", "development"):
        folder = root / stage
        if not (folder / "decision.json").exists():
            continue
        curves, decision = _read(folder / "curves.json"), _read(
            folder / "decision.json"
        )
        lines += [
            "",
            "## " + ("106图快速对照" if stage == "quick" else "新增500图开发对照"),
            "",
            "|类别|指标|B0|H1|变化（百分点）|",
            "|---|---|---:|---:|---:|",
        ]
        with (folder / "nine_metrics.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(["class", "metric", "B0", "H1", "delta"])
            for category in NAMES:
                for metric in ("ap", "ap50", "ap75"):
                    b, a = [
                        curves[c]["mask_ious"]["per_class"][category][metric]
                        for c in COLORS
                    ]
                    lines.append(
                        f"|{NAMES[category]}|{metric}|{b:.2%}|{a:.2%}|{(a-b)*100:+.4f}|"
                    )
                    writer.writerow([category, metric, b, a, a - b])
        lines += [
            "",
            f"阶段结果：`{decision['status']}`；总体AP变化{decision['mean_ap_gain']*100:+.4f}个百分点。",
            "",
            "106图只用于接线与快速淘汰：至少一项提高才进入500图。500图待确认条件为九项原始数值均严格提高且总体AP增加至少1个百分点；相等不算提高。原始AP、AP50、AP75使用同一清单，不与历史5000图直接相减。",
            "",
            f"![各IoU阈值AP]({stage}/figures/ap_iou.png)",
            "",
            f"![AP50曲线]({stage}/figures/pr50.png)",
            "",
            f"![AP75曲线]({stage}/figures/pr75.png)",
            "",
            f"[固定改善/退步案例]({stage}/cases/cases.html) · [单项冠军记录]({stage}/metric_champions.json)",
            "",
            "单项冠军仅为各指标对应方案的档案，不能拼接成一个完整模型的成绩。IoU/Dice、bbox IoU、分组和阶段错误见各候选的`*_evaluation`目录，完整box AP与mask曲线见`curves.json`。",
        ]
        for kind in ("ap_iou", "pr50", "pr75"):
            _plot(folder / "figures", curves, kind)
        for candidate in ("B0", "H1"):
            summary_path = folder / candidate / "run_summary.json"
            if summary_path.exists():
                summary = _read(summary_path)
                lines += [
                    "",
                    f"{candidate}记录计算成本：{summary['seconds_sum']:.2f}秒；进程历史峰值RSS约{summary['process_max_rss_bytes']/1024**3:.2f}GiB。此为缓存/共享条件下的成本，不是独立冷启动延迟。",
                ]
        dump(
            folder / "seal.json",
            dict(
                study_sha256=digest(spec),
                files={
                    str(p.relative_to(folder)): sha256_file(p)
                    for p in sorted(folder.rglob("*"))
                    if p.is_file() and p != folder / "seal.json"
                },
            ),
        )
        bootstrap = folder / "bootstrap.json"
        if bootstrap.exists():
            value = _read(bootstrap)
            stable = [
                k for k, v in value["intervals"].items() if v["lower_bound_positive"]
            ]
            lines += [
                "",
                f"200次配对按图bootstrap完成；九项中区间下界大于0的有{len(stable)}项。区间仅描述收益稳定性，不参与选参数；跨零不宣称收益稳定。[完整区间](development/bootstrap.json)。",
            ]
    lines += [
        "",
        "## 成本与边界",
        "",
        "106图复用既有检测，H1耗时只包含新分割与读取；500图共享DINO检测和图像编码，单独记录两种解码耗时。共享成本不能相加为两个冷启动模型的时延，也不能据此宣称模型本身提速。内存记录为进程历史峰值。",
        "",
        "新增500图按固定哈希排序，排除106图、历史5000图及保留1000图的ID和图像SHA-256，整图标注保留。其为开发清单，不是独立验收；覆盖不足时停止准备，不按预测效果换图。",
        "",
        "本轮若只有局部收益，保留记录且不替换B0；若达到九项共同提升，只登记待确认候选，1000图仍留给后续冻结确认。评分头训练及SAM 3本轮均暂缓。",
        "",
        f"冻结协议：`{spec['purpose']}`。",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
