"""Readable scoring diagnostics, fixed case figures and cache-aware receipts."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from multimodal_ecommerce.grounded_segmentation import (
    dump,
    gt_arrays,
    iter_rows,
    load_prediction,
    mapped_row,
)


def _read(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _draw(row: dict, predictions: list, output: Path) -> None:
    labels, masks, boxes = gt_arrays(mapped_row(row))
    with Image.open(row["image_path"]) as im:
        base = im.convert("RGB")
    panels = [("Image", [], [], [], []), ("GT", masks, boxes, labels, [])] + [
        (title, p["masks"], p["boxes"], p["labels"], p["scores"])
        for title, p in predictions
    ]
    canvas = Image.new("RGB", (1440, 650), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=13)
    colors = {1: (55, 120, 190), 2: (40, 153, 120), 3: (163, 97, 174)}
    names = {1: "upper", 2: "lower", 3: "dress"}
    for i, (title, ms, bs, cs, ss) in enumerate(panels):
        image = base.copy()
        for m, c in zip(ms, cs):
            image.paste(
                Image.new("RGB", base.size, colors[int(c)]),
                mask=Image.fromarray(m.astype("uint8") * 85),
            )
        resized = ImageOps.contain(image, (340, 390))
        x, y = i * 360 + 10, 35
        canvas.paste(resized, (x, y))
        draw.text((x, 10), title, fill="black", font=font)
        for j, (b, c) in enumerate(zip(bs, cs)):
            rect = [
                x + b[0] * resized.width / base.width,
                y + b[1] * resized.height / base.height,
                x + b[2] * resized.width / base.width,
                y + b[3] * resized.height / base.height,
            ]
            color = colors[int(c)]
            draw.rectangle(rect, outline=color, width=2)
            # Only indices touch image boxes; category/score legends never collide.
            draw.text(
                (rect[0] + 2, rect[1] + 2),
                str(j),
                fill=color,
                font=font,
                stroke_width=1,
                stroke_fill="white",
            )
            label = f"{j}: {names[int(c)]}"
            if len(ss):
                label += f" {float(ss[j]):.3f}"
            draw.text(
                (x + (j % 2) * 165, 445 + (j // 2) * 15), label, fill=color, font=font
            )
    draw.text(
        (10, 620),
        row["image_id"] + " | same official GT; blue=upper, green=lower, purple=dress",
        fill="black",
        font=font,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def build_cases(root: Path) -> None:
    """Render deterministic improvements and regressions after complete evaluation.

    Args:
        root: Current scoring artifact directory.
    """
    spec = _read(root / "protocol.json")
    cfg = spec["config"]
    rows = {r["image_id"]: r for r in iter_rows(root / "subsets/development.jsonl")}
    selected = _read(cfg["historical_cases"])
    baseline = {
        r["image_id"]: r
        for r in _read(root / "development/B0_evaluation/stage_events.json")
    }
    for candidate in ("S0", "S2"):
        events = _read(
            root / "development" / (candidate + "_evaluation") / "stage_events.json"
        )
        selection = {k: [r["image_id"] for r in v] for k, v in selected.items()}
        selection.update(coverage_improved=[], coverage_regressed=[])
        for event in sorted(events, key=lambda r: r["image_id"]):
            old = sum(
                r["reason"] == "covered" for r in baseline[event["image_id"]]["targets"]
            )
            new = sum(r["reason"] == "covered" for r in event["targets"])
            key = (
                "coverage_improved"
                if new > old
                else "coverage_regressed" if new < old else None
            )
            if key and len(selection[key]) < 6:
                selection[key].append(event["image_id"])
        folder = root / "cases" / candidate
        for image_id in sorted({j for ids in selection.values() for j in ids}):
            stem = image_id.replace("/", "_") + ".npz"
            b0 = load_prediction(Path(cfg["references"]["B0"]) / "predictions" / stem)
            new = load_prediction(
                root / "development" / candidate / "predictions" / stem
            )
            _draw(
                rows[image_id],
                [("B0 max-token", b0), (candidate + " span-normalized", new)],
                folder / (stem[:-4] + ".png"),
            )
        dump(folder / "selection.json", selection)
        lines = [
            '<!doctype html><meta charset="utf-8"><title>Scoring cases</title>',
            "<h1>"
            + candidate
            + "</h1><p>Fixed case IDs; includes improvements and regressions. Extra predictions are not all background errors.</p>",
        ]
        for reason, ids in selection.items():
            lines.append("<h2>" + html.escape(reason) + "</h2>")
            for image_id in ids:
                lines.append(
                    "<p>"
                    + image_id
                    + '</p><img style="max-width:100%" src="'
                    + image_id.replace("/", "_")
                    + '.png">'
                )
        (folder / "cases.html").write_text("\n".join(lines), encoding="utf-8")
    # A compact, shared-ID fixed-pool plate shows changed semantics without new masks.
    for family in ("B0", "B2"):
        fixed = _read(root / "fixed" / (family + ".json"))
        changed = [
            r
            for r in fixed["records"]
            if r["max_token"]["classes"] != r["span_normalized"]["classes"]
        ][:6]
        for event in changed:
            image_id = event["image_id"]
            stem = image_id.replace("/", "_") + ".npz"
            original = load_prediction(
                Path(cfg["references"][family]) / "predictions" / stem
            )
            new = dict(
                original,
                labels=np.array(event["span_normalized"]["classes"], dtype=np.int64),
            )
            _draw(
                rows[image_id],
                [
                    (family + " fixed/max", original),
                    (family + " fixed/normalized", new),
                ],
                root / "fixed/visuals" / (family + "_" + stem[:-4] + ".png"),
            )


def write_report(root: Path) -> None:
    """Write observed metrics and explain which decision remains deferred.

    Args:
        root: Current scoring artifact directory.
    """
    if not (root / "protocol.json").exists():
        return
    state = (
        _read(root / "state.json")
        if (root / "state.json").exists()
        else {"status": "prepared", "stage": "prepared"}
    )
    lines = [
        "# 模块三：类别打分核查与SAM 3接入准备",
        "",
        "统一主线：预训练分割基线 → 提示词对照 → 类别打分核查（本轮）→ SAM 3统一对照 → 保留1000图确认 → 服饰适配与二级识别。",
        "",
        "当前状态：`"
        + state["status"]
        + "`；阶段：`"
        + state["stage"]
        + "`。本轮只使用固定106张开发图，默认B0保持；没有训练、test推理、1000图推理、SAM 3实测或GitHub上传。",
        "",
        "## 完整链路：与B0比较",
        "",
        "|方案|提示|打分|AP|AP50|框覆盖率|mask IoU|Dice|预测数|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    rows: list[dict[str, Any]] = []
    for name, family, policy in [
        ("B0", "B0", "max_token"),
        ("B2", "B2", "max_token"),
        ("S0", "B0", "span_normalized"),
        ("S2", "B2", "span_normalized"),
    ]:
        folder = root / "development" / (name + "_evaluation")
        if not (folder / "seal.json").exists():
            continue
        m, d = _read(folder / "metrics.json"), _read(folder / "diagnostics.json")
        lines.append(
            f"|{name}|{family}|{policy}|{m['mask_map']:.2%}|{m['mask_ap50']:.2%}|{m['box_recall_50']:.2%}|{m['mean_mask_iou']:.4f}|{m['mean_dice']:.4f}|{sum(d['prediction_numbers'].values())}|"
        )
        rows.append(
            dict(candidate=name, family=family, policy=policy, metrics=m, diagnostics=d)
        )
    lines += [
        "",
        "这里使用项目内类感知101点AP，不是完整COCO协议。S0/S2均以B0为升级参照；S2相对B2恢复不自动代表超过B0。相同0.25阈值不代表两种分数下相同召回操作点，阈值校准不在本轮混做。",
        "",
        "## 固定候选诊断：只改类别，不重筛框",
        "",
        "|提示|规则|匹配框数|其中错类|匹配框分类正确率|未匹配GT|额外预测|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for family in ("B0", "B2"):
        path = root / "fixed" / (family + ".json")
        if not path.exists():
            continue
        fixed = _read(path)
        for policy, m in fixed["metrics"].items():
            accuracy = (
                f"{m['matched_class_accuracy']:.2%}"
                if m["matched_class_accuracy"] is not None
                else "不适用"
            )
            lines.append(
                f"|{family}|{policy}|{m['matched_boxes']}|{m['wrong_class']}|{accuracy}|{m['missed']}|{m['extra_predictions']}|"
            )
    lines += [
        "",
        "每套提示内部固定原框、原mask及原分数排序，类别无关框IoU≥0.5一对一匹配；只改变预测类别。未匹配项单列，不把额外预测全部判为背景。此结果不是完整链路AP。",
        "",
        "## 开发筛选与结论",
        "",
    ]
    decision = root / "development_decision.json"
    if decision.exists():
        value = _read(decision)
        lines += [
            "开发候选：`"
            + str(value["winner"])
            + "`；默认仍为B0。新增1000图留到SAM 3对照后统一选优使用。",
            "",
        ]
        for name, gate in value["gates"].items():
            lines.append(
                f"- {name}：AP变化{gate['ap_gain']*100:+.4f}个百分点，AP50变化{gate['ap50_gain']*100:+.4f}个百分点；"
                + (
                    "通过开发筛选。"
                    if gate["passed"]
                    else "未通过：" + ", ".join(gate["reasons"]) + "。"
                )
            )
    else:
        lines.append("完整结果尚未生成，不提前报告收益或选优。")
    lines += [
        "",
        "筛选线保持AP至少提高1个百分点、AP50不下降、各大类AP/AP50下降不超过2个百分点。通过仅表示开发候选，不是业务验收。固定候选诊断与完整链路分别解释；不能因改变聚合就预先认定修复了全部错类。",
        "",
        "## 计算成本与缓存复用",
        "",
    ]
    for family in ("B0", "B2"):
        path = root / "raw" / family / "summary.json"
        if path.exists():
            lines.append(
                f"- {family}原始检测前向：{_read(path)['detection_seconds']:.2f}秒；保存全部900个查询。"
            )
    for name in ("S0", "S2"):
        folder = root / "development" / name
        if not (folder / "run_summary.json").exists():
            continue
        receipts = [_read(p) for p in (folder / "predictions").glob("*.json")]
        reused = sum(r["timing"].get("mask_reused_count", 0) for r in receipts)
        new = sum(r["timing"].get("new_mask_count", 0) for r in receipts)
        t = _read(folder / "run_summary.json")
        lines.append(
            f"- {name}缓存回放与必要分割：{t['seconds_sum']:.2f}秒；复用{reused}个mask，新算{new}个；进程历史峰值RSS {t['process_max_rss_bytes']/1024**3:.2f}GiB。"
        )
    lines += [
        "",
        "以上是实际检测缓存生成和回放成本，不等于冷启动全链路延迟；不能用复用mask后的耗时宣称模型本身提速。",
        "",
        "## SAM 3准备与下一步",
        "",
        "仅准备短概念逐次提示的图像适配器、统一实例输出和环境探测；未安装SAM 3、未下载权重、未实际推理。缺少CUDA/权重必须报告not_ready，接口单测不是模型验证。",
        "",
        "本轮若分类改善但AP未达到门槛，下一轮单独研究分数阈值与候选冲突；不在本轮追加网格搜索。后续有GPU与权重后，在相同106图加入SAM 3，固定一个胜出方案，再使用保留1000图。服饰领域微调及二级识别另行设计。",
        "",
        "论文索引见项目的Module Three参考论文目录；原PDF保留，官方参考源码按提交与哈希固定在references目录。",
        "",
        "案例：[S0](cases/S0/cases.html) · [S2](cases/S2/cases.html)；逐类与分组指标见各*_evaluation目录。",
    ]
    tests = root / "test_receipt.json"
    if tests.exists():
        lines += ["", f"相关回归：{_read(tests)['tests']}项通过。"]
    (root / "progress.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    dump(root / "comparison.json", rows)
    with (root / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "candidate",
                "prompt",
                "policy",
                "mask_ap",
                "ap50",
                "box_recall50",
                "mask_iou",
                "dice",
                "predictions",
            ]
        )
        for row in rows:
            m, d = row["metrics"], row["diagnostics"]
            writer.writerow(
                [
                    row["candidate"],
                    row["family"],
                    row["policy"],
                    m["mask_map"],
                    m["mask_ap50"],
                    m["box_recall_50"],
                    m["mean_mask_iou"],
                    m["mean_dice"],
                    sum(d["prediction_numbers"].values()),
                ]
            )
