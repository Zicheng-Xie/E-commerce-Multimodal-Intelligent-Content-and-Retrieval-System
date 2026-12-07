"""Render the precision study's measured results and calibration curves."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from module3_dress_precision_data import COUNTS, ROOT
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.dress_precision_eval import METRICS, MIN_PRECISION, MIN_RETENTION


COLORS = dict(A="#285ba7", B="#ba532b", C="#187a62", D="#87509b")
ARMS = {"A": "现有权重重新校准", "B": "难例等权重", "C": "难负例两倍权重", "D": "加入邻件关系"}
ROLES = {"formal": "原 5,000 张", "reviewed": "上一轮 1,000 张", "image_confirmation": "新 2,000 张图级确认",
         "group_confirmation": "341 张未曝光商品组"}
CHECKS = {"protected_exact": "原生、双核验与上下装结果保护",
          "supplement_precision": "全部补报精度达到 80%", "existing_dress_retention": "正确补报保留率达到 90%",
          "dress_metrics_retained": "连衣裙三项指标持平或提高", "dress_metric_improved": "连衣裙至少一项指标提高"}
RELATION = {"candidate_passed": "主对照已有通过方案，未开展关系特征对照。",
            "insufficient_hard_groups": "至少一类难例不足 32 组，只有阈值对照。",
            "no_dominant_unmatched_upper_lower": "最佳诊断结果没有达到真实上下装错类占比的触发条件。"}


def _percent(value):
    return "—" if value is None else f"{value:.2%}"


def _delta(value):
    return "—" if value is None else f"{value:+.2f}"


def _triple(values, fmt):
    return "／".join(fmt(values.get(metric)) for metric in METRICS)


def _recovery(result, prefix=""):
    return f"{result[prefix + 'correct']}／{result[prefix + 'predicted']}"


def _interval(entry, fmt):
    bounds = entry["interval"]
    return "—" if bounds is None else " 至 ".join(map(fmt, bounds))


def _calibration_curve(path, calibration):
    image = Image.new("RGB", (1180, 460), "#ffffff")
    draw = ImageDraw.Draw(image)
    title, label, tick = (ImageFont.load_default(size=size) for size in (26, 19, 14))
    ink, muted, grid, gate = "#1f2a37", "#505e70", "#dce3ec", "#657387"
    draw.text((46, 30), "Dress supplement calibration", font=title, fill=ink)
    for i, name in enumerate(calibration):
        x = 765 + 88 * i
        draw.line((x, 44, x + 28, 44), width=3, fill=COLORS[name])
        draw.text((x + 35, 36), name, font=tick, fill=ink)
    for left, caption, key, target in (
        (80, "Total supplement precision", "precision", MIN_PRECISION),
        (660, "Correct hard supplements retained", "retention", MIN_RETENTION),
    ):
        top, width, height = 127, 452, 231
        bottom = top + height

        def point(threshold, ratio):
            return left + width * (threshold - 0.30) / .65, bottom - height * ratio

        draw.text((left, 91), caption, font=label, fill=ink)
        for pct in (0, .2, .4, .6, .8, 1.):
            _, y = point(.30, pct)
            draw.line((left, y, left + width, y), fill=grid)
            draw.text((left - 10, y), f"{pct:.0%}", font=tick, fill=muted, anchor="rm")
        for threshold in (.30, .40, .50, .60, .70, .80, .90, .95):
            x, _ = point(threshold, 0.)
            draw.line((x, bottom, x, bottom + 6), fill=muted)
            draw.text((x, bottom + 13), f"{threshold:.2f}", font=tick, fill=muted, anchor="mt")
        _, y = point(.30, target)
        for x in range(left, left + width, 10):
            draw.line((x, y, min(x + 5, left + width), y), fill=gate, width=2)
        draw.text((left + width + 8, y), f"{target:.0%}", font=tick, fill=gate, anchor="lm")
        for name, arm in calibration.items():
            color = COLORS[name]
            points = [point(sample["threshold"], sample[key]) for sample in arm["grid"]]
            if len(points) > 1:
                draw.line(points, fill=color, width=3, joint="curve")
            x, y = point(arm["selected"]["threshold"], arm["selected"][key])
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="white", outline=color, width=3)
    draw.text((46, 424), "X axis: acceptance threshold   |   Circles: selected points   |   Dashed lines: planned gates",
              font=tick, fill=muted)
    image.save(path, format="PNG")


def _details(lines, cohort, result):
    lines.extend([f"### {cohort}", "",
                  "| 类别 | 现行 AP／AP50／AP75 | 候选 AP／AP50／AP75 |",
                  "| --- | ---: | ---: |"])
    for label, category in (("上装", "1"), ("下装", "2"), ("连衣裙", "3")):
        lines.append(f"| {label} | {_triple(result['baseline'][category], _percent)} | {_triple(result['candidate'][category], _percent)} |")
    failed = "、".join(CHECKS.get(name, name) for name, value in result["checks"].items() if not value)
    lines.extend(["", f"未通过的项目为{failed}。" if failed else "此处列出的检查均通过。", ""])
    histogram = result.get("residual", {}).get("counts", {})
    if histogram:
        lines.extend([f"剩余错误里，已具备达标整件轮廓但错类 {histogram.get('whole_wrong_category', 0)} 件，"
                      f"有覆盖框但掩码不达标 {histogram.get('box_mask_low', 0)} 件，缺少覆盖框 {histogram.get('no_box', 0)} 件。", ""])


def write_report(root=ROOT):
    root = Path(root)
    training, calibration, development, decision = (
        read(root / f"{name}.json") for name in ("training", "calibration", "development", "decision")
    )
    results = {role: read(root / f"{role}_evaluation.json") for role in ROLES
               if (root / f"{role}_evaluation.json").exists()}
    winner, diagnostic = decision["winner"], decision["diagnostic"]
    if winner is None:
        stage = f"开发验收没有通过方案，止于原 500 张。{diagnostic} 是诊断对照。两批历史回归及两层新样本确认未进入执行阶段。"
    elif all(role in results for role in ROLES):
        passed = all(results[role]["passed"] for role in ("formal", "reviewed", "image_confirmation"))
        stage = f"方案 {winner} 已完成历史回归及两层确认，图片层面验收{'通过' if passed else '未通过'}。341 张商品组检查单独报告。"
    elif all(role in results for role in ("formal", "reviewed")) and not all(results[role]["passed"] for role in ("formal", "reviewed")):
        stage = f"方案 {winner} 通过开发验收，两批历史回归未全部过线，后续确认保持冻结。"
    else:
        stage = f"方案 {winner} 已冻结，以下列出已经有评测收据的批次。"
    images = training["images_mined"]
    groups = training["groups"]
    lines = ["# 连衣裙难例精度实验", "", stage, "",
             "基线为当前已采用的难例加权补报。各方案共用冻结的模型候选，双核验已有结果保留。"
             "候选及结果供评审，现行主线配置保持采用状态。", "",
             "## 难例与阈值", "",
             f"在官方 train 首批及扩展批共实际提取 {images:,} 张，挖出 {groups['positive']} 个低分真裙组和 "
             f"{groups['negative']} 个明确误报上下装组。" + RELATION.get(training["relation"], "额外运行一组邻件关系对照。"),
             "", "| 方案 | 校准阈值 | 校准总精度 | 校准保留率 | 校准判定 |", "| --- | ---: | ---: | ---: | --- |"]
    for arm, evaluation in calibration.items():
        selected = evaluation["selected"]
        lines.append(f"| {arm} {ARMS[arm]} | {selected['threshold']:.2f} | {_percent(selected['precision'])} | "
                     f"{_percent(selected['retention'])} | {'通过' if selected['eligible'] else '仅作诊断'} |")
    if calibration:
        _calibration_curve(root / "calibration.png", calibration)
        lines += ["", "![按准入阈值变化的校准总精度与旧真裙保留率曲线](calibration.png)"]
    lines += ["", "[训练明细](training.json) · [校准网格](calibration.json) · [冻结判定](decision.json)", "",
              "## 原 500 张开发图", "",
              "下表的 AP 变化依次对应连衣裙 AP、AP50、AP75，单位为百分点。补报计数按明确匹配的不同目标计算。", "",
              "| 方案 | 连衣裙 AP 变化 | 总精度 | 原正确难例保留 | 候选正确／全部补报 | 移除原误报 | 开发和校准均通过 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for arm, result in development.items():
        lines.append(f"| {arm} | {_triple(result['delta_pp'], _delta)} | {_percent(result['precision'])} | {_percent(result['retention'])} | "
                     f"{_recovery(result)} | {result['removed_false']} | {'是' if result['passed'] and result['calibration_eligible'] else '否'} |")
    lines += ["", "[开发逐候选明细](development.json)", ""]
    if winner or diagnostic:
        name = winner or diagnostic
        _details(lines, f"开发{'胜出' if winner else '诊断'}方案 {name}", development[name])
    if results:
        lines += ["## 同图回归与确认", "",
                  "| 数据 | 当前正确／全部补报 | 候选正确／全部补报 | 候选总精度 | 保留率 | 新增正确／误报 | 误删真裙 | 移除原误报 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for role, result in results.items():
            lines.append(f"| {ROLES[role]} | {_recovery(result, 'baseline_')} | {_recovery(result)} | {_percent(result['precision'])} | "
                         f"{_percent(result['retention'])} | {result['added_correct']}／{result['added_false']} | "
                         f"{result['hard_correct_lost']} | {result['removed_false']} |")
        lines.append("")
        for role, result in results.items():
            _details(lines, ROLES[role], result)
            lines += [f"[逐候选评测]({role}_evaluation.json)", ""]
        if "group_confirmation" in results:
            intervals = results["group_confirmation"]["paired_group_intervals"]
            deltas = intervals["delta_pp"]
            lines += [f"商品组确认覆盖 {intervals['groups']} 组，其中 {intervals['affected_groups']} 组的补报结果改变。"
                      f"按组配对重采样 {intervals['repetitions']} 次，连衣裙 AP／AP50／AP75 变化的 95% 描述区间依次为 "
                      f"{'／'.join(_interval(deltas[m], _delta) for m in METRICS)} 个百分点。"
                      f"总补报精度区间 {_interval(intervals['precision'], _percent)}，旧真裙保留率区间 "
                      f"{_interval(intervals['retention'], _percent)}。该组单列跨商品风险。", ""]
    case_index = root / "cases" / "index.json"
    if case_index.exists():
        gallery = read(case_index)
        names = dict(removed_false="已拦下误报", found_dress="新找回真裙", lost_dress="移除的达标补报", unmatched_dress="剩余未匹配补报")
        lines += ["## 错例与找回案例", "", "[逐例决策与图像索引](cases/index.json)", ""]
        for group, entries in gallery["groups"].items():
            if entries:
                links = " · ".join(f"[{e['image_id']}]({e['file']})" for e in entries)
                lines += [f"- {names[group]}　{links}"]
        lines.append("")
    lines += ["## 运行证据", ""]
    capture = root / f"mining_{images}.json"
    if capture.exists():
        recorded = read(capture)
        lines.append(f"- 累计 {recorded['images']:,} 张挖样图具有真实 GroundingDINO 调用收据。 [挖样收据]({capture.name})")
    for role in ("image_confirmation", "group_confirmation"):
        capture = root / f"{role}_capture.json"
        if capture.exists():
            recorded = read(capture)
            lines.append(f"- {ROLES[role]}完成 {recorded['images']:,}／{COUNTS[role]:,} 张真实推理，"
                         f"本次补齐采集耗时 {recorded['run_wall_seconds'] / 60:.1f} 分钟。 [运行收据]({capture.name})")
    lines += ["", "官方 test 保持隔离。 [冻结清单](subsets/manifest.json)", ""]
    path = root / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
