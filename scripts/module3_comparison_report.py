"""Summarize completed and budget-limited development comparisons."""

import argparse
import csv
import json
from pathlib import Path
from multimodal_ecommerce.segmentation import sha256_file


def main(root):
    summary = json.loads((root / "summary.json").read_text())
    if "fixed_comparisons" in summary:
        from module3_scale_training_report import main as fixed_report

        return fixed_report(root)
    protocol = json.loads((root / "protocol.json").read_text())
    categories = json.loads(
        Path("data/module3_segmentation_official_v2/categories.json").read_text()
    )
    baseline = summary["baseline"]
    rows = [
        dict(
            name="baseline5",
            status="completed",
            epoch=5,
            ap=baseline["ap"],
            ap50=baseline["ap50"],
        )
    ]
    for result in summary["experiments"] + (
        [summary["confirmation"]] if summary["confirmation"] else []
    ):
        best = result.get("best")
        rows.append(
            dict(
                name=result["name"],
                status=result["status"],
                epoch=best["epoch"] if best else None,
                ap=best["ap"] if best else None,
                ap50=best["ap50"] if best else None,
            )
        )
    with (root / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    text = [
        "# 模块三训练配置对照（固定开发子集）",
        "",
        "211张train、106张validation，沿用官方划分和固定清单。CPU，冻结backbone统计量；test未使用。所有成绩仅用于开发，不是完整validation或官方COCO验收。",
        "",
        "|实验|状态|最佳轮次|mask AP|AP50|",
        "|---|---|---:|---:|---:|",
    ]
    for r in rows:
        ap = f"{r['ap']*100:.2f}%" if r["ap"] is not None else "未完成"
        ap50 = f"{r['ap50']*100:.2f}%" if r["ap50"] is not None else "未完成"
        text.append(f"|{r['name']}|{r['status']}|{r['epoch'] or '-'}|{ap}|{ap50}|")
    text += [
        "",
        "最佳checkpoint按AP、AP50、较早轮次选择；候选还需AP比基线至少高1个百分点、AP50不下降。未完成实验不参与候选选择。延长训练组继承旧实验前5轮，比较时计算预算不同，不能把额外训练收益解释为等算力优势。",
        "",
        f"筛选候选：{summary['winner'] or '无'}。总耗时{summary['elapsed_seconds']:.1f}秒，预算{summary['budget_seconds']}秒。预算检查按训练更新/验证图像边界进行，保存与最终汇总存在少量收尾开销。",
        "",
    ]
    confusion = json.loads((root / "baseline_diagnostics/confusion.json").read_text())
    text += [
        "## 基线混淆诊断",
        "",
        f"类别无关、置信度排序、mask IoU≥0.5的一对一匹配：错类{confusion['wrong_class']}、漏检{confusion['missed']}、多余预测{confusion['extra_predictions']}。预测阈值沿用0.05；矩阵和Precision/Recall不替代类别相关AP，不与上一轮逐GT启发式错误计数混用。",
        "",
    ]
    matrix = confusion["matrix"]
    pairs = sorted(
        [
            (matrix[i][j], i, j)
            for i in range(1, 14)
            for j in range(1, 14)
            if i != j and matrix[i][j]
        ],
        reverse=True,
    )[:8]
    text += ["|真值|预测|数量|", "|---|---|---:|"]
    for n, i, j in pairs:
        text.append(f"|{categories[str(i)]}|{categories[str(j)]}|{n}|")
    if summary["winner"]:
        selected = next(
            r for r in summary["experiments"] if r["name"] == summary["winner"]
        )
        path = Path(selected["best"]["checkpoint"])
        report = json.loads((path.parent / "report.json").read_text())
        metrics = report["metrics"]
        before = json.loads((root / "baseline_diagnostics/metrics.json").read_text())
        text += [
            "",
            "## 候选逐类结果",
            "",
            "|类别|基线AP50|候选AP50|候选mask AP|GT实例数|",
            "|---|---:|---:|---:|---:|",
        ]
        for c in range(1, 14):
            b = before["per_class"][str(c)]
            v = metrics["per_class"][str(c)]
            text.append(
                f"|{categories[str(c)]}|{b['ap50']*100:.2f}%|{v['ap50']*100:.2f}%|{v['ap']*100:.2f}%|{v['ground_truth']}|"
            )
        (root / "selected_checkpoint.json").write_text(
            json.dumps(
                dict(
                    case=summary["winner"],
                    checkpoint=str(path),
                    sha256=sha256_file(path),
                    config=selected["config"],
                    metrics=selected["best"],
                ),
                indent=2,
            )
        )
    confirmation = summary.get("confirmation")
    if confirmation and confirmation["status"] == "completed":
        text += [
            "",
            "## 独立种子复验",
            "",
            "候选已按种子7从官方权重重新初始化，结果见表。每组只有单次运行，且缺少同种子基线对照，不把该复验表述为统计显著性或已证明多种子稳定收益。",
        ]
    else:
        text += [
            "",
            "## 独立种子复验",
            "",
            "尚未完成独立种子复验；若保存了中断checkpoint，配置、子集身份、优化器、随机状态及下一条训练索引均已保留。不得把部分轮次结果视为完整复验。",
        ]
    text += [
        "",
        "## 文件与复现",
        "",
        "- protocol.json记录预算、输入身份与配置；source/保存执行时源码与配置快照。",
        "- 各epoch目录保存checkpoint、损失、时间、进程RSS高水位、AP、confusion.json/csv/html与逐图NPZ。RSS为当前进程生命周期高水位，不是各轮独立峰值。",
        "- baseline_diagnostics/weak_visuals及selected_weak_visuals按预先指定弱类和最小image_id选图，没有按预测好坏挑选。",
        "- checkpoint/config/subset不匹配时拒绝续训；预算中断可用--resume和--resume-case在新目录恢复。",
        "- 原始数据和大型checkpoint仅本地，未同步GitHub，未租服务器。",
        "",
        "后续先检查候选的弱类变化与预算/种子复验，再决定是否扩大训练样本；本轮不直接开启全量训练。",
    ]
    (root / "progress.md").write_text("\n".join(text) + "\n")
    print("Wrote comparison.csv, progress.md and selected checkpoint manifest")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
