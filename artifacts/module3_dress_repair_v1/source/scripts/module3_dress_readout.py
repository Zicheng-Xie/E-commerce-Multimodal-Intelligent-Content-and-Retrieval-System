"""Build the final Chinese readout from completed results, without any inference."""

from __future__ import annotations

import argparse
import csv
import math
import re
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from multimodal_ecommerce.dress_inference import read, verify
from multimodal_ecommerce.dress_reporting import replace_block, report
from multimodal_ecommerce.grounded_segmentation import dump
from multimodal_ecommerce.segmentation import sha256_file


def main(root):
    spec = verify(root)
    formal = root / "evaluation/formal"
    receipt = read(formal / "run_receipt.json")
    adoption = read(root / "adoption.json")
    if receipt["status"] != "completed" or receipt["images"] != 5000:
        raise ValueError("The complete 5000 images must finish before final readout")
    metrics = read(formal / "metrics.json")
    decision = read(root / "decision.json")
    summary = read(formal / "dress_summary.json")
    date = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
    forward_counts = {}
    wall = {}
    for split, expected in spec["config"]["counts"].items():
        records = [read(p) for p in (root / "fresh" / split).glob("*.json")]
        if len(records) != expected:
            raise ValueError("Incomplete fresh forward records")
        for r in records:
            if r["calls"]["dino"] != 1 or r["calls"]["sam_encode"] != int(
                r["instances"] > 0
            ):
                raise ValueError("A fresh receipt does not prove native forwards")
            if r["calls"]["sam_decode"] != math.ceil(r["instances"] / 4):
                raise ValueError("Native decoder batch count differs")
        forward_counts[split] = dict(
            images=len(records),
            dino=sum(r["calls"]["dino"] for r in records),
            sam_encode=sum(r["calls"]["sam_encode"] for r in records),
            sam_decode=sum(r["calls"]["sam_decode"] for r in records),
            empty_detections=sum(r["instances"] == 0 for r in records),
        )
        wall[split] = dict(
            first_start_unix=min(
                r["created_unix"] - r["wall_seconds"] for r in records
            ),
            last_commit_unix=max(r["created_unix"] for r in records),
            process_seconds_sum=sum(r["wall_seconds"] for r in records),
        )
    qa_forwards = read(root / "runtime_smoke.json")["additional_qa_forwards"]
    if (root / "public_runtime_check.json").exists():
        qa_forwards += read(root / "public_runtime_check.json")["actual_extra_forwards"]
    dump(
        root / "forward_integrity.json",
        dict(
            status="passed",
            unique_images=6012,
            counts=forward_counts,
            qa_forwards=qa_forwards,
            successful_committed_forwards_only=True,
        ),
    )
    dump(
        root / "execution_timing.json",
        dict(
            observed_intervals=wall,
            elapsed_since_prepare_seconds=time.time() - spec["created_unix"],
            note="Intervals include startup gaps between shards; process sums are not parallel wall time",
        ),
    )
    with (formal / "group_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["scheme", "group", "category", "GT", "predictions", "AP", "AP50", "AP75"]
        )
        for scheme, groups in read(formal / "groups.json").items():
            for group, values in groups.items():
                for c, v in values["per_class"].items():
                    writer.writerow(
                        [
                            scheme,
                            group,
                            c,
                            v["ground_truth"],
                            v["predictions"],
                            v["ap"],
                            v["ap50"],
                            v["ap75"],
                        ]
                    )
    report(root)
    a, b = metrics["baseline"]["per_class"]["3"], metrics["candidate"]["per_class"]["3"]
    counts = summary["baseline"]["counts"]
    lines = [
        "## 实测解读与剩余问题",
        "",
        f"本轮完整重新运行6012张独立图片，收尾另加{qa_forwards}次单图/批量接入QA。5000图上连衣裙AP由{a['ap']*100:.4f}%变为{b['ap']*100:.4f}%，AP50由{a['ap50']*100:.4f}%变为{b['ap50']*100:.4f}%。",
        "D1只改变排序分数，不修改框、轮廓或类别。评分提升不能表述为找回漏检、修复边界或消除跨类冲突。",
        "",
        f"原版{summary['baseline']['gt']}个连衣裙GT中，{counts.get('no_correct_mask50', 0)}个缺少同类mask IoU≥0.5候选，其中{counts.get('whole_wrong_without_correct', 0)}个已有整件轮廓达标但类别错误的候选。",
        f"几何规则筛查出{counts.get('split_geometric_candidate', 0)}个疑似分件事件，其中{counts.get('split_without_correct_geometric', 0)}个同时缺少正确整件候选。事件可重叠，这是覆盖诊断，不是一对一AP漏检计数。",
        "视觉核查单独记录于案例目录，限定在已查看图片，不把几何筛查自动写为人工确认，也不改原始标注。正常叠穿可能同时存在上装与连衣裙，不能直接拼接或跨类强删。",
        "",
        "### 开发集候选为何这样选择",
        "",
        "|方案（种子42）|总体AP|连衣裙AP|连衣裙AP50|开发门槛|",
        "|---|---:|---:|---:|---|",
    ]
    for name, v in decision["candidates"].items():
        c = v["per_class"]["3"]
        lines.append(
            f"|{name}|{100*v['mean_ap']:.4f}%|{100*c['ap']:.4f}%|{100*c['ap50']:.4f}%|{decision['details'][name]['gate']['passed']}|"
        )
    lines += [
        "",
        "0.8纠正阈值出现上下装退步；0.9较保守，但开发集连衣裙AP仍略低于线性评分。按预先确定的AP、AP50、总体AP与复杂度规则选择，不使用5000图换候选。",
        "D2逐实例改类与复现核查见[候选审计](development_candidate_audit.json)；训练损失见[训练记录](training_metrics.csv)。",
        "",
        "### 案例与分组表",
        "",
        "[500图固定错误案例](evaluation/development/cases/index.html) · [5000图固定错误案例](evaluation/formal/cases/index.html) · [5000图属性分组CSV](evaluation/formal/group_metrics.csv)",
        "[500图全局排序改善与退步](evaluation/development/ranking_cases/index.html) · [5000图全局排序改善与退步](evaluation/formal/ranking_cases/index.html)",
        "",
        "排名改善与单图AP不同；案例中每个实例仍是同一轮真实大模型输出，不以GT辅助预测。历史5000图属于已曝光诊断集，结果不代表独立未见确认或全部官方validation。",
        "无检测框的图片保留空预测，并如实记录SAM编码与解码为0；不能伪造调用数。完整计数见[前向核验](forward_integrity.json)。",
    ]
    for split, label in [("development", "开发集"), ("formal", "5000图")]:
        review_path = root / "evaluation" / split / "visual_review.json"
        if review_path.exists():
            review = read(review_path)
            lines += [
                "",
                f"### {label}固定案例视觉核查",
                "",
                "以下为辅助视觉分析，不是独立人工重新标注，仅描述已查看图片，不推广到整个数据集。",
                "",
                "|图像ID|观察与不确定性|",
                "|---|---|",
            ]
            for item in review["records"]:
                lines.append(f"|{item['image_id']}|{item['note']}|")
            lines += ["", review["summary"]]
    replace_block(root / "report.md", "dress-final-interpretation", "\n".join(lines))
    status = [
        "## 本轮完整结果",
        "",
        adoption["conclusion"],
        "",
        "|类别|原AP|候选AP|原AP50|候选AP50|原AP75|候选AP75|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for c, name in [("1", "上装"), ("2", "下装"), ("3", "连衣裙")]:
        x, y = metrics["baseline"]["per_class"][c], metrics["candidate"]["per_class"][c]
        values = [x["ap"], y["ap"], x["ap50"], y["ap50"], x["ap75"], y["ap75"]]
        status.append(
            "|" + name + "|" + "|".join(f"{v*100:.2f}%" for v in values) + "|"
        )
    status += [
        "",
        f"同图总体AP：{metrics['baseline']['mean_ap']*100:.4f}% → {metrics['candidate']['mean_ap']*100:.4f}%。6012张真实推理、全部前向收据与恢复检查已完成。",
        "",
        "候选保留全部框、mask及类别，主要改善连衣裙排序；整件错类与候选冲突仍需后续处理。鞋包帽本轮完成预研，尚未开始识别评测。",
        "",
        "[完整报告](../artifacts/module3_dress_repair_v1/report.md) · [实现与复现](module3_dress_repair.md)",
    ]
    replace_block(
        "docs/module3_status.md", "module3-dress-full-results", "\n".join(status)
    )
    for name in ("module3_status.md", "module3_architecture.md", "module3_mainline.md"):
        path = Path("docs") / name
        text = path.read_text(encoding="utf-8")
        text = text.replace("更新：2026-11-27", "更新：" + date, 1)
        path.write_text(text, encoding="utf-8")
    if adoption["adopted"]:
        mainline = Path("docs/module3_mainline.md")
        text = mainline.read_text(encoding="utf-8")
        text = re.sub(
            r"^更新：[^\n]*",
            f"更新：{date}。本轮完成原512／500／5000图真实推理，D1线性评分通过开发与完整回归并成为默认；保留1000图与test未运行。",
            text,
            count=1,
            flags=re.MULTILINE,
        )
        text = re.sub(
            r"^以下为父版本历史说明；[^\n]*",
            "当前默认读取`configs/module3_selected_v3.json`，执行GroundingDINO＋原生HQ-only＋上装/下装MLP16＋连衣裙线性评分。三类均以原检测分数与学习概率各占一半；D2类别纠正未启用，全部框、mask、类别和实例集合保持不变。",
            text,
            count=1,
            flags=re.MULTILINE,
        )
        text = text.replace(
            "默认输出到`artifacts/module3_selected_v2/predictions/`",
            "默认输出到`artifacts/module3_selected_v3/predictions/`",
        )
        text = text.replace(
            "|同一5000图|历史B0|同图H1原评分|当前主线|",
            "|同一5000图|历史B0|同图H1原评分|父版本H1_AP50|",
        )
        text = text.replace("## 采用依据与边界", "## 父版本H1_AP50采用依据与边界")
        text = text.replace(
            "当前采用依据为用户明确合并，不是自动筛选或独立确认通过。",
            "该父版本采用依据为用户明确合并，不是自动筛选或独立确认通过。",
        )
        mainline.write_text(text, encoding="utf-8")
        status_path = Path("docs/module3_status.md")
        text = status_path.read_text(encoding="utf-8")
        text = text.replace("|当前主线H1_AP50|", "|父版本H1_AP50|")
        text = text.replace(
            "当前采用H1_AP50，父版本H1与B0作为历史参照保留。",
            "当前采用H1_AP50_DRESS_D1_linear，H1_AP50、H1与B0作为历史参照保留。",
        )
        text = text.replace(
            "历史B0、旧模型和当前H1_AP50均完成相同5000张官方validation图",
            "历史B0、旧模型、父版本H1_AP50及本轮D1均完成相同5000张官方validation图",
        )
        text = (
            text.replace(
                "## 前序开发依据与历史步骤\n",
                "## 前序开发依据与历史步骤\n\n以下保留各阶段当时的状态与判定；其中的‘当前’指该历史阶段，最新默认版本以本页顶部为准。\n",
                1,
            )
            if "其中的‘当前’指该历史阶段" not in text
            else text
        )
        text = text.replace(
            "## 正式报告发布", "## 历史Word报告发布（H1_AP50，保留原版）"
        )
        text = text.replace(
            "当前主线的[模块三阶段汇报Word]", "上一阶段发布的[模块三阶段汇报Word]"
        )
        text = text.replace(
            "最新5000图数值取自H1_AP50结果，五页均已渲染检查。",
            "该历史Word数值取自H1_AP50，五页均已渲染检查；本轮D1的新结果见本页顶部与实验报告，未改写旧Word/PDF。",
        )
        status_path.write_text(text, encoding="utf-8")
        architecture = Path("docs/module3_architecture.md")
        text = architecture.read_text(encoding="utf-8")
        intro = f"更新：{date}。当前默认为schema v3的HQ-only＋上装/下装MLP16＋连衣裙线性评分，配置`configs/module3_selected_v3.json`。D2纠错未启用；框、mask、类别与候选集合保持原样。完整6012图真实推理与500/5000图条件检查已完成，详见[当前结果](module3_status.md)。"
        architecture.write_text(
            re.sub(r"^更新：[^\n]*", intro, text, count=1, flags=re.MULTILINE),
            encoding="utf-8",
        )
        graph = """### 当前默认推理：三类评分、连衣裙线性适配

```mermaid
flowchart LR
    I[原图像素] --> D[GroundingDINO真实检测]
    D --> B[固定阈值 同类NMS 最多20候选]
    I --> H[官方HQ-SAM图像编码]
    B --> M[HQ-only单mask解码]
    H --> M
    M --> F[36维图像与区域特征]
    B --> F
    I --> F
    F --> U[上装MLP16]
    F --> L[下装MLP16]
    F --> R[连衣裙线性头]
    U --> S[原检测分数与学习概率各占一半]
    L --> S
    R --> S
    M --> O[三类结果 框 mask 分数 来源收据]
    S --> O
    O --> E[独立评测与错误诊断]
    GT[GT仅供训练和评测] --> E
    X[D2类别纠正：实验保留 默认关闭]
    style X fill:#f1f3f5,stroke:#b7bec6,color:#666
```
"""
        replace_block(architecture, "dress-current-default-graph", graph)
        text = architecture.read_text(encoding="utf-8")
        opening = "<!-- dress-current-default-graph:begin -->"
        closing = "<!-- dress-current-default-graph:end -->"
        before, rest = text.split(opening, 1)
        content, after = rest.split(closing, 1)
        block = opening + content + closing
        text = before + after
        text = text.replace("## 总体架构\n", "## 总体架构\n\n" + block + "\n", 1)
        architecture.write_text(text, encoding="utf-8")
    for filename in [
        Path("docs/module3_status.md"),
        Path("docs/module3_architecture.md"),
        Path("docs/module3_mainline.md"),
        root / "report.md",
    ]:
        content = filename.read_text(encoding="utf-8")
        filename.write_text(re.sub(r"\n{3,}", "\n\n", content), encoding="utf-8")
    dump(
        root / "readout_receipt.json",
        dict(
            status="completed",
            source_sha256=sha256_file(Path(__file__)),
            decision_sha256=sha256_file(root / "decision.json"),
            report_sha256=sha256_file(root / "report.md"),
            default_adopted=adoption["adopted"],
            test_used=False,
            github_uploaded=False,
        ),
    )
    print("Final readout completed; adopted:", adoption["adopted"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/module3_dress_repair_v1")
    )
    main(parser.parse_args().output)
