"""Combine two fixed ninth-epoch expansion comparisons without pooling seeds."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from module3_config_comparison import explicit_reference, fixed_comparison
from module3_scale_training_report import csv_file
from module3_learning import dump
from multimodal_ecommerce.segmentation import sha256_file


def compatible(inputs):
    if len(inputs) != 2 or {r["seed"] for r in inputs} != {42, 7}:
        raise ValueError("Expected exactly seeds 42 and 7")
    a, b = inputs
    for key in [
        "subsets_sha256",
        "validation_sha256",
        "weights_sha256",
        "release_sha256",
    ]:
        if a[key] != b[key]:
            raise ValueError("Joint input identity mismatch: " + key)
    if {k: v for k, v in a["training_config"].items() if k != "seed"} != {
        k: v for k, v in b["training_config"].items() if k != "seed"
    }:
        raise ValueError("Joint training settings differ beyond seed")


def joint_decision(pairs):
    if len(pairs) != 2 or {p["seed"] for p in pairs} != {42, 7}:
        raise ValueError("Expected exactly seeds 42 and 7")
    if any(p["comparison"]["status"] == "incomplete" for p in pairs):
        return "incomplete"
    return (
        "passed"
        if all(p["comparison"]["status"] == "passed" for p in pairs)
        else "failed"
    )


def load_trial(root):
    protocol = json.loads((root / "protocol.json").read_text())
    cfg = protocol["configuration"]
    summary = json.loads((root / "summary.json").read_text())
    result = next(r for r in summary["experiments"] if r["name"] == "scale1000")
    source = json.loads(Path(cfg["subsets"]).read_text())
    if sha256_file(Path(cfg["subsets"])) != protocol["identity"]["parent"]["subsets"]:
        raise ValueError("Frozen subset changed")
    parent_identity = json.loads((Path(cfg["parent"]) / "protocol.json").read_text())[
        "identity"
    ]
    _, reference, receipt = explicit_reference(
        cfg, source["validation"], parent_identity
    )
    if protocol["identity"]["reference"] != receipt or summary["reference"] != receipt:
        raise ValueError("Reference changed")
    comparison = fixed_comparison(
        result,
        dict(ap=reference["mask_map"], ap50=reference["mask_ap50"]),
        9,
        cfg["minimum_ap_gain"],
    )
    if comparison != summary["fixed_comparisons"]["scale1000"]:
        raise ValueError("Stored comparison mismatch")
    target = None
    if comparison["status"] != "incomplete":
        epoch = next(e for e in result["epochs"] if e["epoch"] == 9)
        path = Path(epoch["checkpoint"]).parent / "report.json"
        report = json.loads(path.read_text())
        target = report["metrics"]
        if (
            report["epoch"] != 9
            or target["status"] != "completed"
            or target["images"] != 106
            or target["mask_map"] != epoch["ap"]
            or target["mask_ap50"] != epoch["ap50"]
        ):
            raise ValueError("Incomplete or inconsistent ninth epoch")

    validation_sha = hashlib.sha256(
        json.dumps(source["validation"], sort_keys=True).encode()
    ).hexdigest()
    config = result.get("config", protocol["base"])
    if config["seed"] != cfg["seed"]:
        raise ValueError("Model seed mismatch")
    return dict(
        seed=cfg["seed"],
        training_config=config,
        subsets_sha256=sha256_file(Path(cfg["subsets"])),
        validation_sha256=validation_sha,
        weights_sha256=protocol["identity"]["parent"]["weights"],
        release_sha256=protocol["identity"]["parent"]["manifest"],
        root=str(root),
        reference=reference,
        target=target,
        comparison=comparison,
    )


def main(args):
    trials = [load_trial(args.seed42), load_trial(args.seed7)]
    compatible(trials)
    outcome = joint_decision(trials)
    args.output.mkdir(exist_ok=False)
    rows = []
    classes = []
    confusions = []
    for t in trials:
        before = t["reference"]
        after = t["target"]
        locations = [(211, Path(t["root"]) / "baseline_diagnostics/confusion.json")]
        if after:
            locations.append(
                (1000, Path(t["root"]) / "analysis/diagnostics/confusion.json")
            )
        for size, path in locations:
            d = json.loads(path.read_text())
            matrix = d["matrix"]
            confusions.append(
                dict(
                    seed=t["seed"],
                    train_images=size,
                    wrong_class=d["wrong_class"],
                    missed=d["missed"],
                    extra_predictions=d["extra_predictions"],
                    category3_unmatched_gt=matrix[3][0],
                    category3_correct=matrix[3][3],
                    category3_wrong_class=sum(matrix[3]) - matrix[3][0] - matrix[3][3],
                )
            )
        rows += [
            dict(
                seed=t["seed"],
                train_images=211,
                epoch=9,
                updates=1899,
                status="completed",
                ap=before["mask_map"],
                ap50=before["mask_ap50"],
            ),
            dict(
                seed=t["seed"],
                train_images=1000,
                epoch=9,
                updates=9000 if after else None,
                status="completed" if after else "incomplete",
                ap=after["mask_map"] if after else None,
                ap50=after["mask_ap50"] if after else None,
            ),
        ]
        if after:
            for c in range(1, 14):
                b = before["per_class"][str(c)]
                a = after["per_class"][str(c)]
                if b["ground_truth"] != a["ground_truth"]:
                    raise ValueError("Class GT count mismatch")
                classes.append(
                    dict(
                        seed=t["seed"],
                        category_id=c,
                        ground_truth=a["ground_truth"],
                        reference_ap=b["ap"],
                        reference_ap50=b["ap50"],
                        expanded_ap=a["ap"],
                        expanded_ap50=a["ap50"],
                    )
                )
    csv_file(args.output / "fixed_comparisons.csv", rows)
    csv_file(args.output / "per_class.csv", classes)
    csv_file(args.output / "confusion_counts.csv", confusions)
    dump(
        args.output / "summary.json",
        dict(
            status=outcome,
            pairs=[dict(seed=t["seed"], comparison=t["comparison"]) for t in trials],
            inputs=[
                {k: v for k, v in t.items() if k not in ["reference", "target"]}
                for t in trials
            ],
            next_step=(
                "weak_class_diagnosis"
                if outcome == "passed"
                else (
                    "resume" if outcome == "incomplete" else "diagnose_before_expansion"
                )
            ),
            test_used=False,
            statistical_significance_claimed=False,
            automatic_expansion=False,
        ),
    )
    lines = [
        "# 模块三1000张双种子固定轮次复验",
        "",
        "统一主线：数据工程 → BN冻结和四图学习 → 211张配置/双种子实验 → 扩样与成本预检 → 1000张种子42通过 → 本轮种子7与双种子汇总。",
        "",
        "每组固定第9轮，种子7对照自身211张第9轮，不以种子42或最佳轮次替代。1000/106清单、权重及除种子外的训练配置一致。",
        "",
        "|种子|训练图数|轮次|更新数|AP|AP50|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        a = "未完成" if r["ap"] is None else f"{r['ap']*100:.2f}%"
        b = "未完成" if r["ap50"] is None else f"{r['ap50']*100:.2f}%"
        lines.append(
            f"|{r['seed']}|{r['train_images']}|9|{r['updates'] or '—'}|{a}|{b}|"
        )
    lines += [
        "",
        f"双种子判断：**{outcome}**。各自AP至少提高1个百分点且AP50不下降；不能用平均改善掩盖某一种子未通过。",
        "",
    ]
    for t in trials:
        c = t["comparison"]
        if c["status"] != "incomplete":
            lines.append(
                f"种子{t['seed']}：AP变化{c['ap_gain']*100:+.2f}个百分点，AP50变化{c['ap50_gain']*100:+.2f}个百分点，{c['status']}。"
            )
    lines += [
        "",
        "## 弱类与后续",
        "",
        "|种子|类别ID|211张AP50|1000张AP50|",
        "|---|---:|---:|---:|",
    ]
    for r in classes:
        if r["category_id"] in [2, 3, 5]:
            lines.append(
                f"|{r['seed']}|{r['category_id']}|{r['reference_ap50']*100:.2f}%|{r['expanded_ap50']*100:.2f}%|"
            )
    lines += [
        "",
        "## 四组混淆诊断",
        "",
        "|种子|训练图数|错类|漏检|多余预测|",
        "|---|---:|---:|---:|---:|",
    ]
    for r in confusions:
        lines.append(
            f"|{r['seed']}|{r['train_images']}|{r['wrong_class']}|{r['missed']}|{r['extra_predictions']}|"
        )
    lines += [
        "",
        "上述诊断是类别无关的一对一IoU≥0.5匹配，与AP的类别相关匹配分开；多余预测不全等于重复检测。短袖外套的未匹配、错类和正确匹配计数见confusion_counts.csv。",
    ]
    lines += [
        "",
        "类别2=长袖上衣、3=短袖外套、5=背心。总体通过只记录当前开发设置下的初步重复收益，下一步优先弱类诊断，不自动扩大数据。未通过时先诊断，未完成时仅保留恢复点，不宣布通过。",
        "",
        "9000次更新对比1899次，包含更多计算与更多数据的共同作用。两个种子和反复调参的106张开发集不支持统计显著性、独立泛化或正式业务验收结论。完整官方validation、test、云端训练和GitHub上传均不在本轮范围。",
        "",
        f"[种子42报告]({Path(os.path.relpath(args.seed42/'progress.md',args.output))}) · [种子7报告]({Path(os.path.relpath(args.seed7/'progress.md',args.output))})",
    ]
    (args.output / "progress.md").write_text("\n".join(lines) + "\n")
    print(outcome, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--seed42", type=Path, default=Path("artifacts/module3_scale1000_completion_v1")
    )
    p.add_argument(
        "--seed7", type=Path, default=Path("artifacts/module3_scale1000_seed7_v1")
    )
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
