"""Compare fixed epochs 5 and 9 within each seed, without best-epoch selection."""

import argparse
import csv
import json
from pathlib import Path

import torch

from module3_config_comparison import analyse_saved
from module3_learning import dump
from multimodal_ecommerce.segmentation import sha256_file


def paired_decision(rows, minimum_gain=0.01):
    """Missing/incomplete pairs never authorize scaling; gains use AP units."""
    if {r["seed"] for r in rows} != {42, 7} or len(rows) != 2:
        raise ValueError("Expected exactly seeds 42 and 7")
    if any(r["status"] != "completed" for r in rows):
        return "incomplete"
    if all(
        r["ap9"] - r["ap5"] >= minimum_gain and r["ap50_9"] >= r["ap50_5"] for r in rows
    ):
        return "ready_for_scale_design"
    return "hold_scale"


def fixed_metrics(folder, epoch):
    path = folder / "report.json"
    if not path.is_file():
        return None
    report = json.loads(path.read_text())
    metrics = report["metrics"]
    # The original five-epoch runner predates the explicit status field.
    if (
        report["epoch"] != epoch
        or metrics.get("status", "completed" if epoch == 5 else "incomplete")
        != "completed"
        or metrics.get("images") != 106
    ):
        return None
    return metrics


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(args):
    torch.set_num_threads(2)
    original = args.original
    parent = args.parent
    root = args.root
    output = root / "paired_report"
    output.mkdir(exist_ok=False)
    protocol = json.loads((root / "protocol.json").read_text())
    original_protocol = json.loads((original / "protocol.json").read_text())
    if protocol["identity"] != original_protocol["identity"]:
        raise ValueError("Comparison input identity changed")
    if (
        json.loads((parent / "protocol.json").read_text())["identity"]
        != protocol["identity"]["parent"]
    ):
        raise ValueError("Baseline identity changed")
    config = protocol["configuration"]
    seed7_config = json.loads((root / "confirmation_seed7/config.json").read_text())[
        "config"
    ]
    seed42_config = json.loads((original / "long10/config.json").read_text())["config"]
    if seed7_config["seed"] != 7 or seed42_config["seed"] != 42:
        raise ValueError("Seed metadata mismatch")
    if {k: v for k, v in seed7_config.items() if k != "seed"} != {
        k: v for k, v in seed42_config.items() if k != "seed"
    }:
        raise ValueError("Paired configuration differs beyond seed")
    subset_path = Path(config["subsets"])
    subsets = json.loads(subset_path.read_text())
    if sha256_file(subset_path) != protocol["identity"]["parent"]["subsets"]:
        raise ValueError("Subset hash mismatch")
    categories = json.loads(
        Path("data/module3_segmentation_official_v2/categories.json").read_text()
    )
    sources = {
        42: {5: parent / "dev_epoch_5", 9: original / "long10/epoch_09"},
        7: {
            5: original / "confirmation_seed7/epoch_05",
            9: root / "confirmation_seed7/epoch_09",
        },
    }
    rows, per_class, confusion, input_files = [], [], [], {}
    for seed, epochs in sources.items():
        row = dict(
            seed=seed,
            status="completed",
            ap5=None,
            ap9=None,
            ap50_5=None,
            ap50_9=None,
            ap_gain_pp=None,
            ap50_gain_pp=None,
        )
        for epoch, folder in epochs.items():
            metrics = fixed_metrics(folder, epoch)
            if metrics is None:
                row["status"] = "incomplete"
                continue
            # Reproduce metrics from saved predictions; never run model inference.
            target = output / f"seed{seed}_epoch{epoch:02}"
            replay = analyse_saved(
                subsets["validation"],
                folder,
                target,
                categories,
                config["weak_categories"],
            )
            if any(
                replay[k] != metrics[k] for k in ["mask_map", "mask_ap50", "per_class"]
            ):
                raise AssertionError("Saved prediction replay differs from report")
            row[f"ap{epoch}"] = metrics["mask_map"]
            row[f"ap50_{epoch}"] = metrics["mask_ap50"]
            for category in range(1, 14):
                values = metrics["per_class"][str(category)]
                per_class.append(
                    dict(
                        seed=seed,
                        epoch=epoch,
                        category_id=category,
                        category=categories[str(category)],
                        **values,
                    )
                )
            diagnostic = json.loads((target / "confusion.json").read_text())
            confusion.append(
                dict(
                    seed=seed,
                    epoch=epoch,
                    **{
                        key: diagnostic[key]
                        for key in ["wrong_class", "missed", "extra_predictions"]
                    },
                )
            )
            for name in ["report.json", "checkpoint.pt"]:
                path = folder / name
                input_files[str(path)] = sha256_file(path)
        if row["status"] == "completed":
            row["ap_gain_pp"] = 100 * (row["ap9"] - row["ap5"])
            row["ap50_gain_pp"] = 100 * (row["ap50_9"] - row["ap50_5"])
        rows.append(row)
    decision = paired_decision(rows, config["minimum_ap_gain"])
    summary = dict(
        decision=decision,
        pairs=rows,
        confusion=confusion,
        minimum_ap_gain=config["minimum_ap_gain"],
        fixed_epochs=[5, 9],
        selection="no_best_epoch_reselection",
        scope="development_only_fixed_211_106",
        test_used=False,
        statistical_significance_claimed=False,
        training_expanded=False,
        identity=protocol["identity"],
        input_sha256=input_files,
    )
    dump(output / "summary.json", summary)
    write_csv(output / "paired_comparison.csv", rows)
    if per_class:
        write_csv(output / "per_class.csv", per_class)
        write_csv(output / "confusion_counts.csv", confusion)
    advice = {
        "ready_for_scale_design": "两个种子均通过预设门槛，下一步仅设计扩样与吞吐评估，不直接开启全量训练。",
        "hold_scale": "至少一个种子未通过门槛，暂缓扩容；先根据弱类与错类结果设计单因素对照。",
        "incomplete": "复验未完成，不判断收益是否稳定；保留恢复点，等待另行分配预算。",
    }[decision]
    lines = [
        "# 模块三固定轮次种子复验",
        "",
        "211张官方train开发图、106张官方validation开发图；CPU，256/384，lr=0.001，冻结backbone及BN统计。",
        "固定比较每个种子的第5轮和第9轮，不以最佳轮次替代；不使用test。",
        "",
        "|种子|状态|第5轮AP|第9轮AP|AP增幅（百分点）|第5轮AP50|第9轮AP50|AP50增幅（百分点）|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        values = [
            "—" if row[k] is None else f"{row[k]*100:.2f}%"
            for k in ["ap5", "ap9", "ap50_5", "ap50_9"]
        ]
        gains = [
            "—" if row[k] is None else f"{row[k]:+.2f}"
            for k in ["ap_gain_pp", "ap50_gain_pp"]
        ]
        lines.append(
            f"|{row['seed']}|{row['status']}|{values[0]}|{values[1]}|{gains[0]}|{values[2]}|{values[3]}|{gains[1]}|"
        )
    lines += [
        "",
        "门槛：两个种子的AP分别至少提高1个百分点，且各自AP50不下降。",
        "",
        advice,
        "",
        "这只是两个种子的开发重复证据。第9轮来自先前种子42的开发选择，106张验证图已反复调参；不是独立验收或统计显著性结论。延长训练使用更多更新步骤，不代表等算力优势。",
        "",
        "## 混淆诊断",
        "",
        "|种子|轮次|错类|漏检|多余预测|",
        "|---|---:|---:|---:|---:|",
    ]
    for r in confusion:
        lines.append(
            f"|{r['seed']}|{r['epoch']}|{r['wrong_class']}|{r['missed']}|{r['extra_predictions']}|"
        )
    lines += [
        "",
        "诊断采用类别无关、置信度排序、一对一mask IoU≥0.5匹配；AP采用类别相关匹配。",
        "",
        "逐类指标见[per_class.csv](per_class.csv)，各seed/epoch目录保存混淆矩阵、逐图匹配事件与固定弱类的原图/GT/预测叠加图。",
        "",
        "本轮未扩容、未租服务器、未正式test推理、未自动上传GitHub。",
    ]
    (output / "progress.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(dict(decision=decision, pairs=rows), ensure_ascii=False), flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--original", type=Path, default=Path("artifacts/module3_config_comparison_v2")
    )
    parser.add_argument(
        "--parent", type=Path, default=Path("artifacts/module3_freeze_policy_v1")
    )
    main(parser.parse_args())
