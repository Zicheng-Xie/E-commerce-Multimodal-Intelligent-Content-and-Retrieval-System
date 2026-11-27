"""Report fixed epoch 9 separately from the best development checkpoint."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from module3_config_comparison import (
    analyse_saved,
    explicit_reference,
    fixed_comparison,
    choose_epoch,
)
from module3_learning import dump
from multimodal_ecommerce.segmentation import sha256_file


def csv_file(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def next_stage(seed, status, vest_ap50):
    if status == "incomplete":
        return "resume_with_separate_budget"
    if status == "failed":
        return "diagnose_before_expansion"
    if seed == 7:
        return "joint_seed_review"
    return (
        "weak_class_diagnosis_before_seed7"
        if vest_ap50 == 0
        else "seed7_confirmation_next"
    )


def main(root):
    torch.set_num_threads(2)
    protocol = json.loads((root / "protocol.json").read_text())
    cfg = protocol["configuration"]
    seed = cfg["seed"]
    is_order = cfg.get("comparison_policy") == "class3_recovery_no_overall_drop"
    case_name = cfg["cases"][0]["name"]
    summary = json.loads((root / "summary.json").read_text())
    result = next(r for r in summary["experiments"] if r["name"] == case_name)
    source = json.loads(Path(cfg["subsets"]).read_text())
    original = json.loads(Path(cfg["regression_subsets"]).read_text())
    if source["validation"] != original["validation"]:
        raise ValueError("Validation changed")
    original_identity = json.loads((Path(cfg["parent"]) / "protocol.json").read_text())[
        "identity"
    ]
    _, reference, receipt = explicit_reference(
        cfg, source["validation"], original_identity
    )
    if receipt != summary["reference"] or protocol["identity"]["reference"] != receipt:
        raise ValueError("Recorded reference changed")
    baseline = dict(ap=reference["mask_map"], ap50=reference["mask_ap50"])
    target_row = next((r for r in result.get("epochs", []) if r["epoch"] == 9), None)
    target_metrics = (
        json.loads((Path(target_row["checkpoint"]).parent / "report.json").read_text())[
            "metrics"
        ]
        if target_row and result["status"] == "completed"
        else None
    )
    decision = fixed_comparison(
        result,
        baseline,
        9,
        cfg["minimum_ap_gain"],
        cfg.get("comparison_policy"),
        target_metrics,
    )
    if decision != summary["fixed_comparisons"][case_name]:
        raise ValueError("Fixed comparison mismatch")
    categories = json.loads(
        Path("data/module3_segmentation_official_v2/categories.json").read_text()
    )
    output = root / "analysis"
    output.mkdir()
    epochs = []
    for epoch in result.get("epochs", []):
        folder = Path(epoch["checkpoint"]).parent
        report = json.loads((folder / "report.json").read_text())
        metrics = report["metrics"]
        if metrics["status"] != "completed" or metrics["images"] != 106:
            raise ValueError("Partial validation in completed history")
        if epoch["ap"] != metrics["mask_map"] or epoch["ap50"] != metrics["mask_ap50"]:
            raise ValueError("Epoch history disagrees with saved metrics")
        logs = report.get("training_log", [])
        epochs.append(
            dict(
                epoch=epoch["epoch"],
                ap=epoch["ap"],
                ap50=epoch["ap50"],
                mean_loss=(
                    float(np.mean([sum(r["losses"].values()) for r in logs]))
                    if logs
                    else None
                ),
                recorded_training_updates=len(logs),
                training_seconds=report.get("training_seconds"),
                validation_seconds=metrics.get("seconds"),
                process_max_rss_bytes=report.get("process_max_rss_bytes"),
            )
        )
    csv_file(output / "epochs.csv", epochs)
    target = (
        next((r for r in result.get("epochs", []) if r["epoch"] == 9), None)
        if result["status"] == "completed"
        else None
    )
    diagnostic = target or (result.get("epochs") or [None])[-1]
    after = None
    if diagnostic:
        folder = Path(diagnostic["checkpoint"]).parent
        after = analyse_saved(
            source["validation"],
            folder,
            output / "diagnostics",
            categories,
            cfg["weak_categories"],
        )
        if (
            after["mask_map"] != diagnostic["ap"]
            or after["mask_ap50"] != diagnostic["ap50"]
        ):
            raise AssertionError("Prediction replay mismatch")
    per_class = []
    if after:
        for c in range(1, 14):
            key = str(c)
            before = reference["per_class"][key]
            current = after["per_class"][key]
            per_class.append(
                dict(
                    category_id=c,
                    category=categories[key],
                    ground_truth=current["ground_truth"],
                    reference_ap=before["ap"],
                    reference_ap50=before["ap50"],
                    diagnostic_epoch=diagnostic["epoch"],
                    is_fixed_ninth=target is not None,
                    new_ap=current["ap"],
                    new_ap50=current["ap50"],
                )
            )
    csv_file(output / "per_class.csv", per_class)
    fixed_rows = [
        dict(
            seed=seed,
            train_images=receipt["train_images"],
            epoch=9,
            status="completed",
            updates=receipt["train_images"] * 9,
            ap=baseline["ap"],
            ap50=baseline["ap50"],
        )
    ]
    fixed_rows.append(
        dict(
            seed=seed,
            train_images=1000,
            epoch=9,
            status="completed" if target else "incomplete",
            updates=9000 if target else None,
            ap=target["ap"] if target else None,
            ap50=target["ap50"] if target else None,
        )
    )
    csv_file(output / "fixed_comparison.csv", fixed_rows)
    best = result.get("best") or (
        choose_epoch(result["epochs"]) if result.get("epochs") else None
    )
    if best:
        path = Path(best["checkpoint"])
        dump(
            root / "best_checkpoint.json",
            dict(
                checkpoint=str(path),
                sha256=sha256_file(path),
                metrics=best,
                provisional_development_only=True,
                fixed_comparison_status=decision["status"],
                substitutes_for_fixed_epoch=False,
                config=result["config"],
            ),
        )
    vest_ap50 = after["per_class"]["5"]["ap50"] if target else None
    next_step = next_stage(seed, decision["status"], vest_ap50)
    if is_order:
        next_step = (
            "order_seed7_confirmation"
            if decision["status"] == "passed"
            else (
                "order_tradeoff_or_diagnosis"
                if decision["status"] == "failed"
                else "resume_with_separate_budget"
            )
        )
    dump(
        output / "decision.json",
        dict(
            fixed_comparison=decision,
            comparison_policy=cfg.get("comparison_policy", "ap_gain_no_ap50_drop"),
            required_ap=(
                baseline["ap"] if is_order else baseline["ap"] + cfg["minimum_ap_gain"]
            ),
            required_ap50=baseline["ap50"],
            class3_ap50_must_be_positive=is_order,
            seed=seed,
            vest_ap50=vest_ap50,
            class3_ap50=after["per_class"]["3"]["ap50"] if target else None,
            next_step=next_step,
            best=best,
            reference=receipt,
            test_used=False,
            claim=(
                "single_seed_development_effect_of_epoch_order"
                if is_order
                else "development_effect_of_more_data_and_more_updates"
            ),
        ),
    )
    lines = [
        "# 模块三逐轮顺序对照" if is_order else "# 模块三1000张九轮受控实验",
        "",
        (
            "统一主线：数据契约 → BN冻结修正与四图学习 → 211张双种子复验 → 1000张双种子总体复验 → 类别3分数失效与固定顺序诊断 → **本轮仅改变逐轮顺序**。"
            if is_order
            else "统一主线：数据契约 → BN冻结修正与四图学习 → 211张配置对照及双种子复验 → 1000张清单/成本预检 → **本轮受控训练与效果验证**。"
        ),
        "",
        "## 实验协议",
        "",
        f"1000张train、原106张validation；种子{seed}、CPU两线程、batch=1、256/384、lr=0.001，backbone/BN冻结，从官方权重重新初始化。3个语义边界样例保留官方标签，未修改清单。配置训练与验证上限{cfg['budget_seconds']}秒，无自动追加种子训练。",
        "",
        "主比较固定第9轮对第9轮；最佳checkpoint只作为独立的开发候选，不替代固定轮次。106张已反复用于开发，项目内AP不是官方COCO AP。",
        "",
        "|训练图数与顺序|固定轮次|更新数|mask AP|AP50|",
        "|---|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(fixed_rows):
        ap = "未完成" if row["ap"] is None else f"{row['ap']*100:.2f}%"
        ap50 = "未完成" if row["ap50"] is None else f"{row['ap50']*100:.2f}%"
        label = ("固定顺序" if index == 0 else "逐轮打乱") if is_order else ""
        lines.append(
            f"|{row['train_images']} {label}|9|{row['updates'] or '—'}|{ap}|{ap50}|"
        )
    lines += [
        "",
        f"固定轮次判断：**{decision['status']}**。"
        + (
            "门槛是类别3 AP50恢复为非零，且总体AP/AP50不低于固定顺序1000张第9轮。"
            if is_order
            else f"门槛是相对{receipt['train_images']}张第9轮AP至少提高1个百分点、AP50不下降。"
        ),
    ]
    if target:
        lines.append(
            f"AP变化{decision['ap_gain']*100:+.2f}个百分点，AP50变化{decision['ap50_gain']*100:+.2f}个百分点。"
        )
    if best:
        lines.append(
            f"另列最佳开发checkpoint：第{best['epoch']}轮，AP={best['ap']*100:.2f}%、AP50={best['ap50']*100:.2f}%；未宣称多种子复验或正式验收通过。"
        )
    lines += [
        "",
        "## 逐轮结果",
        "",
        "|轮次|AP|AP50|已记录更新段平均损失|已记录训练秒|验证秒|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for e in epochs:
        loss = "未记录" if e["mean_loss"] is None else f"{e['mean_loss']:.4f}"
        train = (
            "未记录"
            if e["training_seconds"] is None
            else f"{e['training_seconds']:.1f}"
        )
        lines.append(
            f"|{e['epoch']}|{e['ap']*100:.2f}%|{e['ap50']*100:.2f}%|{loss}|{train}|{e['validation_seconds']:.1f}|"
        )
    lines += [
        "",
        "## 逐类与失败诊断",
        "",
        "以下使用固定第9轮；若预算中断，仅展示最后完整轮次用于诊断，不能作为九轮通过结果。",
        "",
        f"|类别|GT数|{receipt['train_images']}张参照第9轮AP50|本轮诊断AP50|",
        "|---|---:|---:|---:|",
    ]
    for row in per_class:
        lines.append(
            f"|{row['category']}|{row['ground_truth']}|{row['reference_ap50']*100:.2f}%|{row['new_ap50']*100:.2f}%|"
        )
    if after:
        before = json.loads((root / "baseline_diagnostics/confusion.json").read_text())
        current = json.loads((output / "diagnostics/confusion.json").read_text())
        lines += [
            "",
            f"类别无关、置信度排序、mask IoU≥0.5一对一诊断：错类{before['wrong_class']}→{current['wrong_class']}，漏检{before['missed']}→{current['missed']}，多余预测{before['extra_predictions']}→{current['extra_predictions']}。未匹配预测不能全部解释为重复检测。",
            "",
            "[完整逐类CSV](analysis/per_class.csv) · [混淆矩阵](analysis/diagnostics/confusion.html) · [固定弱类图](analysis/diagnostics/weak_visuals/selection.json)",
        ]
    advice = dict(
        resume_with_separate_budget="预算内未完成，保留恢复点；不自动追加预算，不判断完整九轮收益。",
        diagnose_before_expansion="固定轮次未通过门槛。先诊断学习曲线、错类与漏检，不扩大数据或自动追加训练。",
        weak_class_diagnosis_before_seed7="总体门槛通过，但背心AP50仍为0。保留总体改善结论，优先弱类诊断，暂不扩大数据或自动启动种子7。",
        seed7_confirmation_next="总体门槛通过且背心AP50不再为0，下一阶段安排1000张种子7复验；本轮不自动执行。",
        joint_seed_review="种子7的固定轮次比较完成，需汇总种子42/7及各自211张参照后判断双种子收益；不重复启动种子7，不自动扩大数据。",
        order_seed7_confirmation="顺序对照第9轮满足类别3恢复且总体不下降，支持下一阶段种子7顺序复验；本轮不自动执行，不宣称唯一根因已证明。",
        order_tradeoff_or_diagnosis="顺序对照未满足全部门槛。分别报告类别3恢复与总体代价；不扩大数据，依据同区域分数与筛选覆盖继续诊断。",
    )[next_step]
    lines += [
        "",
        "## 结论与下一步",
        "",
        advice,
        "",
        f"本轮入口实测{summary['elapsed_seconds']/60:.1f}分钟，有效预算上限{protocol.get('effective_budget_seconds',summary['budget_seconds'])/60:.1f}分钟；RSS是进程生命周期高水位，{summary['process_max_rss_bytes']/2**30:.2f}GiB。保存与报告存在少量收尾开销。",
        "",
        (
            "两组均为1000张、九轮9000次更新，种子42和训练配置相同；本轮仅改变逐轮遍历顺序，未重采样或改标。单种子结果只支持或弱化顺序假设，不证明唯一根因。"
            if is_order
            else "1000张九轮有9000次更新，旧211张九轮只有1899次；结果反映数据扩充和更多计算的共同作用，不能作等算力或纯数据量因果结论。"
        )
        + "没有运行完整官方validation、正式test、云端训练或GitHub上传。",
        "",
        "[实验协议](protocol.json) · [标签复核](label_review.json) · [回归测试](tests.json) · [逐轮CSV](analysis/epochs.csv) · [固定比较](analysis/fixed_comparison.csv)",
    ]
    if protocol.get("resumed_from") not in (None, "None"):
        lines += [
            "",
            "本次为中断恢复，本次启动的绝对结束时间控制有效预算，上述入口耗时仅计本次尝试，不把配置中用于身份校验的3600秒当作本次新增预算。第5轮完整损失和训练秒数未落盘，明确记为未记录。若一轮跨多次尝试，损失及耗时只汇总已保存的更新段；记录更新数见epochs.csv，不把最后一段当作整轮。",
        ]
    (root / "progress.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            dict(fixed_comparison=decision, next_step=next_step, best=best),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
