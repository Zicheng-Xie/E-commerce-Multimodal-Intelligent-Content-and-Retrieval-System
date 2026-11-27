"""Aggregate frozen detector stage evidence without changing predictions or labels."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(root):
    protocol = json.loads((root / "protocol.json").read_text())
    old_ids = {
        r["image_id"]
        for r in json.loads(
            Path("artifacts/module3_learning_v1/subsets.json").read_text()
        )["train"]
    }
    order_audit = {}
    for name, path in [
        ("211", "artifacts/module3_learning_v1/subsets.json"),
        ("1000", "artifacts/module3_scale_preflight_v1/data/subsets.json"),
    ]:
        sequence = json.loads(Path(path).read_text())["train"]
        positions = [
            i
            for i, row in enumerate(sequence)
            if any(o["category_id"] == 3 for o in row["objects"])
        ]
        order_audit[name] = dict(
            images=len(sequence),
            class3_positions_zero_based=positions,
            last_class3_index=max(positions),
            trailing_images_without_class3=len(sequence) - 1 - max(positions),
            per_100_images=[
                sum(
                    any(o["category_id"] == 3 for o in row["objects"])
                    for row in sequence[i : i + 100]
                )
                for i in range(0, len(sequence), 100)
            ],
        )
    (root / "order_audit.json").write_text(json.dumps(order_audit, indent=2) + "\n")
    cases = protocol["cases"]
    complete = []
    objects = []
    stats = []
    for case in cases:
        folder = root / case["name"]
        receipt_path = folder / "receipt.json"
        if (
            not receipt_path.exists()
            or json.loads(receipt_path.read_text())["status"] != "completed"
        ):
            continue
        complete.append(case["name"])
        rows = json.loads((folder / "objects.json").read_text())
        for row in rows:
            row.update(
                case=case["name"],
                seed=case["seed"],
                training_images=case["train_images"],
            )
            row["cohort"] = (
                "validation"
                if row["split"] == "validation"
                else (
                    "train_original211"
                    if row["image_id"] in old_ids
                    else "train_added789"
                )
            )
            row["seen_in_this_model_training"] = row["split"] == "train" and (
                case["train_images"] == 1000 or row["image_id"] in old_ids
            )
        objects.extend(rows)
        grouped = defaultdict(list)
        for row in rows:
            grouped[(row["cohort"], row["category_id"])].append(row)
        for (cohort, category), group in sorted(grouped.items()):
            output = dict(
                case=case["name"],
                seed=case["seed"],
                training_images=case["train_images"],
                cohort=cohort,
                category_id=category,
                objects=len(group),
            )
            for stage in ["rpn", "decoded", "score", "size", "nms", "final"]:
                output[stage + "_covered_50"] = sum(
                    r[stage + "_best_iou"] >= 0.5 for r in group
                )
            output["final_target_mask_covered_50"] = sum(
                r["final_target_mask_iou"] >= 0.5 for r in group
            )
            for key in [
                "regression_loss",
                "lost_decoded_to_score",
                "lost_score_to_size",
                "lost_size_to_nms",
                "lost_nms_to_final",
                "mask_loss",
            ]:
                output[key] = sum(r[key] for r in group)
            for key in [
                "p0",
                "p1",
                "p2",
                "p3",
                "logit_margin_3_vs_1_2",
                "target_score_on_recalled_proposals",
            ]:
                values = [r[key] for r in group if r[key] is not None]
                output[key + "_mean"] = float(np.mean(values)) if values else None
                output[key + "_median"] = float(np.median(values)) if values else None
            output["best_proposal_top1"] = sum(r["top_class"] == 1 for r in group)
            output["best_proposal_top2"] = sum(r["top_class"] == 2 for r in group)
            output["best_proposal_top3"] = sum(r["top_class"] == 3 for r in group)
            stats.append(output)
    write_csv(root / "objects.csv", objects)
    write_csv(root / "stages.csv", stats)
    val = [r for r in stats if r["cohort"] == "validation" and r["category_id"] == 3]
    state = "completed" if len(complete) == 4 else "incomplete"
    summary = dict(
        status=state,
        completed_cases=complete,
        planned_cases=4,
        validation_class3=val,
        inference_gt_used=False,
        metrics_are_candidate_coverage_not_AP=True,
        labels_changed=False,
        thresholds_changed=False,
        additional_training=False,
        test_used=False,
    )
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = [
        "# 模块三短袖外套分阶段诊断",
        "",
        "统一主线：工程与四图学习 → 211张实验 → 1000张双种子总体复验通过 → **本轮短袖外套重复退化诊断**。本轮仅加载4个已有第9轮checkpoint，不训练、不改标、不改阈值。",
        "",
        f"执行状态：**{state}**，完成{len(complete)}/4个模型；诊断集90张train、原106张validation。训练集包含全部50张类别3图，以及固定哈希各20张类别1/2对照图；每图保留全部标注。",
        "",
        "训练诊断分为原211张内和新增789张内两个固定队列，避免把旧模型未见过的图片混称训练内结果。objects.csv记录每个对象是否曾出现在对应模型训练中。",
        "",
        "## 验证集类别3：10个GT的阶段覆盖",
        "",
        "|种子|训练图数|RPN|类别3回归框|过分数阈值|过小框过滤|过NMS|过数量限制|最终mask|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in val:
        fields = [
            r[k + "_covered_50"]
            for k in ["rpn", "decoded", "score", "size", "nms", "final"]
        ] + [r["final_target_mask_covered_50"]]
        lines.append(
            "|"
            + str(r["seed"])
            + "|"
            + str(r["training_images"])
            + "|"
            + "|".join(map(str, fields))
            + "|"
        )
    lines += [
        "",
        "覆盖是每个GT独立匹配IoU≥0.5候选，不是一对一AP，也不能与前轮混淆计数直接等同。回归可新增覆盖，mask与bbox覆盖也不保证单调。筛选阶段间损失是观察到的候选移除，不自动等于唯一根因。",
        "",
        "## 同区域类别打分",
        "",
        "|种子|训练图数|最佳重叠候选P1均值|P2均值|P3均值|logit3-max(logit1,2)均值|候选top3数|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in val:
        vals = [r[k + "_mean"] for k in ["p1", "p2", "p3", "logit_margin_3_vs_1_2"]]
        lines.append(
            f"|{r['seed']}|{r['training_images']}|"
            + "|".join("—" if v is None else f"{v:.4f}" for v in vals)
            + f"|{r['best_proposal_top3']}|"
        )
    lines += [
        "",
        "P值是分类头softmax分数，不是已校准概率。此表按GT事后选择最佳重叠RPN候选，模型推理没有接收GT框或标签。每图标准前向框/类别/分数与追踪结果一致，全部validation预测还与历史NPZ的框/类别/分数/mask逐项核验。",
        "",
        "## 数据语义与边界",
        "",
        "原始50张训练、10张验证类别3标注的ID、名称、bbox、多边形逐项核对一致，见[原图/标注画廊](annotation_audit/index.html)。字段一致不证明视觉语义无歧义；缺少明确判据的图保留待人工确认，本轮未修改标签。",
        "",
        "完整1000张训练中类别1/2/3实例数为336/167/50。样本数量差异是已知事实，不能单凭该差异认定类别不均衡是根因。没有发现本诊断集类别3与类别1/2同图标注共现，但不能据此推断缺标。",
        "",
        "## 固定训练顺序审计与首选单因素建议",
        "",
        "训练循环每轮按清单原顺序遍历。211张类别3最后索引210（末尾）；1000张新增30张类别3连续位于462–491，此后508张无类别3。详见[顺序审计](order_audit.json)。这是已确认的顺序事实，不是近期遗忘为唯一根因的证明。",
        "",
        "下一轮优先仅改变每轮遍历顺序：保持同一1000/106、官方权重初始化、种子42、九轮9000次更新、学习率/分辨率/冻结策略和预测阈值不变，使用与模型RNG隔离的确定性逐轮排列，记录排列哈希并在恢复时核对。先检验顺序偏置假设，不同时增加类权重、重复采样或局部解冻；本轮不执行该训练。",
        "",
        "## 交付与下一步",
        "",
        "[逐实例CSV](objects.csv) · [分阶段CSV](stages.csv) · [分布](distribution.json) · [诊断清单](diagnostic_subsets.json) · [协议](protocol.json)",
        "",
        "各模型raw目录保存完整类别logits/分数、候选框和每个筛选阶段的proposal索引，visuals保存固定类别3原图/GT/预测/RPN图。receipt检查模型参数、缓冲区及checkpoint未改变。",
        "",
        "后续根据阶段覆盖与同区域打分证据选择一个主要变化因素；证据不足时保留未知项，不降低显示阈值宣称恢复AP，不扩大数据、不租服务器、不使用test或上传GitHub。",
    ]
    for case in cases:
        if case["name"] in complete:
            lines.append(
                f"\n[{case['name']}逐实例记录]({case['name']}/objects.json) · [不变性收据]({case['name']}/receipt.json)"
            )
    (root / "progress.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(dict(status=state, validation_class3=val)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
