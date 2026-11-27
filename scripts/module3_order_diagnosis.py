"""Audit an order-only experiment and compare frozen class-3 detector evidence."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

from module3_class3_report import write_csv
from module3_config_comparison import read_training_segments
from module3_instances import build, image_input, sample
from module3_learning import dump
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.segmentation_order import (
    SHUFFLE,
    epoch_order,
    validate_order_state,
)
from multimodal_ecommerce.segmentation_probe import (
    match_gt,
    probe_pixels,
    score_fixed_proposals,
    state_digest,
    resize_boxes,
)


def visual(root, tag, row, probe):
    """Keep class/score text readable after fitting the image panels."""
    base = Image.open(row["image_path"]).convert("RGB")
    _, gt = sample(row)
    panels = [base.copy() for _ in range(4)]
    pred = probe["prediction"]
    for panel, masks, labels in [
        (panels[1], gt["masks"], gt["labels"]),
        (panels[2], pred["masks"][:, 0] >= 0.5, pred["labels"]),
    ]:
        for mask, label in zip(masks, labels):
            c = int(label)
            color = ((c * 73 + 80) % 255, (c * 91 + 50) % 255, (c * 41 + 120) % 255)
            panel.paste(
                Image.new("RGB", base.size, color),
                mask=Image.fromarray(mask.numpy().astype("uint8") * 85),
            )
    boxes = resize_boxes(probe["proposals"], probe["resized_hw"], probe["original_hw"])
    draw = ImageDraw.Draw(panels[3])
    for box in boxes:
        draw.rectangle(box.tolist(), outline="orange", width=1)
    canvas = Image.new("RGB", (1350, 430), "white")
    font = ImageFont.load_default(size=14)
    draw = ImageDraw.Draw(canvas)
    for i, (panel, name) in enumerate(
        zip(panels, ["Image", "GT", "Prediction", "RPN"])
    ):
        draw.text((i * 250 + 5, 5), name, fill="black", font=font)
        canvas.paste(ImageOps.contain(panel, (250, 365)), (i * 250, 28))
    categories = json.loads(
        Path("data/module3_segmentation_official_v2/categories.json").read_text()
    )
    draw.text(
        (1010, 5),
        "GT classes: " + ", ".join(str(int(v)) for v in gt["labels"]),
        fill="black",
        font=font,
    )
    draw.text((1010, 27), "Prediction class / score", fill="black", font=font)
    for i, (label, score) in enumerate(zip(pred["labels"], pred["scores"])):
        c = int(label)
        draw.text(
            (1010, 49 + i * 17),
            f"{c} {categories[str(c)]} {float(score):.3f}",
            fill="black",
            font=font,
        )
    draw.text(
        (5, 407),
        f'{tag} | {row["image_id"]} | masks at 0.5; predictions unchanged',
        fill="black",
        font=font,
    )
    folder = root / "visuals"
    folder.mkdir(exist_ok=True)
    canvas.save(folder / (row["image_id"].replace("/", "_") + ".png"))


def audit_orders(root, state, train):
    """Check actual committed updates, not just intended permutations."""
    case = root / "order_shuffle"
    validate_order_state(state, state["config"], train)
    if state["epoch"] != 9 or state["step"] != 9000 or state["pending_validation"]:
        raise ValueError("Order comparison requires a complete ninth checkpoint")
    rows = []
    step = 0
    for epoch in range(1, 10):
        indices, context, ids = epoch_order(train, SHUFFLE, 42, epoch)
        paths = {case / "orders" / f"epoch_{epoch:02}.json"}
        paths.update(
            Path(s["path"]).parent / "orders" / f"epoch_{epoch:02}.json"
            for s in state["training_segments"]
            if s["epoch"] == epoch
        )
        existing = sorted(p for p in paths if p.exists())
        if not existing:
            raise ValueError("Missing saved permutation")
        for path in existing:
            saved = json.loads(path.read_text())
            if saved != dict(context=context, source_indices=indices, image_ids=ids):
                raise ValueError("Saved permutation changed")
        logs = read_training_segments(state["training_segments"], epoch)
        if len(logs) != len(train):
            raise ValueError("Missing or duplicate updates")
        for position, record in enumerate(logs):
            step += 1
            if (
                record["step"],
                record["index"],
                record["source_index"],
                record["image_id"],
            ) != (step, position, indices[position], ids[position]):
                raise ValueError("Journal does not match committed permutation")
        positions = [
            i
            for i, source in enumerate(indices)
            if any(o["category_id"] == 3 for o in train[source]["objects"])
        ]
        gaps = np.diff([-1] + positions + [len(train)]) - 1
        rows.append(
            dict(
                epoch=epoch,
                sha256=context["sha256"],
                updates=len(logs),
                class3_positions_zero_based=positions,
                trailing_images_without_class3=len(train) - 1 - max(positions),
                maximum_images_without_class3=int(max(gaps)),
                permutation_files=[str(p) for p in existing],
            )
        )
    if step != state["step"]:
        raise ValueError("Final update cursor mismatch")
    return rows


def grouped_records(records, old_ids):
    groups = defaultdict(list)
    for row in records:
        cohort = (
            "validation"
            if row["split"] == "validation"
            else "train_original211" if row["image_id"] in old_ids else "train_added789"
        )
        groups[(cohort, row["category_id"])].append(row)
    output = []
    for (cohort, category), group in sorted(groups.items()):
        result = dict(cohort=cohort, category_id=category, objects=len(group))
        for stage in ["rpn", "decoded", "score", "size", "nms", "final"]:
            result[stage + "_covered_50"] = sum(
                r[stage + "_best_iou"] >= 0.5 for r in group
            )
        result["mask_covered_50"] = sum(
            r["final_target_mask_iou"] >= 0.5 for r in group
        )
        for key in ["p0", "p1", "p2", "p3", "logit_margin_3_vs_1_2"]:
            values = [r[key] for r in group if r[key] is not None]
            result[key + "_mean"] = float(np.mean(values)) if values else None
        output.append(result)
    return output


def main(root):
    torch.set_num_threads(2)
    protocol = json.loads((root / "protocol.json").read_text())
    cfg = protocol["configuration"]
    source = json.loads(Path(cfg["subsets"]).read_text())
    if sha256_file(Path(cfg["subsets"])) != protocol["identity"]["parent"]["subsets"]:
        raise ValueError("Frozen subset changed")
    path = root / "order_shuffle/epoch_09/checkpoint.pt"
    checkpoint_sha = sha256_file(path)
    events = json.loads((path.parent / "matching_events.json").read_text())
    failure_selection = {
        reason: sorted(
            r["image_id"]
            for r in events
            if any(e["reason"] == reason for e in r["events"])
        )[:4]
        for reason in ["wrong_class", "missed", "extra_prediction"]
    }
    failure_ids = {image_id for ids in failure_selection.values() for image_id in ids}
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["identity"] != protocol["identity"]:
        raise ValueError("Checkpoint input identity differs from the protocol")
    control_config = json.loads(
        (Path(cfg["reference"]["folder"]).parent / "config.json").read_text()
    )["config"]
    config = state["config"]
    if {k: v for k, v in config.items() if k != "order_policy"} != control_config:
        raise ValueError("Training settings differ beyond order policy")
    if (
        sha256_file(Path(cfg["reference"]["folder"]) / "checkpoint.pt")
        != cfg["reference"]["checkpoint_sha256"]
    ):
        raise ValueError("Reference weights changed")
    output = root / "stage_diagnostics"
    output.mkdir()
    dump(output / "failure_selection.json", failure_selection)
    orders = audit_orders(root, state, source["train"])
    dump(output / "order_audit.json", orders)
    old_ids = {
        r["image_id"]
        for r in json.loads(Path(cfg["regression_subsets"]).read_text())["train"]
    }
    parent = Path("artifacts/module3_class3_diagnosis_v1")
    diagnostic_path = parent / "diagnostic_subsets.json"
    diagnostic = json.loads(diagnostic_path.read_text())
    if diagnostic["source_sha256"] != protocol["identity"]["parent"]["subsets"]:
        raise ValueError("Diagnostic source mismatch")
    rows = diagnostic["train"] + diagnostic["validation"]
    if diagnostic["validation"] != source["validation"] or len(rows) != 196:
        raise ValueError("Diagnostic cohort changed")
    controls = json.loads((parent / "seed42_train1000/objects.json").read_text())
    control_by_key = {(r["image_id"], r["object_index"]): r for r in controls}
    model = build(
        freeze_policy=config["freeze_policy"],
        min_size=config["min_size"],
        max_size=config["max_size"],
    )
    model.load_state_dict(state["model"])
    del state
    model.eval()
    before = state_digest(model)
    records, paired = [], []
    raw_folder = output / "raw"
    raw_folder.mkdir()
    started = time.time()
    for index, row in enumerate(rows):
        for key in ["image", "annotation"]:
            if sha256_file(Path(row[key + "_path"])) != row[key + "_sha256"]:
                raise ValueError("Diagnostic input changed")
        pixels = image_input(row["image_path"])
        probe = probe_pixels(model, pixels)
        stem = row["image_id"].replace("/", "_") + ".npz"
        # All saved RPN proposals are scored before consulting GT. These scores
        # are offline evidence, never replacements for the model's predictions.
        with np.load(parent / "seed42_train1000/raw" / stem) as raw:
            proposals = torch.from_numpy(raw["proposals"].copy())
            logits, scores = score_fixed_proposals(
                model, pixels, proposals, raw["resized_hw"]
            )
            control_scores = raw["scores"].copy()
        _, gt = sample(row)
        found = match_gt(probe, gt)
        for record in found:
            record.update(image_id=row["image_id"], split=row["split"])
            control = control_by_key[(row["image_id"], record["object_index"])]
            proposal_id = control["best_proposal_id"]
            if record["category_id"] == 3:
                np.testing.assert_allclose(
                    control_scores[proposal_id, 3], control["p3"], rtol=1e-6
                )
                paired.append(
                    dict(
                        image_id=row["image_id"],
                        split=row["split"],
                        cohort=(
                            "validation"
                            if row["split"] == "validation"
                            else (
                                "train_original211"
                                if row["image_id"] in old_ids
                                else "train_added789"
                            )
                        ),
                        object_index=record["object_index"],
                        fixed_proposal_id=proposal_id,
                        fixed_proposal=proposals[proposal_id].tolist(),
                        control_p3=float(control_scores[proposal_id, 3]),
                        shuffled_p3=float(scores[proposal_id, 3]),
                        control_best_proposal_iou=control["rpn_best_iou"],
                    )
                )
        records.extend(found)
        raw = {
            k: probe[k].numpy() for k in ["proposals", "logits", "scores", "decoded"]
        }
        raw.update(
            fixed_proposal_logits=logits.numpy(), fixed_proposal_scores=scores.numpy()
        )
        raw.update(
            fixed_proposals=proposals.numpy(),
            resized_hw=np.array(probe["resized_hw"]),
            original_hw=np.array(probe["original_hw"]),
        )
        for stage, values in probe["stages"].items():
            for key, value in values.items():
                raw[stage + "_" + key] = value.numpy()
        np.savez_compressed(raw_folder / stem, **raw)
        if row["split"] == "validation":
            with np.load(path.parent / stem) as saved:
                for key in ["boxes", "scores", "labels"]:
                    np.testing.assert_allclose(
                        saved[key],
                        probe["prediction"][key].numpy(),
                        rtol=1e-5,
                        atol=1e-6,
                    )
                assert np.array_equal(
                    saved["masks"], (probe["prediction"]["masks"][:, 0] >= 0.5).numpy()
                )
        if row["image_id"] in failure_ids or any(
            o["category_id"] == 3 for o in row["objects"]
        ):
            visual(output, "order_shuffle", row, probe)
        if (index + 1) % 20 == 0:
            print("ORDER_DIAGNOSTIC", index + 1, "/", len(rows), flush=True)
    assert state_digest(model) == before and sha256_file(path) == checkpoint_sha
    assert {(r["image_id"], r["object_index"]) for r in records} == set(control_by_key)
    dump(output / "objects.json", records)
    write_csv(output / "paired_fixed_regions.csv", paired)
    stats = []
    for tag, data in [("frozen_manifest", controls), (SHUFFLE, records)]:
        stats.extend(dict(policy=tag, **r) for r in grouped_records(data, old_ids))
    write_csv(output / "stages.csv", stats)
    dump(
        output / "receipt.json",
        dict(
            status="completed",
            images=len(rows),
            objects=len(records),
            fixed_class3_regions=len(paired),
            standard_forward_matches=True,
            validation_npz_matches=106,
            model_state_unchanged=True,
            checkpoint_sha256=checkpoint_sha,
            model_state_sha256=before,
            diagnostic_subsets_sha256=sha256_file(diagnostic_path),
            control_objects_sha256=sha256_file(
                parent / "seed42_train1000/objects.json"
            ),
            updates_audited=9000,
            config_only_change="order_policy",
            test_used=False,
            inference_gt_used=False,
            seconds=time.time() - started,
        ),
    )
    lines = [
        "# 逐轮顺序与类别3机制对照",
        "",
        "沿用此前90张train/106张validation诊断清单，分原211张与新增789张队列；两组均为种子42、同1000张、九轮9000次更新。以下覆盖为每GT独立候选匹配，不是AP。",
        "",
        "|顺序|队列|类别3 GT|RPN|回归框|分数筛选|最终框|最终mask|P3均值|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in stats:
        if r["category_id"] == 3:
            lines.append(
                f"|{r['policy']}|{r['cohort']}|{r['objects']}|{r['rpn_covered_50']}|{r['decoded_covered_50']}|{r['score_covered_50']}|{r['final_covered_50']}|{r['mask_covered_50']}|{r['p3_mean']:.5f}|"
            )
    lines += [
        "",
        "各模型最佳重叠RPN候选可能不同。另将固定顺序模型保存的全部RPN区域原坐标交给新分类头打分，再由评测侧选相同GT对应的同一区域；这组严格配对的分数见paired_fixed_regions.csv，未用于替换正式预测或AP。",
        "",
        "|同一固定区域队列|区域数|固定顺序P3|逐轮打乱P3|",
        "|---|---:|---:|---:|",
    ]
    for cohort in ["train_original211", "train_added789", "validation"]:
        group = [r for r in paired if r["cohort"] == cohort]
        lines.append(
            f"|{cohort}|{len(group)}|{np.mean([r['control_p3'] for r in group]):.5f}|{np.mean([r['shuffled_p3'] for r in group]):.5f}|"
        )
    lines += [
        "",
        "原固定顺序每轮末尾508张无类别3；本轮九个末尾间隔："
        + ", ".join(str(r["trailing_images_without_class3"]) for r in orders)
        + "。9000条实际更新、每轮完整排列、来源索引及游标已逐条核验。",
        "",
        "[逐阶段CSV](stages.csv) · [严格配对区域](paired_fixed_regions.csv) · [顺序审计](order_audit.json) · [不变性收据](receipt.json)",
        "",
        "单种子受控结果用于判断顺序假设，不能证明唯一根因；未改标、重采样、调整阈值或使用test。总体验收以主报告的固定第9轮为准。",
    ]
    (output / "progress.md").write_text("\n".join(lines) + "\n")
    html = [
        '<!doctype html><meta charset="utf-8"><title>Fixed failure examples</title>',
        "<h1>Fixed failure examples</h1><p>First four image IDs per score-ordered, one-to-one mask matching event. Extra predictions are not automatically duplicates or background errors.</p>",
    ]
    for reason, ids in failure_selection.items():
        html.append(f"<h2>{reason}</h2>")
        for image_id in ids:
            image = image_id.replace("/", "_") + ".png"
            html.append(
                f'<p>{image_id}</p><a href="visuals/{image}"><img src="visuals/{image}" style="max-width:100%"></a>'
            )
    (output / "failures.html").write_text("\n".join(html))
    print("ORDER_DIAGNOSTIC_FINISHED", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
