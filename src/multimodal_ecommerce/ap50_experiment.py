"""Bounded head training, seed replication and evidence-based development selection."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np

from multimodal_ecommerce.ap50_head import fit_head, rescore
from multimodal_ecommerce.grounded_scoring_report import _draw
from multimodal_ecommerce.grounded_segmentation import (
    digest,
    dump,
    iter_rows,
    load_prediction,
    save_prediction,
)
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file


def _read(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _features(root: Path, split: str) -> tuple:
    features, labels, targets, ids = {}, {}, [], []
    for row in iter_rows(root / "subsets" / (split + ".jsonl")):
        image_id = row["image_id"]
        path = root / "features" / split / (image_id.replace("/", "_") + ".npz")
        with np.load(path, allow_pickle=False) as data:
            features[image_id] = data["features"].copy()
            labels[image_id] = data["predicted_labels"].copy()
            if split == "train":
                targets.append(data["targets"].copy())
            elif "targets" in data.files:
                raise ValueError(
                    "Validation features must not contain training targets"
                )
        ids.append(image_id)
    if split == "train":
        return (
            np.concatenate([features[i] for i in ids]),
            np.concatenate([labels[i] for i in ids]),
            np.concatenate(targets),
        )
    return features, labels, None


def apply_compact(rows: list, features: dict, heads: dict, blend: float) -> list:
    """Generate score-only evaluation inputs from annotation-free head outputs.

    Args:
        rows: Fixed baseline compact arrays, with GT retained only by the evaluator.
        features: Image-ID mapped pixel-only features.
        heads: Upper/lower head checkpoints.
        blend: Frozen learned-score weight.

    Returns:
        Copied evaluation rows with unchanged geometry and dress scores.
    """
    output = []
    for row in rows:
        pred = dict(
            labels=np.asarray(row["labels"], int),
            scores=np.asarray(row["scores"], np.float32),
        )
        changed = rescore(pred, features[row["image_id"]], heads, blend)
        dress = pred["labels"] == 3
        if not np.array_equal(changed["scores"][dress], pred["scores"][dress]):
            raise ValueError("Dress scores changed")
        output.append(dict(row, scores=changed["scores"].tolist()))
    return output


def choose_heads(baseline: dict, evaluations: dict, settings: dict) -> dict:
    """Select each category only when the same architecture improves both seeds.

    Args:
        baseline: Unchanged H1 mask curves on the same development images.
        evaluations: Architecture/seed/category keyed measured results.
        settings: Frozen seeds and architecture order.

    Returns:
        Independent head choices, replication records and an upper-priority decision.
    """
    choices = {}
    checks = {}
    for category in ("1", "2"):
        options = []
        for architecture in settings["architectures"]:
            values = [
                evaluations[f"{architecture}_{seed}_{category}"]["per_class"][category][
                    "ap50"
                ]
                for seed in settings["seeds"]
            ]
            deltas = [v - baseline["per_class"][category]["ap50"] for v in values]
            checks[f"{architecture}_{category}"] = dict(
                ap50_by_seed=dict(zip(map(str, settings["seeds"]), values)),
                deltas=deltas,
                repeatable_gain=all(d > 0 for d in deltas),
            )
            if all(d > 0 for d in deltas):
                options.append((architecture, float(np.mean(values)), min(values)))
        if options:
            options.sort(
                key=lambda r: (-r[1], -r[2], settings["architectures"].index(r[0]))
            )
            choices[category] = options[0][0]
    return dict(
        selected_architectures=choices,
        replication_checks=checks,
        upper_improved_both_seeds="1" in choices,
        lower_improved_both_seeds="2" in choices,
        status="upper_candidate" if "1" in choices else "no_repeatable_upper_gain",
        export_seed=42,
        current_adopted_candidate="H1",
        automatic_adoption=False,
    )


def _export(root: Path, spec: dict, heads: dict, features: dict) -> None:
    rows = list(iter_rows(root / "subsets/validation.jsonl"))
    cfg = spec["config"]
    selected: list[str] = []
    for row in sorted(rows, key=lambda r: r["image_id"]):
        stem = row["image_id"].replace("/", "_")
        original = load_prediction(
            Path(cfg["development_predictions"]) / "predictions" / (stem + ".npz")
        )
        pred = rescore(original, features[row["image_id"]], heads, cfg["score_blend"])
        destination = root / "candidate/predictions" / (stem + ".npz")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            save_prediction(destination, pred, (row["height"], row["width"]))
        else:
            previous = load_prediction(destination)
            if not np.array_equal(
                previous["scores"], pred["scores"]
            ) or not np.array_equal(previous["masks"], pred["masks"]):
                raise ValueError("Committed candidate differs")
        dump(
            destination.with_suffix(".json"),
            dict(
                image_id=row["image_id"],
                study_sha256=digest(spec),
                prediction_sha256=sha256_file(destination),
                base_prediction_sha256=spec["validation_predictions"][row["image_id"]],
                geometry_and_labels_unchanged=True,
                dress_scores_unchanged=True,
                gt_used_in_scoring=False,
            ),
        )
        if len(selected) < 6 and not np.array_equal(pred["scores"], original["scores"]):
            _draw(
                row,
                [("H1 original scores", original), ("AP50 head scores", pred)],
                root / "cases" / (stem + ".png"),
            )
            selected.append(row["image_id"])
    dump(
        root / "cases/selection.json",
        dict(
            rule="first six image IDs with changed scores; fixed geometry",
            image_ids=selected,
        ),
    )


def train_and_evaluate(root: Path, spec: dict) -> dict:
    """Fit eight bounded heads, replicate class gains and export one candidate.

    Args:
        root: Independent experiment directory.
        spec: Frozen settings and data identities.

    Returns:
        Development decision; the currently adopted runtime remains unchanged.
    """
    import torch

    cfg = spec["config"]
    x, labels, y = _features(root, "train")
    features, val_labels, _ = _features(root, "validation")
    compact = _read(cfg["development_compact"])["H1"]
    for row in compact:
        if not np.array_equal(val_labels[row["image_id"]], row["labels"]):
            raise ValueError("Validation instance order changed")
    baseline = evaluate_curves(compact, "mask_ious")
    if baseline != _read(cfg["development_curves"])["H1"]["mask_ious"]:
        raise ValueError("H1 baseline replay changed")
    train_hash = sha256_file(root / "train_feature_hashes.json")
    checkpoints = {}
    evaluations = {}
    counts = {}
    for category in ("1", "2"):
        selected = labels == int(category)
        positives = int(y[selected].sum())
        negatives = int(selected.sum()) - positives
        if min(positives, negatives) < cfg["minimum_positive_and_negative"]:
            raise ValueError("Insufficient fixed positive/negative train candidates")
        counts[category] = dict(
            positive=positives, negative=negatives, instances=int(selected.sum())
        )
        for architecture in cfg["architectures"]:
            for seed in cfg["seeds"]:
                key = f"{architecture}_{seed}_{category}"
                identity = digest(
                    dict(
                        study=digest(spec),
                        train_features=train_hash,
                        category=category,
                        architecture=architecture,
                        seed=seed,
                    )
                )
                path = root / "checkpoints" / (key + ".pt")
                if path.exists():
                    receipt = _read(path.with_suffix(".json"))
                    if (
                        receipt["identity_sha256"] != identity
                        or sha256_file(path) != receipt["checkpoint_sha256"]
                    ):
                        raise ValueError("Head checkpoint identity changed")
                    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                else:
                    checkpoint = fit_head(
                        x[selected],
                        y[selected],
                        dict(
                            cfg, architecture=architecture, seed=seed, category=category
                        ),
                    )
                    checkpoint["training_identity"] = identity
                    path.parent.mkdir(exist_ok=True)
                    temporary = path.with_suffix(".tmp.pt")
                    torch.save(checkpoint, temporary)
                    os.replace(temporary, path)
                    dump(
                        path.with_suffix(".json"),
                        dict(
                            identity_sha256=identity,
                            checkpoint_sha256=sha256_file(path),
                            training_split="official_train_only",
                            train_feature_hashes_sha256=train_hash,
                            losses=checkpoint["losses"],
                            training_instances=checkpoint["training_instances"],
                            positive_instances=checkpoint["positive_instances"],
                            seconds=checkpoint["seconds"],
                        ),
                    )
                if checkpoint["training_identity"] != identity:
                    raise ValueError("Head contents differ from checkpoint receipt")
                checkpoints[key] = checkpoint
                changed = apply_compact(
                    compact, features, {category: checkpoint}, cfg["score_blend"]
                )
                evaluations[key] = evaluate_curves(changed, "mask_ious")
                dump(root / "evaluations" / (key + ".json"), evaluations[key])
                print(
                    "HEAD",
                    key,
                    "AP50",
                    evaluations[key]["per_class"][category]["ap50"],
                    "loss",
                    checkpoint["losses"][0],
                    checkpoint["losses"][-1],
                    flush=True,
                )
    decision = choose_heads(baseline, evaluations, cfg)
    chosen = {
        category: checkpoints[f"{architecture}_42_{category}"]
        for category, architecture in decision["selected_architectures"].items()
    }
    final = evaluate_curves(
        apply_compact(compact, features, chosen, cfg["score_blend"]), "mask_ious"
    )
    if final["per_class"]["3"] != baseline["per_class"]["3"]:
        raise ValueError("Dress metrics changed")
    dump(root / "baseline.json", baseline)
    dump(root / "candidate_metrics.json", final)
    dump(root / "training_counts.json", counts)
    dump(root / "decision.json", decision)
    if decision["upper_improved_both_seeds"]:
        paths = {
            category: root / "checkpoints" / f"{architecture}_42_{category}.pt"
            for category, architecture in decision["selected_architectures"].items()
        }
        dump(
            root / "candidate_heads.json",
            dict(
                study_sha256=digest(spec),
                selection_config=cfg["selection"],
                selection_sha256=spec["files"][cfg["selection"]],
                blend=cfg["score_blend"],
                heads={
                    c: dict(path=str(p), sha256=sha256_file(p))
                    for c, p in paths.items()
                },
                purpose="development_candidate_not_adopted",
                gt_required_at_inference=False,
            ),
        )
        _export(root, spec, chosen, features)
        from multimodal_ecommerce.mask_mode_analysis import paired_bootstrap

        dump(
            root / "bootstrap.json",
            paired_bootstrap(
                compact,
                apply_compact(compact, features, chosen, cfg["score_blend"]),
                dict(bootstrap_seed=42, bootstrap_repetitions=200),
            ),
        )
    return decision["status"]


def write_report(root: Path) -> None:
    """Write actual training and same-image AP50 results with explicit limitations.

    Args:
        root: Experiment artifact directory.
    """
    state = (
        _read(root / "state.json")
        if (root / "state.json").exists()
        else dict(status="prepared", stage="prepared")
    )
    lines = [
        "# 模块三：上装AP50优先的轻量评分训练",
        "",
        f"当前状态：`{state['status']}`；阶段：`{state.get('stage', 'failed')}`。",
        "",
        "保留当前HQ-only，冻结GroundingDINO与HQ-SAM。只训练上装、下装各自的小评分头；连衣裙分支与所有框、类别、mask、候选集合不变，不重做NMS。训练目标为同类mask IoU≥0.5，使用真实train标注；GT不进入推理接口。",
        "",
        "固定512张官方train，排除整个官方validation的重复像素。特征为现成十短语分数、检测分数、原生质量分、框/mask形状和区域颜色，未额外提取大模型嵌入或下载权重。此为轻量特征基线，不宣称复现Mask Scoring R-CNN的全部结构。",
        "",
        "固定linear/MLP16两种头、种子42/7、各100轮，所有归一化与优化器参数只在train拟合。预测分数固定为0.5原检测分数＋0.5学习概率，不在validation拟合混合权重。不要求九项同时提高，也不要求恢复旧5000图AP50；同一500图H1是唯一比较基线。",
    ]
    if (root / "decision.json").exists():
        decision = _read(root / "decision.json")
        baseline = _read(root / "baseline.json")
        candidate = _read(root / "candidate_metrics.json")
        lines += [
            "",
            "## 固定500图结果",
            "",
            "|类别|指标|原H1|评分候选|变化（百分点）|",
            "|---|---|---:|---:|---:|",
        ]
        with (root / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["category", "metric", "H1", "candidate", "delta"])
            for category, name in (("1", "上装"), ("2", "下装"), ("3", "连衣裙")):
                for metric in ("ap", "ap50", "ap75"):
                    b, a = (
                        baseline["per_class"][category][metric],
                        candidate["per_class"][category][metric],
                    )
                    lines.append(f"|{name}|{metric}|{b:.2%}|{a:.2%}|{(a-b)*100:+.4f}|")
                    writer.writerow([category, metric, b, a, a - b])
        lines += [
            "",
            f"结果：`{decision['status']}`。每类只有同一头型在两个种子均提高AP50才保留；按两种子平均AP50、最弱种子AP50、简单头优先选型。导出固定种子42，不挑最好种子。",
            "",
            "当前正式采用仍为H1，本轮不自动改采用配置。其他AP/AP75完整报告，若有取舍必须单列；独立1000图和test未使用，开发结果不等于独立验收。",
            "",
            "## 两种子复验",
            "",
            "|类别/头型|种子42 AP50|种子7 AP50|两次都提高|",
            "|---|---:|---:|---|",
        ]
        for key, value in decision["replication_checks"].items():
            lines.append(
                f"|{key}|{value['ap50_by_seed']['42']:.2%}|{value['ap50_by_seed']['7']:.2%}|{value['repeatable_gain']}|"
            )
        lines += [
            "",
            "完整损失、实例数量和训练耗时见`checkpoints/*.json`与`training_counts.json`，模型、优化器、随机状态和训练身份保存于checkpoint；训练数据与预测按图像提交哈希收据，可恢复运行。",
        ]
    lines += [
        "",
        "两个随机种子仅检查训练随机性，不代表独立数据集泛化；若导出上装候选，另报告200次按图配对区间（bootstrap.json），不将其作为独立验收或重新调参数的依据。",
        "",
        "评分不能补回未检出的目标，也不直接纠正类别。本轮不追加词表、改分辨率或训练大模型，不租GPU、不运行SAM 3、不上传GitHub。若没有复验通过的上装提升，保留原H1，交付负结果，不扩大数据或调门槛宣称成功。",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
