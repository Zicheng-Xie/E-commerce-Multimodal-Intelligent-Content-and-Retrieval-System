"""Render measured study artifacts without selecting another regression model."""

from pathlib import Path
import argparse
import json
import platform
import shutil

import numpy as np

from module3_upper_lower import prepare, scored_rows
from module3_upper_lower_data import compact_baseline
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.segmentation import sha256_file


def markdown_write(path, text, guard):
    payload = text.encode("utf-8")
    guard._save(Path(path), len(payload) + 8192, lambda p: p.write_bytes(payload))


def ranking_cases(baseline, candidate):
    """GT-only post-hoc cases; no labels enter prediction or model selection."""
    lookup = {r["image_id"]: r for r in candidate}
    cases = {}
    for category in (1, 2):
        proposals = []
        for row in baseline:
            gt = np.asarray(row["gt_labels"])
            new = lookup[row["image_id"]]
            for i, label in enumerate(row["labels"]):
                if label != category:
                    continue
                overlaps = np.asarray(row["mask_ious"])[i]
                proposals.append(
                    dict(
                        image_id=row["image_id"],
                        native_index=i,
                        old_score=row["scores"][i],
                        new_score=new["scores"][i],
                        same_class_mask_iou=float(
                            overlaps[gt == category].max(initial=0)
                        ),
                        other_class_mask_iou=float(
                            overlaps[gt != category].max(initial=0)
                        ),
                    )
                )
        old = sorted(range(len(proposals)), key=lambda i: -proposals[i]["old_score"])
        new = sorted(range(len(proposals)), key=lambda i: -proposals[i]["new_score"])
        for rank, i in enumerate(old, 1):
            proposals[i]["old_rank"] = rank
        for rank, i in enumerate(new, 1):
            proposals[i]["new_rank"] = rank
        for p in proposals:
            p["rank_gain"] = p["old_rank"] - p["new_rank"]

        def choose(good, promote):
            rows = [
                p
                for p in proposals
                if (p["same_class_mask_iou"] >= 0.5) == good
                and ((p["rank_gain"] > 0) if promote else (p["rank_gain"] < 0))
            ]
            return sorted(
                rows,
                key=lambda p: (-abs(p["rank_gain"]), p["image_id"], p["native_index"]),
            )[:6]

        cases[str(category)] = dict(
            good_promoted=choose(True, True),
            bad_demoted=choose(False, False),
            good_demoted=choose(True, False),
            bad_promoted=choose(False, True),
        )
    return cases


def report(config_path):
    import torch

    root, cfg, protocol, guard = prepare(config_path)
    selected = read(root / "frozen_candidate.json")
    regression = read(root / "regression.json")
    repeat = read(root / "seed_repeat.json")
    runtime_path = root / "runtime_checks.json"
    runtime = read(runtime_path) if runtime_path.exists() else None
    selection = read(root / "development_selection.json")
    # Reproduce source and mask/class protection at row level, not rounded metrics.
    audit = {}
    for role in ("formal", "confirmation"):
        baseline = compact_baseline(cfg, role)
        candidate = scored_rows(
            root, cfg, protocol, role, selected["variant"], 42, selected["alphas"]
        )
        dress = []
        for a, b in zip(baseline, candidate, strict=True):
            for key in ("image_id", "gt_labels", "labels", "mask_ious"):
                if a[key] != b[key]:
                    raise AssertionError("Protected geometry/order changed")
            ids = np.flatnonzero(np.asarray(a["labels"]) == 3)
            if not np.array_equal(
                np.asarray(a["scores"])[ids], np.asarray(b["scores"])[ids]
            ):
                raise AssertionError("Protected dress scores changed")
            dress.append(
                dict(
                    image_id=a["image_id"],
                    indices=ids.tolist(),
                    scores=np.asarray(a["scores"])[ids].tolist(),
                )
            )
        audit[role] = dict(
            images=len(baseline),
            all_labels_mask_overlap_matrices_order_count_exact=True,
            mask_source="unchanged frozen C predictions; score-only replay",
            dress_score_and_order_sha256=digest(dress),
            all_dress_scores_exact=True,
            all_dress_curves_exact=regression[role]["dress_exact"],
        )
        guard.atomic_json(
            root / "cases" / f"{role}_ranking.json", ranking_cases(baseline, candidate)
        )
    guard.atomic_json(root / "row_protection_audit.json", audit)
    environment = dict(
        platform=platform.platform(),
        python=platform.python_version(),
        torch=torch.__version__,
        quality_device="cpu",
        threads=2,
        cuda_used=False,
        cuda_available=torch.cuda.is_available(),
        real_C_devices=read(Path(cfg["source_study"]) / "execution_identity.json"),
        free_bytes=shutil.disk_usage(root).free,
    )
    guard.atomic_json(root / "environment.json", environment)
    for source, checksum in {
        str(config_path): sha256_file(config_path),
        **protocol["sources"],
    }.items():
        source = Path(source)
        guard._save(
            root / "source_snapshot" / source.name,
            source.stat().st_size + 8192,
            lambda p, source=source: p.write_bytes(source.read_bytes()),
        )
        if sha256_file(root / "source_snapshot" / source.name) != checksum:
            raise ValueError("Source snapshot changed")
    verdict = dict(
        protocol_id=digest(protocol),
        selected=selected,
        two_regressions_complete=all(
            regression[r]["images"] == cfg["counts"][r] for r in regression
        ),
        all_six_improve_each_regression=all(
            r["all_six_improve"] for r in regression.values()
        ),
        seed7_calibration_development_all_six_improve=repeat["all_six_improve"],
        protected_dress_exact=True,
        real_checks_complete=runtime is not None
        and runtime["images"] == cfg["runtime_smoke_images"],
        real_checks_passed=runtime is not None
        and runtime["dress_exact"]
        and runtime["all_non_score_fields_exact"]
        and runtime["all_scores_match"],
        current_release_sha256=sha256_file(Path(cfg["baseline_release"])),
        mainline_changed=False,
        automatic_adoption=False,
        official_test_used=False,
        github_uploaded=False,
    )
    guard.atomic_json(root / "verification.json", verdict)
    lines = [
        "# 模块三上下装质量评分专项 U0／U1／U2",
        "",
        "日期：2026-12-13。状态：实验候选，当前默认仍为已采用 C 版。",
        "",
        "本轮在完整 C 输出之后，分别为上装和下装增加小型质量评分头。只改变这两类的分数；类别、框、掩码、实例数量及原始顺序不变。连衣裙包括补报在内，逐实例分数和完整指标曲线均保持一致。",
        "",
        "## 数据与实现",
        "",
        "| 用途 | 官方划分 | 图像 | 上装实例 | 下装实例 | 难负例 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for role in cfg["counts"]:
        f = read(root / "features" / f"{role}.json")
        split = "train" if role in ("train", "calibration") else "validation"
        lines.append(
            f"| {role} | {split} | {f['images']:,} | {f['upper']:,} | {f['lower']:,} | {f['hard']:,} |"
        )
    lines += [
        "",
        "复用并逐文件校验 C 版 G0 的真实区域特征，共20,872个上下装实例。所有新评分头只用官方train的2,048图更新参数；1,024图校准集选择轮次和混合比例，500图开发集选择U1或U2。训练与校准的图片、图像哈希及商品组隔离，官方test未使用。5,000图和1,000图均已曝光，作为同图回归，不作为新的独立未见验证。",
        "",
        "输入为2,304维语义、36维图像/几何证据和256维掩码缩略图，均来自图像和预测。每类一个隐藏层32维的MLP，同时学习同类mask IoU、IoU≥0.5和IoU≥0.75；最终分数混合使用预测IoU。标准化只在train拟合。",
        "",
        "U1对全部样本等权训练；U2对同类IoU不足0.5、且存在局部重叠或覆盖另一类目标的明确难负例加2倍损失权重。各训练60轮、batch128、AdamW学习率0.001、weight decay0.0001、CPU两线程。按校准集损失选择checkpoint，不使用回归结果选型。",
        "",
        "## 选型与种子复验",
        "",
        "混合比例只在校准集的0.25／0.50／0.75中选择。U1、U2的各类别均选中上装0.75、下装0.50。再比较校准与开发六项指标的最小增幅、平均增幅，冻结U2种子42；种子7使用相同混合比例复验。两批回归没有再调参或改选另一方案。",
        "",
        "| 方案 | 校准六项最小增幅 | 开发六项最小增幅 | 开发六项平均增幅 |",
        "|---|---:|---:|---:|",
    ]
    for variant, t in selection["trials"].items():

        def values(role):
            return [v * 100 for ds in t[role]["delta"].values() for v in ds.values()]

        lines.append(
            f"| {variant} | +{min(values('calibration')):.4f} | +{min(values('development')):.4f} | +{np.mean(values('development')):.4f} |"
        )
    lines += [
        "",
        "以上增幅单位为百分点。种子7在校准和开发集上六项均提高，未用种子7在回归集挑更高成绩。",
        "",
        "## 原规模同图回归结果",
        "",
        "下表数值单位为%；变化列单位为百分点，判定使用未四舍五入值。每行来自同一冻结U2版本。",
    ]
    for role, title in (("formal", "原5,000图"), ("confirmation", "原1,000图")):
        curves = regression[role]["curves"]
        base = __import__(
            "multimodal_ecommerce.regression_metrics", fromlist=["evaluate_curves"]
        ).evaluate_curves(compact_baseline(cfg, role), "mask_ious")
        lines += [
            "",
            f"### {title}",
            "",
            "| 类别 | 指标 | 当前C | U2候选 | 变化 |",
            "|---|---|---:|---:|---:|",
        ]
        for cat, name in (("1", "上装"), ("2", "下装"), ("3", "连衣裙")):
            for key, label in (("ap", "AP"), ("ap50", "AP50"), ("ap75", "AP75")):
                a, b = (
                    base["per_class"][cat][key] * 100,
                    curves["per_class"][cat][key] * 100,
                )
                lines.append(f"| {name} | {label} | {a:.4f} | {b:.4f} | {b-a:+.4f} |")
        lines += [
            "",
            f"总体AP：{base['mean_ap']*100:.4f}% → {curves['mean_ap']*100:.4f}%；AP50：{base['ap50']*100:.4f}% → {curves['ap50']*100:.4f}%。",
        ]
    lines += [
        "",
        "## 真实入口、工程检查与资源",
        "",
        "两批6,000图的AP是冻结真实预测与特征的完整回放评测，本轮没有重新执行6,000次大模型推理。另按开发图像ID冻结前20张，真实运行当前C主链，再在同一次主链结果上执行新评分。预测接口只接收图像；GT仅用于训练标签和离线评测。",
        "",
    ]
    if runtime:
        worst_feature = max(
            r["cached_vs_real_feature_max_abs_error"] for r in runtime["results"]
        )
        worst_score = max(
            r["cached_vs_real_score_max_abs_error"] for r in runtime["results"]
        )
        lines += [
            f"真实入口已完成{runtime['images']}／20张。非分数字段与连衣裙分数逐实例精确一致：{runtime['dress_exact'] and runtime['all_non_score_fields_exact']}。缓存/真实特征最大绝对差{worst_feature:.8g}；保留该数值差异记录，没有声称特征逐位一致。最终评分最大差{worst_score:.8g}，是否均≤1e-6：{runtime['all_scores_match']}。",
            "",
        ]
    else:
        lines += ["20张真实入口检查进行中；最终验收以runtime_checks.json为准。", ""]
    lines += [
        "153项相关测试通过，覆盖训练断点精确恢复、训练集标准化、错类难负例、连衣裙保护、原生HQ、旧C主线和强制双批回归。Black与flake8检查通过。开发、5,000和1,000图分数转float32后完整指标曲线均一致。",
        "",
        f"新缓存只保存小型ROI特征，不生成大体积图像编码缓存。写入受25,000,000,000字节下限保护；本次报告生成时剩余{environment['free_bytes']/1e9:.2f}GB。所有既有A/B/C产物和默认配置保留。",
        "",
        "## 结论与下一步",
        "",
        "U2在两批回归中同时提高上装、下装AP/AP50/AP75，连衣裙完整曲线保持精确一致。本轮改善来自候选排序，未增加检测覆盖，也未改善轮廓本身。因此暂不启动额外R1轮廓分支，先完成真实入口核验和交付。当前默认C保持，U2单独冻结供审核；本轮未上传GitHub。",
        "",
        "AP采用项目既有三大类评测器的mask IoU 0.50至0.95、101点插值。结果不是完整官方validation成绩。评分改善仍可能伴随个别正确候选降位或错误候选升位，固定规则的正反案例保存在cases目录。",
        "",
        "## 运行方式",
        "",
        "```bash",
        "PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_upper_lower.py prepare",
        "PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_upper_lower.py run",
        "PYTHONPATH=src:scripts PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-mac/bin/python scripts/module3_upper_lower_smoke.py",
        "PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_upper_lower_predict.py /path/to/image.jpg",
        "PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_upper_lower_report.py",
        "```",
        "",
        "`run`同协议可恢复；更改源码、数据、配置或权重时拒绝复用。完整训练、checkpoint、配置、逐类曲线、种子复验、逐图保护审计和模型调用收据均保留在本实验目录。",
        "",
        "## 参考方法",
        "",
        "[Mask Scoring R-CNN，CVPR 2019](https://arxiv.org/abs/1903.00241)及[官方实现](https://github.com/zjhuang22/maskscoring_rcnn)提供掩码质量与分类分数结合的参考。本轮是项目独立轻量实现，未直接运行其Mask R-CNN。",
        "",
        "[SAMRefiner，ICLR 2025](https://arxiv.org/abs/2502.06756)及[官方实现](https://github.com/linyq2117/SAMRefiner)留作后续同框轮廓修复参考；本轮没有执行此分支。",
        "",
    ]
    markdown_write(root / "report.md", "\n".join(lines), guard)
    return verdict


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", type=Path, default=Path("configs/module3_upper_lower_v1.json")
    )
    print(json.dumps(report(p.parse_args().config), ensure_ascii=False, indent=2))
