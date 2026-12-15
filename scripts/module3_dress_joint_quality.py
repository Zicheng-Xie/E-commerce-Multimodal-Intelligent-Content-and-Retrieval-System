"""Local CPU/MPS joint dress-quality experiments; never modifies the default."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import uuid

import numpy as np

from module3_grounded_prompt import exclusive
from module3_joint_data import JointCapture, collect, quality_arrays
from module3_joint_evaluation import evaluate
from module3_joint_protocol import (
    BudgetLedger,
    choose_candidate,
    choose_threshold,
    freeze_json,
    prepare_protocol,
    regression_acceptance,
    validate_protocol,
)
from module3_semantic_v3_data import Data
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import digest, gt_arrays, mapped_row
from multimodal_ecommerce.segmentation import sha256_file

CONFIG = Path("configs/module3_dress_joint_quality_v1.json")
ROOT = Path("artifacts/module3_dress_joint_quality_v1")
METRICS = ("ap", "ap50", "ap75")


def status(stage, **fields):
    atomic_json(
        ROOT / "progress.json",
        dict(stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(), **fields),
    )
    print("JOINT_STAGE", stage, fields, flush=True)


def execution(protocol):
    benchmark = read(ROOT / "benchmark.json")
    if benchmark.get("selected_device") not in ("cpu", "mps"):
        raise ValueError("A measured local CPU/MPS device selection is required")
    value = dict(
        protocol_sha256=digest(protocol),
        benchmark_sha256=sha256_file(ROOT / "benchmark.json"),
        sam_device=benchmark["selected_device"],
        lora_device=benchmark.get("lora_device", "cpu"),
        semantic_device="cpu",
        quality_device="cpu",
    )
    freeze_json(ROOT / "execution_identity.json", value)
    return value, digest(value)


@contextmanager
def measured(ledger, phase, device, stage):
    with ledger.measure(phase, device, stage + "-" + uuid.uuid4().hex):
        yield


def capture_role(
    config,
    protocol_id,
    ledger,
    role,
    arm,
    device,
    lora_checkpoint=None,
    feature_root=ROOT,
):
    phase = "regression" if role in ("formal", "confirmation") else "features"
    status("capture", role=role, arm=arm, device=device)
    with measured(ledger, phase, device, f"capture-{arm}-{role}"):
        return collect(
            feature_root,
            config,
            protocol_id,
            role,
            arm,
            device=device,
            lora_checkpoint=lora_checkpoint,
        )


def quality_model(config, protocol_id, ledger, arm, seed, feature_root=ROOT):
    from multimodal_ecommerce.dress_joint_quality import DEFAULTS, fit_quality

    status("train_quality", arm=arm, seed=seed)
    with measured(ledger, "training", "cpu", f"quality-{arm}-{seed}"):
        x, y = quality_arrays(feature_root, arm, "train", protocol_id)
        cx, cy = quality_arrays(feature_root, arm, "calibration", protocol_id)
        path = ROOT / "models" / f"{arm}_{seed}.pt"
        settings = {k: v for k, v in config["quality"].items() if k in DEFAULTS}
        result = fit_quality(
            x,
            y,
            cx,
            cy,
            settings,
            path,
            seed,
            dict(
                protocol_id=protocol_id,
                arm=arm,
                train_role="train",
                calibration_role="calibration",
            ),
            resume=path.with_name(path.stem + ".last.pt").exists(),
        )
    if result["status"] != "complete":
        raise RuntimeError("Quality training remains incomplete")
    return path


def train_adaptation(config, protocol_id, ledger, device, seed):
    """Supervised native prompts stay strictly inside the frozen official train."""
    import torch
    from PIL import Image
    from multimodal_ecommerce.dress_joint_refinement import cache_image, train_lora

    data = Data()
    models = JointCapture(config, device)
    cache_root = ROOT / "lora_embeddings"
    cache_root.mkdir(exist_ok=True)
    samples = []
    rows = {r["image_id"]: r for r in data.rows("train")}
    try:
        status("prepare_lora_samples", seed=seed, device=device)
        with measured(ledger, "features", device, f"lora-embeddings-{seed}"):
            predictor = models.native()
            for record in data.records("train"):
                gt_labels = np.asarray(record["gt_labels"])
                if not np.any(gt_labels == 3):
                    continue
                n = record["native_count"]
                overlap = np.asarray(record["mask_ious"], float).reshape(
                    n, len(gt_labels)
                )
                chosen = []
                for target in np.flatnonzero(gt_labels == 3):
                    source = int(np.argmax(overlap[:, target])) if n else None
                    if source is not None and overlap[source, target] >= 0.1:
                        chosen.append((source, int(target)))
                if not chosen:
                    continue
                row = rows[record["image_id"]]
                _, _, current, *_ = data.load("train", row)
                cache_path = cache_root / (record["image_id"].replace("/", "_") + ".pt")
                cache_identity = dict(
                    protocol_id=protocol_id,
                    image_sha256=row["image_sha256"],
                    sam_weight_sha256=sha256_file(
                        Path(models.base["sam_path"]) / "sam_hq_vit_b.pth"
                    ),
                )
                if cache_path.exists():
                    stored = torch.load(
                        cache_path, map_location="cpu", weights_only=False
                    )
                    if stored["identity"] != cache_identity:
                        raise ValueError("Frozen encoder cache changed")
                    cache = stored["cache"]
                else:
                    with Image.open(row["image_path"]) as im:
                        pixels = np.asarray(im.convert("RGB"))
                    cache = cache_image(predictor, pixels)
                    temp = cache_path.with_suffix(".tmp")
                    torch.save(dict(identity=cache_identity, cache=cache), temp)
                    temp.replace(cache_path)
                _, gt_masks, _ = gt_arrays(mapped_row(row))
                for source, target in chosen:
                    samples.append(
                        dict(
                            split="train",
                            sample_id=f"{record['image_id']}#{source}:{target}",
                            encoder_cache=cache,
                            boxes=current["boxes"][source : source + 1],
                            target=gt_masks[target],
                            cache_sha256=sha256_file(cache_path),
                        )
                    )
        if not samples:
            raise ValueError("No actual train masks available for adaptation")
        sample_receipt = dict(
            images=len({s["encoder_cache"]["image_sha256"] for s in samples}),
            samples=len(samples),
            ids=[s["sample_id"] for s in samples],
            protocol_id=protocol_id,
        )
        freeze_json(ROOT / "lora_samples.json", sample_receipt)
        cfg = {
            k: v
            for k, v in config["lora"].items()
            if k not in ("seeds", "gradient_accumulation")
        }
        cfg.update(
            seed=seed,
            grad_accum=config["lora"]["gradient_accumulation"],
            max_seconds=None,
        )
        folder = ROOT / "models" / f"lora_{seed}"

        class Budget:
            def remaining_seconds(self):
                return ledger.remaining_seconds("training")

            def consume(self, seconds, stage="lora_training"):
                ledger.charge(
                    "training", seconds, device, stage + "-" + uuid.uuid4().hex
                )

        status("train_lora", seed=seed, samples=len(samples), device=device)
        result = train_lora(
            predictor,
            samples,
            folder,
            cfg,
            dict(protocol_id=protocol_id, samples_sha256=digest(sample_receipt)),
            resume=(folder / "last.pt").exists(),
            budget=Budget(),
        )
        if result["status"] not in ("complete", "update_limit_reached"):
            raise RuntimeError("LoRA remains incomplete: " + result["status"])
        return folder / "last.pt"
    finally:
        models.close()
        data.close()


def develop(
    config,
    protocol,
    protocol_id,
    ledger,
    arm,
    checkpoint,
    seed=42,
    feature_root=ROOT,
    threshold=None,
):
    status("calibrate", arm=arm, seed=seed)
    with measured(ledger, "develop", "cpu", f"calibrate-{arm}-{seed}"):
        cal = evaluate(
            feature_root,
            config,
            protocol_id,
            "calibration",
            arm,
            checkpoint,
            config["admission_thresholds"] if threshold is None else [threshold],
            seed,
        )
        if threshold is None:
            choice = choose_threshold(
                cal["results"], protocol["historical_envelopes"]["calibration"]
            )
        else:
            from module3_joint_protocol import selection_checks

            passed = selection_checks(
                cal["results"][str(threshold)],
                protocol["historical_envelopes"]["calibration"],
            )
            choice = dict(
                threshold=threshold if passed["eligible"] else None,
                fixed_seed42_threshold=threshold,
                checks=passed,
            )
        atomic_json(ROOT / f"{arm}_{seed}_threshold.json", choice)
        if choice["threshold"] is None:
            return None, None, choice
        dev = evaluate(
            feature_root,
            config,
            protocol_id,
            "development",
            arm,
            checkpoint,
            [choice["threshold"]],
            seed,
        )
    return (
        cal["results"][str(choice["threshold"])],
        dev["results"][str(choice["threshold"])],
        choice,
    )


def report():
    lines = [
        "# 连衣裙完整掩码质量与修复实验（本机CPU/MPS）",
        "",
        "当前默认expanded_2保持不变。数据采用原train2048、校准1024、开发500、回归5000／1000清单。CUDA与外部GPU已按用户修正移出本轮，计算收据使用本机实际耗时。",
        "",
    ]
    progress = (
        read(ROOT / "progress.json")
        if (ROOT / "progress.json").exists()
        else dict(stage="prepared")
    )
    lines += ["当前状态：`" + progress["stage"] + "`。", ""]
    benchmark = ROOT / "benchmark.json"
    if benchmark.exists():
        b = read(benchmark)
        lines += [
            f"实测分割设备选择：{b.get('selected_device')}；LoRA可行性：{b.get('lora_feasible')}。",
            "",
        ]
    for arm in config_arms():
        for role in ("train", "calibration", "development", "formal", "confirmation"):
            p = ROOT / f"{arm}_{role}_features.json"
            if p.exists():
                v = read(p)
                lines.append(
                    f"- {arm} {role}：{v['images']}/{v['expected_images']}图，特征{v['feature_rows']}条，完整：{v['complete']}。"
                )
    selection = ROOT / "frozen_candidate.json"
    if selection.exists():
        lines += ["", f"冻结候选：`{read(selection).get('candidate')}`。", ""]
    for role in ("formal", "confirmation"):
        if not selection.exists():
            break
        f = read(selection)
        p = ROOT / "evaluation" / f"{f['candidate']}_{role}_42.json"
        if not p.exists():
            continue
        r = read(p)["results"][str(f["threshold"])]
        m = r["curves"]["per_class"]["3"]
        lines += [
            f"{role}：连衣裙AP／AP50／AP75＝{m['ap']*100:.4f}%／{m['ap50']*100:.4f}%／{m['ap75']*100:.4f}%。",
            "",
        ]
    lines += [
        "",
        "不把单元测试、梯度试跑或部分特征清单当作完整效果。两批回归均已曝光，未运行的指标保持待测。原生上下装逐实例保护；GT仅用于监督与独立评测。未使用官方test、未上传GitHub、未自动采用新方案。",
        "",
    ]
    (ROOT / "report.md").write_text("\n".join(lines), encoding="utf-8")


def config_arms():
    return read(CONFIG)["arms"]


def run(protocol, config):
    run_config, protocol_id = execution(protocol)
    device = run_config["sam_device"]
    ledger = BudgetLedger(ROOT, config["local_budget_hours"])
    benchmark = read(ROOT / "benchmark.json")
    calibration = {}
    development = {}
    choices = {}
    unavailable = {}
    for arm in config["arms"]:
        lora = None
        if arm == "C":
            if not benchmark.get("lora_feasible", False):
                unavailable[arm] = "Real local gradient/throughput pilot did not pass"
                atomic_json(ROOT / "unavailable_arms.json", unavailable)
                continue
            lora = train_adaptation(
                config, protocol_id, ledger, run_config["lora_device"], 42
            )
        for role in ("train", "calibration", "development"):
            capture_role(config, protocol_id, ledger, role, arm, device, lora)
            report()
        checkpoint = quality_model(config, protocol_id, ledger, arm, 42)
        cal, dev, choice = develop(
            config, protocol, protocol_id, ledger, arm, checkpoint
        )
        choices[arm] = choice
        if cal is not None:
            calibration[arm] = cal
            development[arm] = dev
        else:
            unavailable[arm] = (
                "No declared calibration threshold passed history/protection conditions"
            )
        report()
    selection = choose_candidate(
        development,
        calibration,
        protocol["historical_envelopes"],
        unavailable_arms=unavailable,
    )
    atomic_json(ROOT / "development_selection.json", selection)
    candidate = selection.get("candidate", selection.get("selected"))
    if not candidate:
        status(
            "no_development_candidate_passed",
            status="complete",
            unavailable=unavailable,
        )
        report()
        return
    threshold = choices[candidate]["threshold"]
    # Repeat quality training with seed7; it may veto, never pick a higher-scoring seed.
    repeat_root = ROOT
    if candidate == "C":
        repeat_lora = train_adaptation(
            config, protocol_id, ledger, run_config["lora_device"], 7
        )
        repeat_root = ROOT / "seed7"
        for role in ("train", "calibration", "development"):
            capture_role(
                config,
                protocol_id,
                ledger,
                role,
                candidate,
                device,
                repeat_lora,
                feature_root=repeat_root,
            )
    repeated = quality_model(
        config, protocol_id, ledger, candidate, 7, feature_root=repeat_root
    )
    cal7, dev7, repeat_choice = develop(
        config,
        protocol,
        protocol_id,
        ledger,
        candidate,
        repeated,
        7,
        feature_root=repeat_root,
        threshold=threshold,
    )
    from module3_joint_protocol import selection_checks

    if (
        dev7 is None
        or not selection_checks(dev7, protocol["historical_envelopes"]["development"])[
            "eligible"
        ]
    ):
        status("seed_repeat_failed", status="complete")
        report()
        return
    frozen = dict(
        candidate=candidate,
        threshold=threshold,
        seed=42,
        protocol_id=protocol_id,
        selection_sha256=sha256_file(ROOT / "development_selection.json"),
        checkpoint=str(ROOT / "models" / f"{candidate}_42.pt"),
        checkpoint_sha256=sha256_file(ROOT / "models" / f"{candidate}_42.pt"),
        lora_checkpoint=(
            str(ROOT / "models" / "lora_42" / "last.pt") if candidate == "C" else None
        ),
        lora_checkpoint_sha256=(
            sha256_file(ROOT / "models" / "lora_42" / "last.pt")
            if candidate == "C"
            else None
        ),
        automatic_adoption=False,
    )
    freeze_json(ROOT / "frozen_candidate.json", frozen)
    results = {}
    for role in ("formal", "confirmation"):
        capture_role(
            config,
            protocol_id,
            ledger,
            role,
            candidate,
            device,
            frozen["lora_checkpoint"],
        )
        with measured(ledger, "regression", "cpu", f"eval-{candidate}-{role}"):
            result = evaluate(
                ROOT,
                config,
                protocol_id,
                role,
                candidate,
                frozen["checkpoint"],
                [threshold],
            )
        results[role] = dict(
            result["results"][str(threshold)], selected_candidate=candidate
        )
        report()
    verdict = regression_acceptance(results, protocol["historical_envelopes"])
    atomic_json(ROOT / "regression_acceptance.json", verdict)
    validate_protocol(ROOT, CONFIG)
    status(
        "complete", status="complete", passed=verdict["passed"], default_changed=False
    )
    report()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("prepare", "run", "capture", "report", "predict")
    )
    parser.add_argument("--arm", choices=("A", "B", "C"), default="A")
    parser.add_argument(
        "--role",
        choices=("train", "calibration", "development", "formal", "confirmation"),
        default="train",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with exclusive(ROOT):
        if args.command == "report":
            report()
            return
        if args.command == "predict":
            if args.image is None or args.output is None:
                parser.error("predict requires --image and --output")
            from module3_joint_predict import predict_to_directory

            predict_to_directory(ROOT, CONFIG, args.image, args.output)
            return
        protocol, config = prepare_protocol(ROOT, CONFIG)
        if args.command == "prepare":
            status("prepared", default_changed=False)
            report()
            return
        try:
            if args.command == "run":
                run(protocol, config)
            elif args.command == "capture":
                e, identity = execution(protocol)
                lora = (
                    ROOT / "models" / "lora_42" / "last.pt" if args.arm == "C" else None
                )
                ledger = BudgetLedger(ROOT, config["local_budget_hours"])
                phase = (
                    "regression"
                    if args.role in ("formal", "confirmation")
                    else "features"
                )
                with measured(
                    ledger,
                    phase,
                    e["sam_device"],
                    "manual-capture-" + args.arm + "-" + args.role,
                ):
                    collect(
                        ROOT,
                        config,
                        identity,
                        args.role,
                        args.arm,
                        limit=args.limit,
                        device=e["sam_device"],
                        lora_checkpoint=lora,
                    )
                report()
        except Exception as error:
            status(
                "pending_error",
                error_type=type(error).__name__,
                error=str(error),
                status="pending",
            )
            report()
            raise


if __name__ == "__main__":
    main()
