"""CPU cost preflight only: temporary model, 55 updates, no candidate selection."""

import argparse
import json
import platform
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from module3_config_comparison import evaluate_budget, memory, save_state
from module3_freeze_experiment import initialize
from module3_instances import image_input, sample
from module3_learning import dump
from multimodal_ecommerce.backbone_freezing import (
    batchnorm_difference,
    batchnorm_snapshot,
    training_mode,
)
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.segmentation_subsets import order, validate_subsets


def stratified(rows, size):
    areas = sorted(r["width"] * r["height"] for r in rows)
    cuts = [areas[len(areas) // 3], areas[2 * len(areas) // 3]]

    def key(row):
        area = row["width"] * row["height"]
        return f"area{sum(area > c for c in cuts)}_objects{min(len(row['objects']),3)}"

    buckets = defaultdict(list)
    for row in sorted(rows, key=lambda r: order(r["image_id"])):
        buckets[key(row)].append(row)
    # Include the largest image and most-object image in addition to round-robin strata.
    chosen = {
        r["image_id"]: r
        for r in [
            max(rows, key=lambda r: (r["width"] * r["height"], order(r["image_id"]))),
            max(rows, key=lambda r: (len(r["objects"]), order(r["image_id"]))),
        ]
    }
    for index in range(len(rows)):
        for bucket in sorted(buckets):
            if len(chosen) == size:
                selected = list(chosen.values())
                return (
                    selected,
                    {r["image_id"]: key(r) for r in rows},
                    dict(Counter(key(r) for r in rows)),
                    cuts,
                )
            if index < len(buckets[bucket]):
                row = buckets[bucket][index]
                chosen.setdefault(row["image_id"], row)
    raise ValueError("Insufficient benchmark samples")


def stats(values):
    return dict(
        mean=float(np.mean(values)),
        p50=float(np.percentile(values, 50)),
        p95=float(np.percentile(values, 95)),
        total=float(sum(values)),
    )


def estimate_seconds(
    train_rows,
    validation_rows,
    epochs,
    train_seconds_per_image,
    validation_seconds,
    checkpoint_seconds,
):
    raw = epochs * (
        train_rows * train_seconds_per_image + validation_seconds + checkpoint_seconds
    )
    return dict(
        raw_seconds=raw,
        planning_seconds=1.3 * raw,
        safety_factor=1.3,
        training_images=train_rows,
        validation_images=validation_rows,
        epochs=epochs,
        updates=train_rows * epochs,
    )


def main(args):
    started = time.time()
    budget = json.loads(args.budget.read_text())
    deadline_unix = budget["started_unix"] + budget["budget_seconds"]

    def check():
        if time.time() >= deadline_unix:
            raise TimeoutError("Shared preflight budget exhausted")

    check()
    cfg = json.loads(args.config.read_text())
    subsets = json.loads(Path(cfg["subsets"]).read_text())
    certificate = json.loads(Path(cfg["subset_manifest"]).read_text())
    if (
        sha256_file(Path(cfg["subsets"])) != certificate["files"]["subsets.json"]
        or certificate["spec"] != cfg["subset_spec"]
    ):
        raise ValueError("Frozen subset identity mismatch")
    validate_subsets(subsets, cfg["subset_spec"])
    regression = json.loads(Path(cfg["regression_subsets"]).read_text())
    if subsets["validation"] != regression["validation"]:
        raise ValueError("Regression validation changed")
    for row in subsets["train"] + subsets["validation"]:
        check()
        if any(
            sha256_file(Path(row[k + "_path"])) != row[k + "_sha256"]
            for k in ["image", "annotation"]
        ):
            raise ValueError("Source bytes changed")
    base = json.loads((Path(cfg["parent"]) / "protocol.json").read_text())
    weights = Path(cfg["weights"])
    if sha256_file(weights) != base["identity"]["weights"]:
        raise ValueError("Weight hash mismatch")
    config = dict(base["config"], seed=42)
    assert config["device"] == "cpu" and config["freeze_policy"] == "eval"
    assert (config["min_size"], config["max_size"], config["lr"]) == (256, 384, 0.001)
    torch.set_num_threads(2)
    args.output.mkdir()
    dump(
        args.output / "protocol.json",
        dict(
            config=config,
            benchmark_only=True,
            candidate=False,
            shared_budget=budget,
            subset_sha256=sha256_file(Path(cfg["subsets"])),
            config_sha256=sha256_file(args.config),
            test_used=False,
            source_sha256=sha256_file(Path(__file__)),
            warmup_updates=5,
            measured_updates=50,
        ),
    )
    train, train_strata, population, cuts = stratified(subsets["train"], 50)
    val, _, _, _ = stratified(subsets["validation"], 50)
    dump(
        args.output / "samples.json",
        dict(
            train=[
                dict(image_id=r["image_id"], stratum=train_strata[r["image_id"]])
                for r in train
            ],
            validation=[r["image_id"] for r in val],
            train_population=population,
            train_area_cutpoints=cuts,
        ),
    )
    initialization = time.perf_counter()
    model, opt = initialize(weights, config)
    initialization = time.perf_counter() - initialization
    bn = batchnorm_snapshot(model)
    logs = []
    for index, row in enumerate(train[:5] + train):
        check()
        training_mode(model)
        start = time.perf_counter()
        im, gt = sample(row)
        loaded = time.perf_counter()
        opt.zero_grad()
        losses = model([im], [gt])
        total = sum(losses.values())
        if not torch.isfinite(total):
            raise ValueError("Nonfinite benchmark loss")
        total.backward()
        grad = float(model.roi_heads.box_predictor.cls_score.weight.grad.norm())
        if not np.isfinite(grad) or grad <= 0:
            raise ValueError("Invalid prediction head gradient")
        opt.step()
        end = time.perf_counter()
        logs.append(
            dict(
                index=index,
                image_id=row["image_id"],
                warmup=index < 5,
                stratum=train_strata[row["image_id"]],
                data_seconds=loaded - start,
                compute_seconds=end - loaded,
                total_seconds=end - start,
                loss=float(total.detach()),
                gradient_norm=grad,
            )
        )
    dump(args.output / "training_timings.json", logs)
    measured = logs[5:]
    strata_means = {
        k: float(np.mean([r["total_seconds"] for r in measured if r["stratum"] == k]))
        for k in population
    }
    weighted = sum(population[k] * strata_means[k] for k in population) / len(
        subsets["train"]
    )
    model.eval()
    inference = []
    with torch.no_grad():
        for index, row in enumerate(val[:5] + val):
            check()
            start = time.perf_counter()
            pixels = image_input(row["image_path"])
            loaded = time.perf_counter()
            raw = model([pixels])[0]
            end = time.perf_counter()
            inference.append(
                dict(
                    image_id=row["image_id"],
                    warmup=index < 5,
                    data_seconds=loaded - start,
                    compute_seconds=end - loaded,
                    total_seconds=end - start,
                    predictions=len(raw["labels"]),
                )
            )
            del raw
    dump(args.output / "inference_timings.json", inference)
    eval_dir = args.output / "streaming_validation"
    eval_dir.mkdir()
    categories = json.loads(
        Path("data/module3_segmentation_official_v2/categories.json").read_text()
    )
    validation = evaluate_budget(
        model,
        subsets["validation"],
        eval_dir,
        time.perf_counter() + max(0, deadline_unix - time.time()),
        categories,
    )
    dump(
        eval_dir / "report.json",
        dict(benchmark_only=True, candidate=False, metrics=validation),
    )
    if validation["status"] != "completed":
        raise TimeoutError(
            "Validation benchmark incomplete; no full cost estimate issued"
        )
    check()
    saving = time.perf_counter()
    state_path = args.output / "benchmark_only_state.pt"
    save_state(state_path, model, opt, config, dict(benchmark_only=True), 0, 55, 55)
    saving = time.perf_counter() - saving
    frozen = batchnorm_difference(bn, model)
    assert frozen["unchanged"]
    forecast = estimate_seconds(1000, 106, 9, weighted, validation["seconds"], saving)
    npz_bytes = sum(p.stat().st_size for p in eval_dir.glob("*.npz"))
    summary = dict(
        status="completed",
        benchmark_only=True,
        candidate=False,
        updates=55,
        initialization_seconds=initialization,
        training={
            k: stats([r[k] for r in measured])
            for k in ["data_seconds", "compute_seconds", "total_seconds"]
        },
        weighted_training_seconds_per_image=weighted,
        train_stratum_means=strata_means,
        inference={
            k: stats([r[k] for r in inference[5:]])
            for k in ["data_seconds", "compute_seconds", "total_seconds"]
        },
        validation_images=106,
        streaming_validation_seconds=validation["seconds"],
        checkpoint_seconds=saving,
        checkpoint_bytes=state_path.stat().st_size,
        validation_npz_bytes=npz_bytes,
        estimate_9epochs=forecast,
        storage_9epochs_bytes=9 * (state_path.stat().st_size + npz_bytes),
        fits_30_minute_cpu_training_budget=forecast["planning_seconds"] <= 1800,
        batchnorm=frozen,
        python=sys.version,
        torch=torch.__version__,
        platform=platform.platform(),
        cpu_threads=2,
        batch_size=1,
        **memory(),
        elapsed_seconds=time.time() - started,
        shared_budget_elapsed_seconds=time.time() - budget["started_unix"],
        test_used=False,
    )
    dump(args.output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", type=Path, default=Path("configs/module3_scale1000.json")
    )
    p.add_argument("--budget", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
