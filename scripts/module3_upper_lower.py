"""U0/U1/U2 scoring study, independently resumable and without mainline adoption."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np

from module3_joint_protocol import _cohorts
from module3_semantic_v3_data import Data
from module3_upper_lower_data import (
    collect,
    compact_baseline,
    feature_paths,
    load_arrays,
)
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.joint_storage import StorageGuard
from multimodal_ecommerce.module3_joint_release import load_joint_release
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.upper_lower_quality import (
    fit,
    metric_delta,
    predict,
    protected_metrics,
    rescore,
)

CONFIG = Path("configs/module3_upper_lower_v1.json")
SOURCES = [
    Path(__file__),
    Path("scripts/module3_upper_lower_data.py"),
    Path("scripts/module3_upper_lower_runtime.py"),
    Path("src/multimodal_ecommerce/upper_lower_quality.py"),
]


def freeze(path, value, guard):
    if path.exists():
        if read(path) != value:
            raise ValueError("Frozen experiment identity changed: " + str(path))
    else:
        guard.atomic_json(path, value)
    return value


def prepare(config_path=CONFIG):
    config_path = Path(config_path)
    config = read(config_path)
    if (
        config["categories"] != [1, 2]
        or config["protected_category"] != 3
        or config["automatic_adoption"]
        or config["official_test_used"]
        or config["cuda_allowed"]
        or config["repeat_failure_cancels_regression"]
        or config["counts"]
        != dict(
            train=2048,
            calibration=1024,
            development=500,
            formal=5000,
            confirmation=1000,
        )
    ):
        raise ValueError("User-approved boundaries changed")
    root = Path(config["output_root"])
    guard = StorageGuard(root / "storage", config["reserve_bytes"])
    release = load_joint_release(Path(config["baseline_release"]))
    data = Data()
    try:
        cohorts = _cohorts(data, verify_images=False)
        for role in config["counts"]:
            list(data.records(role))
        protocol = dict(
            config=config,
            config_sha256=sha256_file(config_path),
            current_release_sha256=sha256_file(Path(config["baseline_release"])),
            current_candidate=release["selected_candidate"],
            old_execution=digest(
                read(Path(config["source_study"]) / "execution_identity.json")
            ),
            cohorts=cohorts,
            catalog_sha256={
                role: sha256_file(data.root / "catalog" / f"{role}.jsonl")
                for role in config["counts"]
            },
            sources={str(p): sha256_file(p) for p in SOURCES},
            official_test_used=False,
            automatic_adoption=False,
            frozen_output_contract="all fields, masks, labels, count and order unchanged; only scores of categories 1/2",
            evaluation="same-image frozen C replay; separate real image-only runtime checks",
            required_regressions=["formal", "confirmation"],
        )
        freeze(root / "protocol.json", protocol, guard)
    finally:
        data.close()
    guard.check()
    return root, config, protocol, guard


def progress(root, guard, stage, **values):
    value = dict(
        stage=stage,
        utc=datetime.now(timezone.utc).isoformat(),
        free_bytes=guard.free(),
        **values,
    )
    guard.atomic_json(root / "progress.json", value)
    print("PROGRESS", value, flush=True)


def model_paths(root, variant, seed):
    return {str(c): root / "models" / f"{variant}_{seed}_class{c}.pt" for c in (1, 2)}


def train(root, config, protocol, guard, variant, seed):
    tx = load_arrays(root, "train", digest(protocol))
    cx = load_arrays(root, "calibration", digest(protocol))
    results = {}
    for cat, path in model_paths(root, variant, seed).items():
        progress(root, guard, "training", variant=variant, seed=seed, category=cat)
        t, c = tx["labels"] == int(cat), cx["labels"] == int(cat)
        results[cat] = fit(
            tx["x"][t],
            tx["y"][t],
            tx["hard"][t],
            cx["x"][c],
            cx["y"][c],
            path,
            config["quality"],
            seed,
            config["variants"][variant],
            dict(protocol_id=digest(protocol), variant=variant, category=int(cat)),
            guard,
        )
    return results


def scored_rows(root, config, protocol, role, variant=None, seed=42, alphas=None):
    """Replay only complete frozen C geometry; overlap metadata never enters heads."""
    rows = compact_baseline(config, role)
    if variant is None:
        return rows
    ckpts = model_paths(root, variant, seed)
    import torch

    models = {
        c: torch.load(path, map_location="cpu", weights_only=False)
        for c, path in ckpts.items()
    }
    # Batch quality prediction per class avoids reconstructing a network per image.
    arrays, prepared = {1: [], 2: []}, []
    for row in rows:
        path, marker = feature_paths(root, role, row["image_id"])
        receipt = read(marker)
        if (
            receipt["identity"]["protocol_id"] != digest(protocol)
            or sha256_file(path) != receipt["sha256"]
        ):
            raise ValueError("Changed feature replay")
        with np.load(path, allow_pickle=False) as z:
            ids, labels, x = z["ids"], z["labels"], z["x"]
            if not np.array_equal(labels, np.asarray(row["labels"])[ids]):
                raise ValueError("C replay native order changed")
            prepared.append((ids.copy(), labels.copy(), len(x)))
            for cat in (1, 2):
                arrays[cat].append(x[labels == cat].copy())
    scores = {
        cat: predict(models[str(cat)], np.concatenate(arrays[cat]))[:, 0]
        for cat in (1, 2)
    }
    offsets = {1: 0, 2: 0}
    result = []
    for row, (ids, labels, n) in zip(rows, prepared, strict=True):
        quality = np.empty(n, np.float32)
        for cat in (1, 2):
            subset = labels == cat
            count = int(subset.sum())
            offset = offsets[cat]
            quality[subset] = scores[cat][offset : offset + count]
            offsets[cat] += count
        changed = rescore(row, ids, quality, alphas)
        changed["scores"] = changed["scores"].tolist()
        result.append(changed)
    return result


def evaluate(root, config, protocol, guard, role, variant=None, seed=42, alphas=None):
    identity = dict(
        protocol_id=digest(protocol),
        role=role,
        variant=variant or "U0",
        seed=seed,
        alphas=alphas,
        models=(
            {str(p): sha256_file(p) for p in model_paths(root, variant, seed).values()}
            if variant
            else {}
        ),
    )
    suffix = digest(identity)[:12]
    path = root / "evaluation" / f"{variant or 'U0'}_{seed}_{role}_{suffix}.json"
    if path.exists():
        saved = read(path)
        if saved["identity"] != identity:
            raise ValueError("Evaluation identity changed")
        return saved
    started = time.perf_counter()
    rows = scored_rows(root, config, protocol, role, variant, seed, alphas)
    curves = evaluate_curves(rows, "mask_ious")
    baseline = (
        evaluate_curves(compact_baseline(config, role), "mask_ious")
        if variant
        else curves
    )
    delta = metric_delta(curves, baseline)
    if not protected_metrics(curves, baseline):
        raise AssertionError("Dress curves changed")
    if len(rows) != config["counts"][role]:
        raise ValueError("Incomplete evaluation")
    saved = dict(
        identity=identity,
        images=len(rows),
        curves=curves,
        delta=delta,
        all_six_improve=all(v > 0 for item in delta.values() for v in item.values()),
        dress_exact=True,
        geometry_count_classes_order_exact=True,
        source="verified_C_prediction_and_G0_feature_replay",
        real_model_calls=0,
        seconds=time.perf_counter() - started,
        already_exposed=True,
    )
    guard.atomic_json(path, saved)
    print("METRICS", role, variant, seed, alphas, delta, flush=True)
    return saved


def delta_values(result):
    return [v for item in result["delta"].values() for v in item.values()]


def choose_alpha(results, category):
    def key(item):
        alpha, result = item
        vals = list(result["delta"][str(category)].values())
        return min(vals), float(np.mean(vals)), -alpha

    return max(results.items(), key=key)[0]


def choose_family(results):
    def key(item):
        name, roles = item
        values = delta_values(roles["calibration"]) + delta_values(roles["development"])
        return min(values), float(np.mean(values)), name == "U1"

    return max(results.items(), key=key)[0]


def fixed_regressions(root, config, protocol, guard, frozen):
    """Both cohorts run even if development/repeat metrics are below the goal."""
    results = {}
    for role in config["required_regressions"]:
        progress(
            root, guard, "required_regression", role=role, variant=frozen["variant"]
        )
        collect(root, config, protocol, role, guard)
        results[role] = evaluate(
            root,
            config,
            protocol,
            guard,
            role,
            frozen["variant"],
            frozen["seed"],
            frozen["alphas"],
        )
    guard.atomic_json(root / "regression.json", results)
    return results


def run(config_path=CONFIG):
    root, config, protocol, guard = prepare(config_path)
    for role in ("train", "calibration", "development"):
        progress(root, guard, "feature_preparation", role=role)
        collect(root, config, protocol, role, guard)
    trials = {}
    for variant in config["variants"]:
        train(root, config, protocol, guard, variant, 42)
        grid = {
            a: evaluate(
                root,
                config,
                protocol,
                guard,
                "calibration",
                variant,
                42,
                {"1": a, "2": a},
            )
            for a in config["alphas"]
        }
        alphas = {str(c): choose_alpha(grid, c) for c in (1, 2)}
        cal = evaluate(
            root, config, protocol, guard, "calibration", variant, 42, alphas
        )
        dev = evaluate(
            root, config, protocol, guard, "development", variant, 42, alphas
        )
        trials[variant] = dict(calibration=cal, development=dev, alphas=alphas)
    selected = choose_family(trials)
    selection = dict(
        selected=selected,
        trials=trials,
        protocol_id=digest(protocol),
        regression_feedback_used=False,
    )
    freeze(root / "development_selection.json", selection, guard)
    alphas = trials[selected]["alphas"]
    frozen = dict(
        variant=selected,
        seed=42,
        alphas=alphas,
        protocol_id=digest(protocol),
        models={
            str(p): sha256_file(p) for p in model_paths(root, selected, 42).values()
        },
        automatic_adoption=False,
        required_regressions=["formal", "confirmation"],
    )
    freeze(root / "frozen_candidate.json", frozen, guard)
    train(root, config, protocol, guard, selected, 7)
    repeat = {
        role: evaluate(root, config, protocol, guard, role, selected, 7, alphas)
        for role in ("calibration", "development")
    }
    guard.atomic_json(
        root / "seed_repeat.json",
        dict(
            results=repeat,
            all_six_improve=all(x["all_six_improve"] for x in repeat.values()),
            regression_cancelled=False,
        ),
    )
    results = fixed_regressions(root, config, protocol, guard, frozen)
    progress(
        root,
        guard,
        "scoring_complete",
        variant=selected,
        all_six_improve_both_cohorts=all(
            v["all_six_improve"] for v in results.values()
        ),
        mainline_changed=False,
        real_runtime_checks="pending",
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "run"])
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    if args.command == "prepare":
        root, config, protocol, guard = prepare(args.config)
        progress(root, guard, "prepared", protocol_id=digest(protocol))
    else:
        run(args.config)
