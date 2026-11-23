"""Freeze-policy A/B, conditional learning gate, bounded-mask development evaluation."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from module3_instances import build, sample, image_input
from module3_learning import update, evaluate, dump
from module3_diagnose import proposal_diagnostics
from multimodal_ecommerce.backbone_freezing import (
    batchnorm_snapshot,
    batchnorm_difference,
)
from multimodal_ecommerce.instance_accumulator import InstanceAccumulator
from multimodal_ecommerce.segmentation import sha256_file


def checkpoint(path, model, opt, step, epoch, config, identity):
    torch.save(
        dict(
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            rng=torch.get_rng_state(),
            step=step,
            epoch=epoch,
            config=config,
            identity=identity,
        ),
        path,
    )


def restore(path, model, opt, config, identity):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["config"] != config or state["identity"] != identity:
        raise ValueError("Checkpoint config, freeze policy or subset mismatch")
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    return state


def initialize(weights, config):
    torch.manual_seed(config["seed"])
    model = build(
        weights,
        freeze_policy=config["freeze_policy"],
        min_size=config["min_size"],
        max_size=config["max_size"],
    )
    opt = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=config["lr"],
        momentum=config["momentum"],
    )
    return model, opt


def bounded_evaluate(model, rows, folder):
    """Store compact pairwise overlaps; hold masks for a single image only."""
    model.eval()
    acc = InstanceAccumulator()
    counts = Counter()
    gt_counts = Counter()
    started = time.perf_counter()
    with torch.no_grad():
        for row in rows:
            pred = {
                k: v.cpu()
                for k, v in model([image_input(row["image_path"])])[0].items()
            }
            _, gt = sample(row)
            acc.update(
                dict(
                    gt_labels=gt["labels"],
                    gt_masks=gt["masks"],
                    labels=pred["labels"],
                    masks=pred["masks"][:, 0] >= 0.5,
                    scores=pred["scores"],
                )
            )
            counts.update(int(v) for v in pred["labels"])
            gt_counts.update(int(v) for v in gt["labels"])
            np.savez_compressed(
                folder / (row["image_id"].replace("/", "_") + ".npz"),
                masks=(pred["masks"][:, 0] >= 0.5).numpy(),
                labels=pred["labels"].numpy(),
                scores=pred["scores"].numpy(),
                boxes=pred["boxes"].numpy(),
            )
    metrics = acc.compute()
    metrics.update(
        seconds=time.perf_counter() - started,
        images=len(rows),
        prediction_counts=dict(counts),
        gt_counts=dict(gt_counts),
        mask_retention="one_image_only; accumulated scores/labels/pairwise IoUs",
    )
    return metrics


def verify_resume(path, model, opt, config, identity, row):
    # Compare the same next update, including every parameter and BN buffer.
    restore(path, model, opt, config, identity)
    first = update(model, opt, row)
    expected = {k: v.clone() for k, v in model.state_dict().items()}
    restore(path, model, opt, config, identity)
    second = update(model, opt, row)
    same = all(torch.equal(v, model.state_dict()[k]) for k, v in expected.items())
    if not same or first != second:
        raise AssertionError("Resume differs")
    restore(path, model, opt, config, identity)
    return dict(
        next_update_identical=True,
        all_model_tensors_identical=True,
        optimizer_and_rng_restored=True,
    )


def main(a):
    cfg = json.loads(a.config.read_text())
    config = cfg["training"]
    if config["device"] != "cpu":
        raise ValueError("This experiment is fixed to CPU")
    torch.set_num_threads(2)
    four = json.loads((a.parent / "overfit_subset.json").read_text())
    subsets = json.loads((a.parent / "subsets.json").read_text())
    for split, rows in [
        ("train", four),
        ("train", subsets["train"]),
        ("validation", subsets["validation"]),
    ]:
        if any(r["split"] != split or not r["eligible"] for r in rows):
            raise ValueError("Split/quality violation")
    for rows, minimum in [(subsets["train"], 20), (subsets["validation"], 10)]:
        counts = Counter(o["category_id"] for r in rows for o in r["objects"])
        if any(counts[c] < minimum for c in range(1, 14)):
            raise ValueError("Class coverage")
    if (
        len(four) != 4
        or len(subsets["train"]) != 211
        or len(subsets["validation"]) != 106
    ):
        raise ValueError("Frozen subset changed")
    identity = dict(
        manifest=sha256_file(Path(cfg["data_release"]) / "manifest.json"),
        four=sha256_file(a.parent / "overfit_subset.json"),
        subsets=sha256_file(a.parent / "subsets.json"),
        weights=sha256_file(a.weights),
    )
    a.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        config=config,
        identity=identity,
        selection="AP then AP50 then earliest epoch",
        scope="development_only",
        test_used=False,
        source_sha256=sha256_file(Path(__file__)),
        model_source_sha256=sha256_file(Path("scripts/module3_instances.py")),
        pytorch=str(torch.__version__),
    )
    dump(a.output / "protocol.json", protocol)
    histories = {}
    gate_step = None
    for policy in ("legacy", "eval"):
        current = dict(config, freeze_policy=policy)
        model, opt = initialize(a.weights, current)
        initial_bn = batchnorm_snapshot(model)
        logs = []
        history = []
        started = time.perf_counter()
        for step in range(1, (100 if policy == "legacy" else 500) + 1):
            logs.append(dict(step=step, **update(model, opt, four[(step - 1) % 4])))
            if step % 100:
                continue
            folder = a.output / f"{policy}_{step:03}"
            folder.mkdir()
            checkpoint(
                folder / "checkpoint.pt", model, opt, step, step // 4, current, identity
            )
            metrics = evaluate(model, four, folder)
            bn = batchnorm_difference(initial_bn, model)
            if policy == "eval" and not bn["unchanged"]:
                raise AssertionError("BN stats changed")
            report = dict(
                step=step,
                metrics=metrics,
                batchnorm=bn,
                proposals=proposal_diagnostics(model, four),
                training_log=logs,
                elapsed_seconds=time.perf_counter() - started,
                checkpoint_sha256=sha256_file(folder / "checkpoint.pt"),
            )
            dump(folder / "report.json", report)
            history.append(
                dict(
                    step=step,
                    ap=metrics["mask_map"],
                    ap50=metrics["mask_ap50"],
                    batchnorm_unchanged=bn["unchanged"],
                )
            )
            print(policy, history[-1], flush=True)
            if policy == "eval" and metrics["mask_ap50"] >= config["gate_ap50"]:
                gate_step = step
                break
        histories[policy] = history
        dump(
            a.output / f"{policy}_resume.json",
            verify_resume(
                folder / "checkpoint.pt", model, opt, current, identity, four[0]
            ),
        )
    summary = dict(
        history=histories,
        gate_step=gate_step,
        gate_passed=gate_step is not None,
        development_started=False,
        test_used=False,
    )
    dump(a.output / "summary.json", summary)
    if gate_step is None:
        print("No gate pass; stop expansion.", flush=True)
        return
    # Fresh official initialization, not the overfit checkpoint.
    model, opt = initialize(a.weights, config)
    bn_start = batchnorm_snapshot(model)
    epochs = []
    train = subsets["train"]
    validation = subsets["validation"]
    for epoch in range(1, config["development_epochs"] + 1):
        folder = a.output / f"dev_epoch_{epoch}"
        folder.mkdir()
        started = time.perf_counter()
        logs = [update(model, opt, r) for r in train]
        train_seconds = time.perf_counter() - started
        bn = batchnorm_difference(bn_start, model)
        if not bn["unchanged"]:
            raise AssertionError("BN stats changed")
        checkpoint(
            folder / "checkpoint.pt",
            model,
            opt,
            epoch * len(train),
            epoch,
            config,
            identity,
        )
        metrics = bounded_evaluate(model, validation, folder)
        report = dict(
            epoch=epoch,
            metrics=metrics,
            training_seconds=train_seconds,
            training_log=logs,
            batchnorm=bn,
            checkpoint_sha256=sha256_file(folder / "checkpoint.pt"),
        )
        dump(folder / "report.json", report)
        epochs.append(
            dict(
                epoch=epoch,
                ap=metrics["mask_map"],
                ap50=metrics["mask_ap50"],
                training_seconds=train_seconds,
                evaluation_seconds=metrics["seconds"],
            )
        )
        print("dev", epochs[-1], flush=True)
        summary.update(development_started=True, epochs=epochs)
        dump(a.output / "summary.json", summary)
    best = max(epochs, key=lambda r: (r["ap"], r["ap50"], -r["epoch"]))
    folder = a.output / f'dev_epoch_{best["epoch"]}'
    restore(folder / "checkpoint.pt", model, opt, config, identity)
    visual = a.output / "best_visuals"
    visual.mkdir()
    visual_metrics = evaluate(model, validation[:8], visual)
    dump(visual / "metrics.json", visual_metrics)
    summary.update(
        best_epoch=best["epoch"],
        best_checkpoint_sha256=sha256_file(folder / "checkpoint.pt"),
    )
    dump(a.output / "summary.json", summary)
    dump(
        a.output / "development_resume.json",
        verify_resume(folder / "checkpoint.pt", model, opt, config, identity, train[0]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", type=Path, default=Path("configs/module3_segmentation.json")
    )
    p.add_argument("--parent", type=Path, default=Path("artifacts/module3_learning_v1"))
    p.add_argument(
        "--weights",
        type=Path,
        default=Path(".cache/module3/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth"),
    )
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
