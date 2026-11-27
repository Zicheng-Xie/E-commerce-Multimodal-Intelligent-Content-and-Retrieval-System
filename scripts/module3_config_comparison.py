"""Budgeted CPU configuration comparison on frozen development subsets."""

import argparse
import csv
import json
import resource
import time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
from module3_instances import sample, image_input
from module3_learning import update, dump
from module3_freeze_experiment import initialize
from multimodal_ecommerce.backbone_freezing import (
    batchnorm_snapshot,
    batchnorm_difference,
)
from multimodal_ecommerce.instance_accumulator import InstanceAccumulator
from multimodal_ecommerce.instance_confusion import InstanceConfusion
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.segmentation_subsets import LEGACY_SPEC, validate_subsets
from multimodal_ecommerce.segmentation_order import epoch_order, validate_order_state


def memory():
    # macOS ru_maxrss is bytes. This is process lifetime high-water RSS, not epoch peak.
    import sys

    return dict(
        process_max_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        * (1 if sys.platform == "darwin" else 1024)
    )


def remaining_budget(seconds, deadline_unix=None):
    remaining = (
        seconds if deadline_unix is None else min(seconds, deadline_unix - time.time())
    )
    if remaining <= 0:
        raise ValueError("Original wall-clock budget exhausted")
    return remaining


def candidates(results, baseline, gain):
    return [
        r
        for r in results
        if r["status"] == "completed"
        and r["best"]["ap"] >= baseline["ap"] + gain
        and r["best"]["ap50"] >= baseline["ap50"]
    ]


def choose_epoch(epochs):
    return max(epochs, key=lambda r: (r["ap"], r["ap50"], -r["epoch"]))


def fixed_comparison(result, baseline, epoch, gain, policy=None, target_metrics=None):
    """A better earlier checkpoint cannot substitute for the agreed final epoch."""
    target = next((r for r in result.get("epochs", []) if r["epoch"] == epoch), None)
    if result.get("status") != "completed" or target is None:
        return dict(status="incomplete", epoch=epoch)
    passed = (
        target["ap"] >= baseline["ap"] + gain and target["ap50"] >= baseline["ap50"]
    )
    if policy == "class3_recovery_no_overall_drop":
        if target_metrics is None:
            raise ValueError(
                "Class3 recovery comparison requires complete target metrics"
            )
        passed = (
            target_metrics["per_class"]["3"]["ap50"] > 0
            and target["ap"] >= baseline["ap"]
            and target["ap50"] >= baseline["ap50"]
        )
    return dict(
        status="passed" if passed else "failed",
        epoch=epoch,
        ap=target["ap"],
        ap50=target["ap50"],
        ap_gain=target["ap"] - baseline["ap"],
        ap50_gain=target["ap50"] - baseline["ap50"],
    )


def explicit_reference(cfg, validation, parent_identity):
    """Validate the original training list and exact held-out list of a reference."""
    reference = cfg["reference"]
    folder = Path(reference["folder"])
    report = json.loads((folder / "report.json").read_text())
    source_path = Path(reference["subsets"])
    source = json.loads(source_path.read_text())
    metadata = json.loads((folder.parent / "config.json").read_text())
    metrics = report["metrics"]
    if (
        report["epoch"] != reference["epoch"]
        or metrics.get("status") != "completed"
        or metrics["images"] != len(validation)
        or len(source["train"]) != reference["train_images"]
        or source["validation"] != validation
        or metadata["config"]["seed"] != cfg["seed"]
        or {k: v for k, v in metadata["identity"]["parent"].items() if k != "subsets"}
        != {k: v for k, v in parent_identity.items() if k != "subsets"}
        or sha256_file(source_path) != metadata["identity"]["parent"]["subsets"]
    ):
        raise ValueError("Reference epoch, subset or complete validation mismatch")
    checkpoint = folder / "checkpoint.pt"
    if sha256_file(checkpoint) != reference["checkpoint_sha256"]:
        raise ValueError("Reference checkpoint hash mismatch")
    return (
        folder,
        metrics,
        dict(
            epoch=report["epoch"],
            train_images=len(source["train"]),
            validation_images=len(validation),
            checkpoint_sha256=reference["checkpoint_sha256"],
            report_sha256=sha256_file(folder / "report.json"),
            subsets_sha256=sha256_file(source_path),
        ),
    )


def save_state(
    path,
    model,
    opt,
    config,
    identity,
    epoch,
    next_index,
    step,
    epochs=None,
    pending_validation=False,
    training_segments=None,
    order_context=None,
):
    torch.save(
        dict(
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            rng=torch.get_rng_state(),
            config=config,
            identity=identity,
            epoch=epoch,
            next_index=next_index,
            step=step,
            epochs=epochs or [],
            pending_validation=pending_validation,
            training_segments=training_segments or [],
            order_context=order_context,
        ),
        path,
    )


def restore_state(path, model, opt, config, identity, train_rows=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["config"] != config or state["identity"] != identity:
        raise ValueError("Resume configuration or subset mismatch")
    validate_order_state(state, config, train_rows)
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    return state


def journal_update(path, record):
    """Close each record before committing the next checkpoint cursor."""
    with Path(path).open("a") as handle:
        handle.write(json.dumps(record) + "\n")


def read_training_segments(segments, epoch):
    logs = []
    for segment in segments:
        if segment["epoch"] != epoch:
            continue
        records = [
            json.loads(line) for line in Path(segment["path"]).read_text().splitlines()
        ]
        expected = list(range(segment["start_step"] + 1, segment["end_step"] + 1))
        if [r["step"] for r in records] != expected:
            raise ValueError("Training journal cursor mismatch")
        logs.extend(records)
    if len({r["step"] for r in logs}) != len(logs):
        raise ValueError("Overlapping training journal segments")
    return logs


def add_prediction(acc, confusion, row, pred):
    _, gt = sample(row)
    acc.update(
        dict(
            gt_labels=gt["labels"],
            gt_masks=gt["masks"],
            labels=pred["labels"],
            masks=pred["masks"],
            scores=pred["scores"],
        )
    )
    compact = acc.images[-1]
    return confusion.update(
        compact["gt_labels"], compact["labels"], compact["scores"], compact["overlaps"]
    )


def confusion_files(folder, result, categories):
    dump(folder / "confusion.json", result)
    names = ["unmatched"] + [categories[str(c)] for c in range(1, 14)]
    with (folder / "confusion.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["GT / prediction"] + names)
        for name, values in zip(names, result["matrix"]):
            writer.writerow([name] + values)
    html = [
        '<!doctype html><meta charset="utf-8"><title>Instance confusion</title><style>body{font:14px system-ui;margin:24px}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:6px}th{max-width:100px}td{text-align:right}</style><h1>Class-agnostic diagnostic confusion</h1><p>Rows: GT. Columns: prediction. 0: unmatched. Score-ordered one-to-one mask IoU ≥ 0.5. Separate from AP.</p><table><tr><th>GT / prediction</th>'
    ]
    html.extend(f"<th>{name}</th>" for name in names)
    html.append("</tr>")
    maximum = max(max(row) for row in result["matrix"]) or 1
    for name, values in zip(names, result["matrix"]):
        html.append("<tr><th>" + name + "</th>")
        html.extend(
            f'<td style="background:rgba(40,110,190,{v/maximum*.65:.3f})">{v}</td>'
            for v in values
        )
        html.append("</tr>")
    html.append("</table>")
    (folder / "confusion.html").write_text("".join(html))


def weak_visuals(rows, predictions, folder, weak):
    folder.mkdir(exist_ok=True)
    selected = {}
    for category in weak:
        eligible = [
            r for r in rows if category in {o["category_id"] for o in r["objects"]}
        ]
        if eligible:
            selected[category] = min(eligible, key=lambda r: r["image_id"])
    for category, row in selected.items():
        with np.load(
            predictions / (row["image_id"].replace("/", "_") + ".npz")
        ) as data:
            pred = {k: data[k] for k in data.files}
        _, gt = sample(row)
        with Image.open(row["image_path"]) as image:
            base = image.convert("RGB")
            panels = [base]
            for masks, labels, scores in [
                (gt["masks"], gt["labels"], [1] * len(gt["labels"])),
                (pred["masks"], pred["labels"], pred["scores"]),
            ]:
                layer = base.copy()
                for mask, label, score in zip(masks, labels, scores):
                    c = int(label)
                    color = (
                        (c * 73 + 80) % 255,
                        (c * 91 + 50) % 255,
                        (c * 41 + 120) % 255,
                    )
                    layer.paste(
                        Image.new("RGB", base.size, color),
                        mask=Image.fromarray(np.asarray(mask, dtype=np.uint8) * 90),
                    )
                draw = ImageDraw.Draw(layer)
                for i, (label, score) in enumerate(zip(labels, scores)):
                    draw.text(
                        (5, 5 + 13 * i), f"{int(label)} {float(score):.2f}", fill="red"
                    )
                panels.append(layer)
            canvas = Image.new("RGB", (900, 325), "white")
            for i, panel in enumerate(panels):
                canvas.paste(panel.resize((300, 300)), (i * 300, 0))
            ImageDraw.Draw(canvas).text(
                (5, 305),
                f'Fixed weak category {category} | {row["image_id"]} | image / GT / prediction',
                fill="black",
            )
            canvas.save(folder / f"category_{category}.png")
    dump(
        folder / "selection.json", {str(c): r["image_id"] for c, r in selected.items()}
    )


def analyse_saved(rows, source, output, categories, weak):
    output.mkdir()
    acc = InstanceAccumulator()
    confusion = InstanceConfusion()
    events = []
    for row in rows:
        with np.load(source / (row["image_id"].replace("/", "_") + ".npz")) as data:
            pred = {k: data[k] for k in data.files}
        events.append(
            dict(
                image_id=row["image_id"],
                events=add_prediction(acc, confusion, row, pred),
            )
        )
    result = acc.compute()
    dump(output / "metrics.json", result)
    dump(output / "matching_events.json", events)
    confusion_files(output, confusion.compute(), categories)
    weak_visuals(rows, source, output / "weak_visuals", weak)
    return result


def evaluate_budget(model, rows, folder, deadline, categories):
    model.eval()
    acc = InstanceAccumulator()
    confusion = InstanceConfusion()
    events = []
    start = time.perf_counter()
    with torch.no_grad():
        for row in rows:
            if time.perf_counter() >= deadline:
                return dict(
                    status="incomplete",
                    processed_images=len(events),
                    seconds=time.perf_counter() - start,
                )
            raw = model([image_input(row["image_path"])])[0]
            pred = {k: v.cpu().numpy() for k, v in raw.items() if k != "masks"}
            pred["masks"] = (raw["masks"][:, 0] >= 0.5).cpu().numpy()
            np.savez_compressed(
                folder / (row["image_id"].replace("/", "_") + ".npz"), **pred
            )
            events.append(
                dict(
                    image_id=row["image_id"],
                    events=add_prediction(acc, confusion, row, pred),
                )
            )
    result = acc.compute()
    result.update(
        status="completed", images=len(rows), seconds=time.perf_counter() - start
    )
    confusion_files(folder, confusion.compute(), categories)
    dump(folder / "matching_events.json", events)
    return result


def run_case(
    case,
    base,
    weights,
    train,
    val,
    identity,
    folder,
    deadline,
    categories,
    baseline_parent=None,
    resume_path=None,
    progress_every=0,
):
    folder.mkdir()
    config = dict(base, **case["overrides"])
    model, opt = initialize(weights, config)
    initial_bn = batchnorm_snapshot(model)
    epochs = []
    first_epoch = 1
    step = 0
    if case["resume_baseline"]:
        state = torch.load(
            baseline_parent / "dev_epoch_5/checkpoint.pt",
            map_location="cpu",
            weights_only=True,
        )
        if state["config"] != config or state["identity"] != identity["parent"]:
            raise ValueError("Baseline resume mismatch")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        first_epoch = state["epoch"] + 1
        step = state["step"]
        initial_bn = batchnorm_snapshot(model)
        for e in range(1, first_epoch):
            r = json.loads((baseline_parent / f"dev_epoch_{e}/report.json").read_text())
            epochs.append(
                dict(
                    epoch=e,
                    ap=r["metrics"]["mask_map"],
                    ap50=r["metrics"]["mask_ap50"],
                    checkpoint=str(baseline_parent / f"dev_epoch_{e}/checkpoint.pt"),
                    inherited=True,
                )
            )
    dump(folder / "config.json", dict(config=config, case=case, identity=identity))
    next_index = 0
    segments = []
    order_context = None
    if resume_path:
        resumed = restore_state(resume_path, model, opt, config, identity, train)
        order_context = resumed.get("order_context")
        first_epoch = resumed["epoch"] + 1
        next_index = resumed["next_index"]
        step = resumed["step"]
        epochs = resumed.get("epochs", epochs)
        segments = resumed.get("training_segments", [])
        initial_bn = batchnorm_snapshot(model)
        if resumed.get("pending_validation"):
            ep = folder / f'epoch_{resumed["epoch"]:02}'
            ep.mkdir()
            metrics = evaluate_budget(model, val, ep, deadline, categories)
            dump(
                ep / "report.json",
                dict(
                    epoch=resumed["epoch"],
                    metrics=metrics,
                    resumed_validation=True,
                    training_segments=[
                        s for s in segments if s["epoch"] == resumed["epoch"]
                    ],
                    training_log=(
                        read_training_segments(segments, resumed["epoch"])
                        if segments
                        else []
                    ),
                    training_seconds=(
                        sum(
                            s["seconds"]
                            for s in segments
                            if s["epoch"] == resumed["epoch"]
                        )
                        if segments
                        else None
                    ),
                ),
            )
            if metrics["status"] != "completed":
                return dict(
                    name=case["name"],
                    status="incomplete",
                    epochs=epochs,
                    config=config,
                    resume=str(resume_path),
                    reason="validation_budget_exhausted",
                )
            epochs.append(
                dict(
                    epoch=resumed["epoch"],
                    ap=metrics["mask_map"],
                    ap50=metrics["mask_ap50"],
                    checkpoint=str(ep / "checkpoint.pt"),
                )
            )
            save_state(
                ep / "checkpoint.pt",
                model,
                opt,
                config,
                identity,
                resumed["epoch"],
                0,
                step,
                epochs=epochs,
                training_segments=segments,
                order_context=order_context,
            )
    for epoch in range(first_epoch, case["epochs"] + 1):
        indices, order_context, ordered_ids = epoch_order(
            train,
            config.get("order_policy", "frozen_manifest"),
            config.get("seed", 42),
            epoch,
        )
        orders = folder / "orders"
        orders.mkdir(exist_ok=True)
        dump(
            orders / f"epoch_{epoch:02}.json",
            dict(context=order_context, source_indices=indices, image_ids=ordered_ids),
        )
        logs = []
        begin = time.perf_counter()
        journal = folder / f"training_epoch_{epoch:02}.jsonl"
        journal.touch(exist_ok=False)
        segment = dict(
            epoch=epoch,
            path=str(journal),
            start_step=step,
            end_step=step,
            start_index=next_index if epoch == first_epoch else 0,
            seconds=0.0,
            order_context=order_context,
        )
        segments.append(segment)
        for index, source_index in enumerate(indices):
            row = train[source_index]
            if epoch == first_epoch and index < next_index:
                continue
            if time.perf_counter() >= deadline:
                save_state(
                    folder / "resume.pt",
                    model,
                    opt,
                    config,
                    identity,
                    epoch - 1,
                    index,
                    step,
                    epochs=epochs,
                    training_segments=segments,
                    order_context=order_context,
                )
                return dict(
                    name=case["name"],
                    status="incomplete",
                    epochs=epochs,
                    config=config,
                    resume=str(folder / "resume.pt"),
                    partial_epoch=epoch,
                    next_index=index,
                )
            logs.append(update(model, opt, row))
            step += 1
            journal_update(
                journal,
                dict(
                    step=step,
                    index=index,
                    source_index=source_index,
                    image_id=row.get("image_id"),
                    **logs[-1],
                ),
            )
            segment.update(end_step=step, seconds=time.perf_counter() - begin)
            if progress_every and (index + 1) % progress_every == 0:
                print(
                    "PROGRESS",
                    case["name"],
                    "epoch",
                    epoch,
                    "image",
                    index + 1,
                    "of",
                    len(train),
                    "step",
                    step,
                    "loss",
                    sum(logs[-1]["losses"].values()),
                    flush=True,
                )
        train_seconds = time.perf_counter() - begin
        ep = folder / f"epoch_{epoch:02}"
        ep.mkdir()
        save_state(
            ep / "checkpoint.pt",
            model,
            opt,
            config,
            identity,
            epoch,
            0,
            step,
            epochs=epochs,
            pending_validation=True,
            training_segments=segments,
            order_context=order_context,
        )
        bn = batchnorm_difference(initial_bn, model)
        if not bn["unchanged"]:
            raise AssertionError("BN statistics changed")
        metrics = evaluate_budget(model, val, ep, deadline, categories)
        report = dict(
            epoch=epoch,
            metrics=metrics,
            training_log=logs,
            training_seconds=train_seconds,
            batchnorm=bn,
            **memory(),
        )
        report["training_segments"] = [s for s in segments if s["epoch"] == epoch]
        report["training_log"] = read_training_segments(segments, epoch)
        report["training_seconds"] = sum(
            s["seconds"] for s in segments if s["epoch"] == epoch
        )
        dump(ep / "report.json", report)
        if metrics["status"] != "completed":
            return dict(
                name=case["name"],
                status="incomplete",
                epochs=epochs,
                config=config,
                resume=str(ep / "checkpoint.pt"),
                reason="validation_budget_exhausted",
            )
        epochs.append(
            dict(
                epoch=epoch,
                ap=metrics["mask_map"],
                ap50=metrics["mask_ap50"],
                checkpoint=str(ep / "checkpoint.pt"),
                training_seconds=train_seconds,
                evaluation_seconds=metrics["seconds"],
            )
        )
        save_state(
            ep / "checkpoint.pt",
            model,
            opt,
            config,
            identity,
            epoch,
            0,
            step,
            epochs=epochs,
            training_segments=segments,
            order_context=order_context,
        )
        dump(folder / "epochs.json", epochs)
        print(case["name"], epochs[-1], flush=True)
    result = dict(
        name=case["name"],
        status="completed",
        config=config,
        epochs=epochs,
        best=choose_epoch(epochs),
        **memory(),
    )
    dump(folder / "result.json", result)
    return result


def resume_case_spec(path, name):
    """Recover the immutable case metadata, including confirmation seed trials."""
    if not name:
        raise ValueError("--resume requires --resume-case")
    metadata = next(
        (
            parent / "config.json"
            for parent in (path.parent, path.parent.parent)
            if (parent / "config.json").is_file()
        ),
        None,
    )
    if metadata is None:
        raise ValueError("Missing saved case configuration")
    case = json.loads(metadata.read_text())["case"]
    if case["name"] != name:
        raise ValueError("Resume case name mismatch")
    return case


def main(a):
    started = time.perf_counter()
    cfg = json.loads(a.config.read_text())
    effective_budget = remaining_budget(
        cfg["budget_seconds"], getattr(a, "deadline_unix", None)
    )
    deadline = started + effective_budget
    if cfg["device"] != "cpu":
        raise ValueError("CPU only")
    torch.set_num_threads(2)
    parent = Path(cfg["parent"])
    source_protocol = json.loads((parent / "protocol.json").read_text())
    base = source_protocol["config"]
    base = dict(base, seed=cfg["seed"])
    if base["freeze_policy"] != "eval":
        raise ValueError("Expected frozen statistics")
    source = json.loads(Path(cfg["subsets"]).read_text())
    train = source["train"]
    val = source["validation"]
    validate_subsets(source, cfg.get("subset_spec", LEGACY_SPEC))
    weights = Path(cfg["weights"])
    subset_sha = sha256_file(Path(cfg["subsets"]))
    expanded_manifest_sha = None
    if "subset_spec" in cfg:
        certificate = Path(cfg["subset_manifest"])
        manifest = json.loads(certificate.read_text())
        regression = json.loads(Path(cfg["regression_subsets"]).read_text())
        if (
            manifest["files"]["subsets.json"] != subset_sha
            or manifest["spec"] != cfg["subset_spec"]
            or manifest["release_manifest_sha256"]
            != source_protocol["identity"]["manifest"]
            or manifest["parent_subsets_sha256"]
            != source_protocol["identity"]["subsets"]
            or sha256_file(Path(cfg["regression_subsets"]))
            != source_protocol["identity"]["subsets"]
            or val != regression["validation"]
        ):
            raise ValueError("Expanded manifest or regression list mismatch")
        if subset_sha != source_protocol["identity"]["subsets"] and any(
            c["resume_baseline"] for c in cfg["cases"]
        ):
            raise ValueError(
                "Changed training data requires official-weight initialization"
            )
        expanded_manifest_sha = sha256_file(certificate)
    elif subset_sha != source_protocol["identity"]["subsets"]:
        raise ValueError("Source content changed")
    if sha256_file(weights) != source_protocol["identity"]["weights"]:
        raise ValueError("Source content changed")
    for r in train + val:
        if (
            sha256_file(Path(r["image_path"])) != r["image_sha256"]
            or sha256_file(Path(r["annotation_path"])) != r["annotation_sha256"]
        ):
            raise ValueError("Input file changed")
    identity = dict(
        parent=dict(source_protocol["identity"], subsets=subset_sha),
        comparison_config_sha256=sha256_file(a.config),
    )
    if expanded_manifest_sha:
        identity["expanded_manifest_sha256"] = expanded_manifest_sha
    reference_folder = parent / "dev_epoch_5"
    reference_receipt = None
    if cfg.get("reference"):
        reference_folder, _, reference_receipt = explicit_reference(
            cfg, val, source_protocol["identity"]
        )
        identity["reference"] = reference_receipt
    if getattr(a, "validate_only", False):
        print(
            json.dumps(
                dict(
                    status="validated",
                    train_images=len(train),
                    validation_images=len(val),
                    identity=identity,
                    training_started=False,
                )
            ),
            flush=True,
        )
        return
    a.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        configuration=cfg,
        base=base,
        identity=identity,
        source_sha256=sha256_file(Path(__file__)),
        test_used=False,
        start_unix=time.time(),
        scope=f"development_only_fixed_{len(train)}_{len(val)}",
    )
    if getattr(a, "deadline_unix", None) is not None:
        protocol.update(
            deadline_unix=a.deadline_unix,
            effective_budget_seconds=effective_budget,
            resumed_from=str(a.resume),
        )
    dump(a.output / "protocol.json", protocol)
    if reference_receipt:
        dump(a.output / "reference.json", reference_receipt)
    categories = json.loads(
        Path("data/module3_segmentation_official_v2/categories.json").read_text()
    )
    baseline = analyse_saved(
        val,
        reference_folder,
        a.output / "baseline_diagnostics",
        categories,
        cfg["weak_categories"],
    )
    reference = json.loads((reference_folder / "report.json").read_text())["metrics"]
    if (
        baseline["mask_map"] != reference["mask_map"]
        or baseline["mask_ap50"] != reference["mask_ap50"]
    ):
        raise AssertionError("Baseline replay mismatch")
    baseline = dict(ap=baseline["mask_map"], ap50=baseline["mask_ap50"])
    dump(a.output / "baseline.json", baseline)
    results = []
    cases = cfg["cases"]
    if a.resume:
        cases = [resume_case_spec(a.resume, a.resume_case)]
    for case in cases:
        if time.perf_counter() >= deadline:
            results.append(dict(name=case["name"], status="not_started_budget"))
            continue
        result = run_case(
            case,
            base,
            weights,
            train,
            val,
            identity,
            a.output / case["name"],
            deadline,
            categories,
            parent,
            resume_path=a.resume if a.resume_case == case["name"] else None,
            progress_every=cfg.get("progress_every", 0),
        )
        results.append(result)
        dump(a.output / "results.json", results)
    eligible = candidates(results, baseline, cfg["minimum_ap_gain"])
    fixed_results = None
    if cfg.get("fixed_comparison_epoch"):

        def compare(r):
            row = next(
                (
                    e
                    for e in r.get("epochs", [])
                    if e["epoch"] == cfg["fixed_comparison_epoch"]
                ),
                None,
            )
            metrics = (
                json.loads(
                    (Path(row["checkpoint"]).parent / "report.json").read_text()
                )["metrics"]
                if row and r["status"] == "completed"
                else None
            )
            return fixed_comparison(
                r,
                baseline,
                cfg["fixed_comparison_epoch"],
                cfg["minimum_ap_gain"],
                cfg.get("comparison_policy"),
                metrics,
            )

        fixed_results = {r["name"]: compare(r) for r in results}
        eligible = [
            r for r in results if fixed_results[r["name"]]["status"] == "passed"
        ]
    winner = (
        max(
            eligible,
            key=lambda r: (r["best"]["ap"], r["best"]["ap50"], -r["best"]["epoch"]),
        )
        if eligible
        else None
    )
    confirmation = None
    if (
        winner
        and not a.resume
        and cfg.get("confirmation_seed") is not None
        and time.perf_counter() < deadline
    ):
        case = dict(
            name="confirmation_seed7",
            epochs=winner["best"]["epoch"],
            resume_baseline=False,
            overrides=dict(winner["config"], seed=cfg["confirmation_seed"]),
        )
        confirmation = run_case(
            case,
            base,
            weights,
            train,
            val,
            identity,
            a.output / case["name"],
            deadline,
            categories,
        )
    if winner:
        best = winner["best"]
        predictions = Path(best["checkpoint"]).parent
        # Inherited best points to the original folder with existing NPZ files.
        weak_visuals(
            val, predictions, a.output / "selected_weak_visuals", cfg["weak_categories"]
        )
    summary = dict(
        baseline=baseline,
        experiments=results,
        winner=winner["name"] if winner else None,
        confirmation=confirmation,
        selection_gain=cfg["minimum_ap_gain"],
        elapsed_seconds=time.perf_counter() - started,
        budget_seconds=cfg["budget_seconds"],
        resume_scope=a.resume_case if a.resume else None,
        test_used=False,
        **memory(),
    )
    if fixed_results is not None:
        summary["fixed_comparisons"] = fixed_results
        summary["reference"] = reference_receipt
    dump(a.output / "summary.json", summary)
    print(
        "FINISHED", summary["winner"], "seconds", summary["elapsed_seconds"], flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", type=Path, default=Path("configs/module3_config_comparison.json")
    )
    p.add_argument("--resume", type=Path)
    p.add_argument("--resume-case")
    p.add_argument(
        "--deadline-unix",
        type=float,
        help="Preserve the original absolute deadline when recovering an interrupted process",
    )
    p.add_argument(
        "--validate-only",
        action="store_true",
        help="Check manifest and all input bytes without initializing a model",
    )
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
