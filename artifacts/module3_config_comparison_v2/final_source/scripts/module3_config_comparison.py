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


def memory():
    # macOS ru_maxrss is bytes. This is process lifetime high-water RSS, not epoch peak.
    import sys

    return dict(
        process_max_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        * (1 if sys.platform == "darwin" else 1024)
    )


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
        ),
        path,
    )


def restore_state(path, model, opt, config, identity):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["config"] != config or state["identity"] != identity:
        raise ValueError("Resume configuration or subset mismatch")
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    return state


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
    if resume_path:
        resumed = restore_state(resume_path, model, opt, config, identity)
        first_epoch = resumed["epoch"] + 1
        next_index = resumed["next_index"]
        step = resumed["step"]
        epochs = resumed.get("epochs", epochs)
        initial_bn = batchnorm_snapshot(model)
        if resumed.get("pending_validation"):
            ep = folder / f'epoch_{resumed["epoch"]:02}'
            ep.mkdir()
            metrics = evaluate_budget(model, val, ep, deadline, categories)
            dump(
                ep / "report.json",
                dict(epoch=resumed["epoch"], metrics=metrics, resumed_validation=True),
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
            )
    for epoch in range(first_epoch, case["epochs"] + 1):
        logs = []
        begin = time.perf_counter()
        for index, row in enumerate(train):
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
    deadline = started + cfg["budget_seconds"]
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
    if len(train) != 211 or len(val) != 106:
        raise ValueError("Frozen subset size mismatch")
    for split, rows in [("train", train), ("validation", val)]:
        if any(r["split"] != split or not r["eligible"] for r in rows):
            raise ValueError("Split/quality mismatch")
    weights = Path(cfg["weights"])
    if (
        sha256_file(Path(cfg["subsets"])) != source_protocol["identity"]["subsets"]
        or sha256_file(weights) != source_protocol["identity"]["weights"]
    ):
        raise ValueError("Source content changed")
    for r in train + val:
        if (
            sha256_file(Path(r["image_path"])) != r["image_sha256"]
            or sha256_file(Path(r["annotation_path"])) != r["annotation_sha256"]
        ):
            raise ValueError("Input file changed")
    a.output.mkdir(parents=True, exist_ok=False)
    identity = dict(
        parent=source_protocol["identity"],
        comparison_config_sha256=sha256_file(a.config),
    )
    protocol = dict(
        configuration=cfg,
        base=base,
        identity=identity,
        source_sha256=sha256_file(Path(__file__)),
        test_used=False,
        start_unix=time.time(),
        scope="development_only_fixed_211_106",
    )
    dump(a.output / "protocol.json", protocol)
    categories = json.loads(
        Path("data/module3_segmentation_official_v2/categories.json").read_text()
    )
    baseline = analyse_saved(
        val,
        parent / "dev_epoch_5",
        a.output / "baseline_diagnostics",
        categories,
        cfg["weak_categories"],
    )
    reference = json.loads((parent / "dev_epoch_5/report.json").read_text())["metrics"]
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
        )
        results.append(result)
        dump(a.output / "results.json", results)
    eligible = candidates(results, baseline, cfg["minimum_ap_gain"])
    winner = (
        max(
            eligible,
            key=lambda r: (r["best"]["ap"], r["best"]["ap50"], -r["best"]["epoch"]),
        )
        if eligible
        else None
    )
    confirmation = None
    if winner and not a.resume and time.perf_counter() < deadline:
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
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
