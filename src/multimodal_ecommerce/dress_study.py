"""Bounded dress experiments on fresh forwards and unchanged official subsets."""

from __future__ import annotations

import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from multimodal_ecommerce.ap50_head import ap50_targets, fit_head, rescore
from multimodal_ecommerce.dress_inference import (
    atomic_json,
    completed,
    paths,
    prepare,
    read,
    run_workers,
    verify,
)
from multimodal_ecommerce.dress_repair import (
    apply_adaptation,
    candidate_key,
    classification_targets,
    diagnose_dresses,
    fit_classifier,
    upgrade_gate,
)
from multimodal_ecommerce.grounded_segmentation import (
    digest,
    dump,
    gt_arrays,
    iter_rows,
    load_prediction,
    mapped_row,
    save_prediction,
)
from multimodal_ecommerce.regression_metrics import evaluate_curves, prediction_errors
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.segmentation_release import load_heads, load_release


def freeze(root):
    """Freeze experiment code separately from the upstream execution protocol."""
    root = Path(root)
    spec = verify(root)
    files = [
        Path(__file__),
        Path("src/multimodal_ecommerce/dress_repair.py"),
        Path("src/multimodal_ecommerce/dress_runtime.py"),
        Path("src/multimodal_ecommerce/dress_reporting.py"),
        Path("src/multimodal_ecommerce/segmentation_release.py"),
        Path("scripts/module3_dress_repair.py"),
        Path("src/multimodal_ecommerce/regression_metrics.py"),
        Path("scripts/module3_class_regression.py"),
        Path("scripts/module3_grounded.py"),
    ]
    protocol = dict(
        inference_identity=digest(spec),
        files={str(p): sha256_file(p) for p in files},
        rule="fixed train512/development500/known5000; no holdout or test",
        full_model_forwards_required=True,
        seed_for_export=42,
    )
    path = root / "experiment_protocol.json"
    if path.exists() and read(path) != protocol:
        raise ValueError("Frozen experimental source/config changed")
    if not path.exists():
        dump(path, protocol)
    return spec, protocol


def load_fresh(root, split, row, identity):
    if completed(root, split, row, identity) is None:
        raise ValueError("Missing fresh model forward: " + row["image_id"])
    stem = paths(root, split, row)
    raw = load_prediction(stem.with_suffix(".npz"))
    with np.load(stem.with_suffix(".features.npz"), allow_pickle=False) as f:
        x = f["features"].copy()
    return raw, x


def overlap_record(root, split, row, raw, identity):
    """Annotation access is confined to this independent evaluator."""
    from module3_class_regression import _groups, _mask_overlaps
    from module3_grounded import bbox_overlaps

    stem = paths(root, split, row)
    target = Path(root) / "overlaps" / split / (stem.name + ".json")
    prediction_hash = sha256_file(stem.with_suffix(".npz"))
    if target.exists():
        cached = read(target)
        if (
            cached["identity"] != identity
            or cached["prediction_sha256"] != prediction_hash
            or digest(cached["data"]) != cached["data_sha256"]
        ):
            raise ValueError("Evaluator cache changed")
        return cached["data"]
    gtlabels, gtmasks, gtboxes = gt_arrays(mapped_row(row))
    data = dict(
        image_id=row["image_id"],
        gt_labels=gtlabels.tolist(),
        leaf_labels=[o["category_id"] for o in row["objects"]],
        labels=raw["labels"].tolist(),
        scores=raw["scores"].tolist(),
        mask_ious=_mask_overlaps(raw["masks"], gtmasks).tolist(),
        box_ious=bbox_overlaps(raw["boxes"], gtboxes).tolist(),
        groups=_groups(row),
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    dump(
        target,
        dict(
            identity=identity,
            prediction_sha256=prediction_hash,
            data_sha256=digest(data),
            data=data,
        ),
    )
    return data


def compact_for(raw_record, prediction):
    return dict(
        raw_record,
        labels=prediction["labels"].tolist(),
        scores=prediction["scores"].tolist(),
    )


def build_training(root):
    """Generate targets solely from the 512 fresh official-train predictions."""
    root = Path(root)
    spec, protocol = freeze(root)
    identity = digest(spec)
    output = root / "training_arrays.npz"
    receipt = root / "training_arrays.json"
    if receipt.exists():
        r = read(receipt)
        if r["protocol"] != digest(protocol) or sha256_file(output) != r["sha256"]:
            raise ValueError("Training array provenance changed")
        with np.load(output, allow_pickle=False) as data:
            return {k: data[k].copy() for k in data.files}
    arrays = defaultdict(list)
    inputs = {}
    for row in iter_rows(root / "subsets/train.jsonl"):
        raw, x = load_fresh(root, "train", row, identity)
        record = overlap_record(root, "train", row, raw, identity)
        overlaps = np.asarray(record["mask_ious"], float).reshape(
            len(x), len(record["gt_labels"])
        )
        arrays["features"].append(x)
        arrays["labels"].append(raw["labels"])
        arrays["quality_targets"].append(
            ap50_targets(raw["labels"], np.asarray(record["gt_labels"]), overlaps)
        )
        arrays["class_targets"].append(
            classification_targets(record["gt_labels"], overlaps)
        )
        inputs[row["image_id"]] = sha256_file(
            paths(root, "train", row).with_suffix(".json")
        )
    values = {k: np.concatenate(v) for k, v in arrays.items()}
    temp = output.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **values)
    os.replace(temp, output)
    dump(
        receipt,
        dict(
            protocol=digest(protocol),
            sha256=sha256_file(output),
            images=512,
            source_receipts=inputs,
            class_counts=dict(Counter(map(str, values["class_targets"].tolist()))),
        ),
    )
    return values


def checkpoint(root, name, trainer, x, y, settings, protocol):
    """Immutable trained checkpoint, optimizer/RNG and settings retained."""
    import torch

    target = Path(root) / "checkpoints" / (name + ".pt")
    target.parent.mkdir(parents=True, exist_ok=True)
    identity = digest(
        dict(
            protocol=protocol,
            training=sha256_file(Path(root) / "training_arrays.json"),
            settings=settings,
        )
    )
    if target.exists():
        receipt = read(target.with_suffix(".json"))
        if receipt["identity"] != identity or receipt["sha256"] != sha256_file(target):
            raise ValueError("Checkpoint provenance changed")
        return torch.load(target, map_location="cpu", weights_only=True)
    result = trainer(x, y, settings)
    result["identity"] = identity
    temp = target.with_suffix(".tmp.pt")
    torch.save(result, temp)
    os.replace(temp, target)
    dump(
        target.with_suffix(".json"),
        dict(
            identity=identity,
            sha256=sha256_file(target),
            settings=settings,
            seconds=result["seconds"],
            last_loss=result["losses"][-1],
        ),
    )
    return result


def _train(root):
    root = Path(root)
    spec, protocol = freeze(root)
    cfg = spec["config"]
    arrays = build_training(root)
    x = arrays["features"]
    labels = arrays["labels"]
    selected = labels == 3
    y = arrays["quality_targets"][selected]
    counts = dict(
        instances=int(selected.sum()),
        positive=int(y.sum()),
        negative=int(len(y) - y.sum()),
    )
    disabled = {}
    models = {}
    classifier_models = {}
    if (
        min(counts["positive"], counts["negative"])
        >= cfg["minimum_positive_and_negative"]
    ):
        for architecture in cfg["architectures"]:
            for seed in cfg["seeds"]:
                name = f"dress_{architecture}_{seed}"
                settings = dict(cfg, architecture=architecture, seed=seed, category="3")
                models[f"{architecture}_{seed}"] = checkpoint(
                    root, name, fit_head, x[selected], y, settings, protocol
                )
    else:
        disabled["D1"] = "Insufficient positive/negative dress candidates"
    class_counts = np.bincount(
        arrays["class_targets"][arrays["class_targets"] >= 0], minlength=4
    )
    if class_counts.min() >= cfg["minimum_positive_and_negative"]:
        for seed in cfg["seeds"]:
            settings = dict(cfg, architecture="mlp16_4class", seed=seed)
            classifier_models[seed] = checkpoint(
                root,
                f"classifier_{seed}",
                fit_classifier,
                x,
                arrays["class_targets"],
                settings,
                protocol,
            )
    else:
        disabled["D2"] = "Insufficient class counts: " + str(class_counts.tolist())
    dump(
        root / "training_summary.json",
        dict(
            status="completed",
            dress_quality_counts=counts,
            classifier_counts=class_counts.tolist(),
            ignored=int((arrays["class_targets"] < 0).sum()),
            disabled=disabled,
            large_model_training=False,
            train_images=512,
            export_seed=42,
        ),
    )
    return models, classifier_models


def train(root):
    """Serialize checkpoint fitting across pipeline and explicit train commands."""
    from module3_grounded_prompt import exclusive

    root = Path(root)
    with exclusive(root / "training"):
        return _train(root)


def development(root):
    """Select on development only; formal feedback cannot change this decision."""
    root = Path(root)
    spec, protocol = freeze(root)
    cfg = spec["config"]
    identity = digest(spec)
    if (root / "decision.json").exists():
        decision = read(root / "decision.json")
        if decision["experiment_identity"] != digest(protocol):
            raise ValueError("Decision identity changed")
        return decision
    models, classifiers = train(root)
    heads = load_heads(load_release(Path(cfg["baseline_release"])))
    records = []
    images = []
    for row in iter_rows(root / "subsets/development.jsonl"):
        raw, x = load_fresh(root, "development", row, identity)
        records.append(overlap_record(root, "development", row, raw, identity))
        # Selection only needs scores/categories. Do not retain 500 full-resolution
        # dense mask tensors in memory; evaluation overlaps are already frozen.
        images.append(({k: v for k, v in raw.items() if k != "masks"}, x))
    baseline_rows = [
        compact_for(r, rescore(raw, x, heads, 0.5))
        for r, (raw, x) in zip(records, images)
    ]
    baseline = evaluate_curves(baseline_rows, "mask_ious")
    variants = {}
    details = {}
    model_specs = {}
    for architecture in cfg["architectures"]:
        key = f"{architecture}_42"
        if key not in models:
            continue
        name = "D1_" + architecture
        rows = [
            compact_for(r, apply_adaptation(raw, x, heads, models[key])[0])
            for r, (raw, x) in zip(records, images)
        ]
        variants[name] = evaluate_curves(rows, "mask_ious")
        model_specs[name] = dict(
            dress_architecture=architecture, correction_threshold=None
        )
    if variants:
        best_d1 = sorted(variants, key=lambda n: candidate_key(n, variants[n]))[0]
        arch = model_specs[best_d1]["dress_architecture"]
    else:
        arch = None
    if classifiers:
        for threshold in cfg["classification_thresholds"]:
            name = f"D2_{threshold}"
            dress = models.get(f"{arch}_42")
            rows = [
                compact_for(
                    r,
                    apply_adaptation(raw, x, heads, dress, classifiers[42], threshold)[
                        0
                    ],
                )
                for r, (raw, x) in zip(records, images)
            ]
            variants[name] = evaluate_curves(rows, "mask_ious")
            model_specs[name] = dict(
                dress_architecture=arch, correction_threshold=threshold
            )
    if not variants:
        # Preserve the requested complete fresh-inference campaign even when
        # train coverage cannot support a new head. Never fake a trained model.
        variants["D0_baseline"] = baseline
        model_specs["D0_baseline"] = dict(
            dress_architecture=None, correction_threshold=None
        )
    for name, metrics in variants.items():
        choice = model_specs[name]
        dress = models.get(f"{choice['dress_architecture']}_7")
        classifier = (
            classifiers.get(7) if choice["correction_threshold"] is not None else None
        )
        repeat_rows = [
            compact_for(
                r,
                apply_adaptation(
                    raw, x, heads, dress, classifier, choice["correction_threshold"]
                )[0],
            )
            for r, (raw, x) in zip(records, images)
        ]
        repeat = evaluate_curves(repeat_rows, "mask_ious")
        a = baseline["per_class"]["3"]
        b = repeat["per_class"]["3"]
        details[name] = dict(
            settings=choice,
            gate=upgrade_gate(baseline, metrics, cfg),
            seed7=repeat,
            seed7_direction_agrees=b["ap"] > a["ap"] and b["ap50"] > a["ap50"],
        )
    eligible = [n for n in variants if details[n]["gate"]["passed"]]
    chosen = sorted(
        eligible or list(variants), key=lambda n: candidate_key(n, variants[n])
    )[0]
    decision = dict(
        selected=chosen,
        settings=model_specs[chosen],
        development_gate_passed=bool(eligible),
        seed7_direction_agrees=details[chosen]["seed7_direction_agrees"],
        export_seed=42,
        experiment_identity=digest(protocol),
        baseline=baseline,
        candidates=variants,
        details=details,
        formal_role="known_diagnostic_not_unseen_confirmation",
        test_used=False,
    )
    checkpoints = {}
    if model_specs[chosen]["dress_architecture"]:
        path = (
            root
            / "checkpoints"
            / f"dress_{model_specs[chosen]['dress_architecture']}_42.pt"
        )
        checkpoints["dress"] = dict(path=str(path), sha256=sha256_file(path))
    if model_specs[chosen]["correction_threshold"] is not None:
        path = root / "checkpoints/classifier_42.pt"
        checkpoints["classifier"] = dict(path=str(path), sha256=sha256_file(path))
    decision["checkpoints"] = checkpoints
    dump(
        root / "development_metrics.json", dict(baseline=baseline, candidates=variants)
    )
    dump(root / "development_compact.json", dict(baseline=baseline_rows))
    dump(root / "decision.json", decision)
    print("FROZEN_CANDIDATE", chosen, "development_gate", bool(eligible), flush=True)
    return decision


def load_candidate(decision):
    import torch

    heads = {}
    for name, item in decision["checkpoints"].items():
        if sha256_file(Path(item["path"])) != item["sha256"]:
            raise ValueError("Frozen candidate checkpoint changed")
        heads[name] = torch.load(item["path"], map_location="cpu", weights_only=True)
    return heads


def evaluate(root, split):
    """Full independent evaluation; label/mask dimensions and order are preserved."""
    from multimodal_ecommerce.ap50_batch_report import supporting
    from multimodal_ecommerce.instance_confusion import InstanceConfusion

    root = Path(root)
    spec, protocol = freeze(root)
    identity = digest(spec)
    decision = read(root / "decision.json")
    if decision["experiment_identity"] != digest(protocol):
        raise ValueError("Wrong decision identity")
    frozen_decision = sha256_file(root / "decision.json")
    candidate = load_candidate(decision)
    fixed = load_heads(load_release(Path(spec["config"]["baseline_release"])))
    allrows = list(iter_rows(root / "subsets" / (split + ".jsonl")))
    if len(allrows) != spec["config"]["counts"][split]:
        raise ValueError("Incomplete manifest")
    compacts = dict(baseline=[], candidate=[])
    diagnostics = {n: [] for n in compacts}
    reverses = {n: [] for n in compacts}
    confusions = {n: InstanceConfusion(classes=3) for n in compacts}
    changes_all = []
    completed_receipts = {}
    case_lists = defaultdict(list)
    output = root / "evaluation" / split
    output.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(sorted(allrows, key=lambda r: r["image_id"])):
        raw, x = load_fresh(root, split, row, identity)
        record = overlap_record(root, split, row, raw, identity)
        baseline = rescore(raw, x, fixed, 0.5)
        pred, changes = apply_adaptation(
            raw,
            x,
            fixed,
            candidate.get("dress"),
            candidate.get("classifier"),
            decision["settings"]["correction_threshold"],
        )
        changes_all.extend(dict(image_id=row["image_id"], **event) for event in changes)
        gtlabels, gtmasks, _ = gt_arrays(mapped_row(row))
        mi = np.asarray(record["mask_ious"], float).reshape(
            len(raw["labels"]), len(gtlabels)
        )
        bi = np.asarray(record["box_ious"], float).reshape(mi.shape)
        for name, prediction in [("baseline", baseline), ("candidate", pred)]:
            compacts[name].append(compact_for(record, prediction))
            confusions[name].update(
                gtlabels, prediction["labels"], prediction["scores"], mi
            )
            diag = diagnose_dresses(row, prediction, mi, bi, gtlabels, gtmasks)
            diagnostics[name].extend(diag["targets"])
            reverses[name].extend(diag["reverse_candidates"])
            for event in diag["targets"]:
                for reason in event["reasons"]:
                    if (
                        row["image_id"] not in case_lists[reason]
                        and len(case_lists[reason]) < 6
                    ):
                        case_lists[reason].append(row["image_id"])
        # Geometry must be byte-identical even when a category is corrected.
        if not np.array_equal(baseline["masks"], pred["masks"]) or not np.array_equal(
            baseline["boxes"], pred["boxes"]
        ):
            raise ValueError("Class/score adaptation changed geometry")
        stem = row["image_id"].replace("/", "_")
        target = output / "predictions" / (stem + ".npz")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            r = read(target.with_suffix(".json"))
            if (
                r["decision_sha256"] != frozen_decision
                or sha256_file(target) != r["sha256"]
            ):
                raise ValueError("Committed candidate prediction changed")
        else:
            save_prediction(target, pred, (row["height"], row["width"]))
            dump(
                target.with_suffix(".json"),
                dict(
                    decision_sha256=frozen_decision,
                    sha256=sha256_file(target),
                    fresh_prediction_sha256=sha256_file(
                        paths(root, split, row).with_suffix(".npz")
                    ),
                    changes=changes,
                ),
            )
        completed_receipts[row["image_id"]] = read(
            paths(root, split, row).with_suffix(".json")
        )
        if (i + 1) % 100 == 0:
            atomic_json(
                output / "progress.json",
                dict(processed=i + 1, total=len(allrows), status="evaluating"),
            )
            print("EVALUATED", split, i + 1, flush=True)
    metrics = {n: evaluate_curves(v, "mask_ious") for n, v in compacts.items()}
    boxmetrics = {n: evaluate_curves(v, "box_ious") for n, v in compacts.items()}
    gate = upgrade_gate(metrics["baseline"], metrics["candidate"], spec["config"])
    dump(output / "metrics.json", metrics)
    dump(output / "bbox_metrics.json", boxmetrics)
    dump(output / "compact.json", compacts)
    dump(output / "gate.json", gate)
    dump(
        output / "supporting_metrics.json",
        {n: supporting(v) for n, v in compacts.items()},
    )
    dump(
        output / "ranking_diagnostics.json",
        {n: prediction_errors(v) for n, v in compacts.items()},
    )
    dump(output / "confusion.json", {n: c.compute() for n, c in confusions.items()})
    dump(
        output / "dress_events.json",
        dict(
            targets=diagnostics,
            reverse_candidates=reverses,
            geometric_events_are_not_visual_confirmation=True,
        ),
    )
    dump(output / "class_changes.json", changes_all)
    summary = {}
    for name, events in diagnostics.items():
        leaves = {}
        for leaf in (10, 11, 12, 13):
            selected = [e for e in events if e["leaf_category_id"] == leaf]
            leaves[str(leaf)] = dict(
                gt=len(selected),
                counts=dict(Counter(r for e in selected for r in e["reasons"])),
            )
        summary[name] = dict(
            gt=len(events),
            counts=dict(Counter(r for e in events for r in e["reasons"])),
            by_leaf=leaves,
            reverse_geometric_candidates=len(reverses[name]),
        )
    dump(output / "dress_summary.json", summary)
    groups = {}
    for name, records in compacts.items():
        member = defaultdict(list)
        for r in records:
            for g in r["groups"]:
                member[g].append(r)
        groups[name] = {
            g: evaluate_curves(v, "mask_ious") for g, v in sorted(member.items())
        }
    dump(output / "groups.json", groups)
    _cases(root, split, allrows, case_lists, fixed, candidate, decision, compacts)
    receipts = list(completed_receipts.values())
    dump(
        output / "run_receipt.json",
        dict(
            status="completed",
            images=len(allrows),
            decision_sha256=frozen_decision,
            actual_calls={
                k: sum(r["calls"][k] for r in receipts)
                for k in ("dino", "sam_encode", "sam_decode")
            },
            process_seconds_sum=sum(r["wall_seconds"] for r in receipts),
            max_worker_rss_bytes=max(r["max_rss_bytes"] for r in receipts),
            historical_prediction_reused=False,
            gt_used_by_predictor=False,
            test_used=False,
            fresh_prediction_receipt_hashes={
                r["image_id"]: sha256_file(
                    paths(root, split, dict(image_id=r["image_id"])).with_suffix(
                        ".json"
                    )
                )
                for r in receipts
            },
        ),
    )
    atomic_json(
        output / "progress.json",
        dict(processed=len(allrows), total=len(allrows), status="completed"),
    )
    return metrics, gate


def _cases(root, split, rows, case_lists, fixed, candidate, decision, compacts):
    from multimodal_ecommerce.grounded_scoring_report import _draw

    byid = {r["image_id"]: r for r in rows}
    types = defaultdict(list)
    for a, b in zip(compacts["baseline"], compacts["candidate"]):

        def best_dress(r):
            mi = np.asarray(r["mask_ious"]).reshape(
                len(r["labels"]), len(r["gt_labels"])
            )
            return sum(
                max(mi[np.asarray(r["labels"]) == 3, k], default=0.0)
                for k, c in enumerate(r["gt_labels"])
                if c == 3
            )

        delta = best_dress(b) - best_dress(a)
        if any(c == 3 for c in a["gt_labels"]):
            ap_before = evaluate_curves([a], "mask_ious")["per_class"]["3"]["ap"]
            ap_after = evaluate_curves([b], "mask_ious")["per_class"]["3"]["ap"]
            ranking_delta = ap_after - ap_before
            kind = (
                "improved"
                if ranking_delta > 1e-8
                else ("regressed" if ranking_delta < -1e-8 else "unchanged_image_ap")
            )
            if len(types[kind]) < 6:
                types[kind].append(a["image_id"])
            if abs(delta) > 1e-8:
                geometry_kind = (
                    "improved_class_coverage"
                    if delta > 0
                    else "regressed_class_coverage"
                )
                if len(types[geometry_kind]) < 6:
                    types[geometry_kind].append(a["image_id"])
    allcases = dict(case_lists)
    allcases.update(types)
    selected = sorted({i for ids in allcases.values() for i in ids})
    spec = verify(root)
    identity = digest(spec)
    for image_id in selected:
        row = byid[image_id]
        raw, x = load_fresh(root, split, row, identity)
        base = rescore(raw, x, fixed, 0.5)
        pred, _ = apply_adaptation(
            raw,
            x,
            fixed,
            candidate.get("dress"),
            candidate.get("classifier"),
            decision["settings"]["correction_threshold"],
        )
        _draw(
            row,
            [("H1_AP50 fresh", base), (decision["selected"], pred)],
            root
            / "evaluation"
            / split
            / "cases"
            / (image_id.replace("/", "_") + ".png"),
        )
    dump(
        root / "evaluation" / split / "cases/selection.json",
        dict(
            rule="first six sorted image IDs per event/outcome",
            groups=allcases,
            image_ids=selected,
            note="Improved/regressed use per-image dress AP, not dataset AP; class coverage changes are tagged separately",
        ),
    )


def check_parity(root):
    """Fresh first five vs historical outputs; legacy input is comparison only."""
    root = Path(root)
    spec = verify(root)
    checks = []
    for row in list(iter_rows(root / "subsets/development.jsonl"))[:5]:
        raw, x = load_fresh(root, "development", row, digest(spec))
        old = load_prediction(
            Path(spec["config"]["historical_development"])
            / (row["image_id"].replace("/", "_") + ".npz")
        )
        fields = {
            k: bool(np.array_equal(raw[k], old[k]))
            for k in (
                "labels",
                "masks",
                "boxes",
                "scores",
                "alias_indices",
                "alias_scores",
            )
        }
        checks.append(
            dict(image_id=row["image_id"], checks=fields, passed=all(fields.values()))
        )
    if not all(c["passed"] for c in checks):
        raise ValueError("First-five parity failed; investigate before continuing")
    dump(
        root / "parity.json",
        dict(
            status="passed",
            images=5,
            results=checks,
            historical_used_for_comparison_only=True,
        ),
    )


def infer_checked(root, split, workers, start=0, stop=None):
    """Record incomplete IDs on a worker failure; never turn exceptions into masks."""
    try:
        return run_workers(root, split, workers, start, stop)
    except Exception as exc:
        spec = verify(root)
        rows = list(iter_rows(root / "subsets" / (split + ".jsonl")))[start:stop]
        pending = []
        for row in rows:
            try:
                if completed(root, split, row, digest(spec)) is None:
                    pending.append(row["image_id"])
            except Exception:
                pending.append(row["image_id"])
        atomic_json(
            root / ("failed_" + split + ".json"),
            dict(
                status="failed_not_a_negative_scientific_result",
                error=repr(exc),
                pending_or_corrupt_ids=pending,
                split=split,
                created_unix=time.time(),
            ),
        )
        raise


def dispatch(args):
    """Implement the complete authorized queue without a wall-clock stop at 4h."""
    root = args.output
    if args.command in ("run", "resume"):
        from module3_grounded_prompt import exclusive

        prepare(root, args.config)
        with exclusive(root / "pipeline"):
            started = time.time()
            freeze(root)
            infer_checked(root, "development", 2, 0, 5)
            check_parity(root)
            infer_checked(root, "development", 2, 0, 20)
            workers = (
                read(root / "throughput_preflight.json")["workers"]
                if (root / "throughput_preflight.json").exists()
                else 2
            )
            for split in ("train", "development"):
                infer_checked(root, split, workers)
            development(root)
            evaluate(root, "development")
            infer_checked(root, "formal", workers)
            evaluate(root, "formal")
            from multimodal_ecommerce.dress_reporting import finish

            finish(root)
            atomic_json(
                root / "completed.json",
                dict(
                    status="completed",
                    seconds_this_attempt=time.time() - started,
                    actual_unique_images=6012,
                    github_uploaded=False,
                    test_used=False,
                ),
            )
    elif args.command == "train":
        development(root)
    elif args.command in ("diagnose", "evaluate"):
        evaluate(root, args.split)
    elif args.command == "report":
        from multimodal_ecommerce.dress_reporting import report

        report(root)
