"""Fixed six-arm dress experiment and independent evaluator; never tunes on 5000."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import os
import time

import numpy as np

from multimodal_ecommerce.ap50_head import fit_head
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_quality import FACTORS, gate, geometry_summary, quality_targets, score_branch
from multimodal_ecommerce.dress_quality_inference import (
    branches_for, completed, load_fresh, prepare, progress, run_workers, stem, verify)
from multimodal_ecommerce.dress_repair import apply_adaptation, diagnose_dresses
from multimodal_ecommerce.dress_study import load_candidate
from multimodal_ecommerce.grounded_segmentation import (
    digest, dump, gt_arrays, iter_rows, load_prediction, mapped_row, save_prediction)
from multimodal_ecommerce.regression_metrics import evaluate_curves, prediction_errors
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.segmentation_release import load_heads, load_release


def freeze(root):
    root = Path(root)
    p = verify(root)
    files = [Path(__file__), Path("scripts/module3_dress_quality.py"),
             Path("src/multimodal_ecommerce/dress_quality_reporting.py"),
             Path("src/multimodal_ecommerce/dress_quality_runtime.py"),
             Path("src/multimodal_ecommerce/regression_metrics.py"),
             Path("scripts/module3_class_regression.py"),
             Path("scripts/module3_grounded.py")]
    protocol = dict(inference_identity=digest(p),
                    files={str(f): sha256_file(f) for f in files}, export_seed=42,
                    selection="development500_only; one frozen candidate on known5000",
                    minimum_each_dress_ap_gain=.01, actual_geometry_gain_required=True)
    path = root / "experiment_protocol.json"
    if path.exists() and read(path) != protocol:
        raise ValueError("Experiment code/protocol changed")
    if not path.exists():
        dump(path, protocol)
    return p, protocol


def baseline_heads(p):
    release = load_release(Path(p["config"]["baseline_release"]))
    return load_heads(release), load_candidate(release["dress_decision"])["dress"]


def overlap(root, split, row, branch, raw, identity):
    from module3_class_regression import _groups, _mask_overlaps
    from module3_grounded import bbox_overlaps
    path = Path(root) / "overlaps" / split / branch / (row["image_id"].replace("/", "_")+".json")
    pred_hash = sha256_file(stem(root, split, row, branch).with_suffix(".npz"))
    if path.exists():
        r = read(path)
        if r["identity"] != identity or r["prediction_sha256"] != pred_hash or digest(r["data"]) != r["content_sha256"]:
            raise ValueError("Evaluator overlap cache changed")
        return r["data"]
    labels, masks, boxes = gt_arrays(mapped_row(row))
    data = dict(image_id=row["image_id"], gt_labels=labels.tolist(),
                labels=raw["labels"].tolist(), scores=raw["scores"].tolist(),
                mask_ious=_mask_overlaps(raw["masks"], masks).tolist(),
                box_ious=bbox_overlaps(raw["boxes"], boxes).tolist(), groups=_groups(row))
    path.parent.mkdir(parents=True, exist_ok=True)
    dump(path, dict(identity=identity, prediction_sha256=pred_hash,
                    content_sha256=digest(data), data=data))
    return data


def training(root):
    import torch
    root = Path(root)
    p, protocol = freeze(root)
    fixed, old_dress = baseline_heads(p)
    cfg = p["config"]
    models, stats = {}, {}
    for branch in FACTORS:
        path = root / "training" / (branch+".npz")
        receipt = path.with_suffix(".json")
        if receipt.exists():
            r = read(receipt)
            if r["identity"] != digest(protocol) or r["sha256"] != sha256_file(path):
                raise ValueError("Training arrays changed")
            with np.load(path, allow_pickle=False) as data:
                arrays = {k: data[k].copy() for k in data.files}
        else:
            xs, binary, quality = [], [], []
            sources = {}
            for row in iter_rows(root / "subsets/train.jsonl"):
                raw, x = load_fresh(root, "train", row, digest(p), list(FACTORS), branch)
                record = overlap(root, "train", row, branch, raw, digest(p))
                mi = np.asarray(record["mask_ious"], float).reshape(len(x), len(record["gt_labels"]))
                selected = raw["labels"] == 3
                xs.append(x[selected])
                binary.append(quality_targets(raw["labels"], record["gt_labels"], mi, "binary")[selected])
                quality.append(quality_targets(raw["labels"], record["gt_labels"], mi, "quality")[selected])
                sources[row["image_id"]] = sha256_file(stem(root, "train", row).with_suffix(".json"))
            arrays = dict(features=np.concatenate(xs), binary=np.concatenate(binary), quality=np.concatenate(quality))
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **arrays)
            dump(receipt, dict(identity=digest(protocol), sha256=sha256_file(path),
                               images=512, sources=sources, train_only=True))
        stats[branch] = dict(instances=len(arrays["binary"]), positives=int(arrays["binary"].sum()),
                             quality_target_sum=float(arrays["quality"].sum()))
        if min(stats[branch]["positives"], stats[branch]["instances"]-stats[branch]["positives"]) < 20:
            raise ValueError("Insufficient train support; do not fabricate a fitted head")
        for objective in cfg["objectives"]:
            for seed in cfg["seeds"]:
                name = f"{branch}_{objective}_{seed}"
                cp = root / "checkpoints" / (name+".pt")
                settings = dict(cfg, category="3", architecture="linear", seed=seed,
                                branch=branch, objective=objective)
                identity = digest(dict(protocol=digest(protocol), training=sha256_file(receipt), settings=settings))
                if cp.exists():
                    r = read(cp.with_suffix(".json"))
                    if r["identity"] != identity or r["sha256"] != sha256_file(cp):
                        raise ValueError("Checkpoint provenance changed")
                    model = torch.load(cp, map_location="cpu", weights_only=True)
                else:
                    model = fit_head(arrays["features"], arrays[objective], settings)
                    model.update(identity=identity, target_kind=objective,
                                 target_sum=float(arrays[objective].sum()),
                                 nonzero_targets=int((arrays[objective] > 0).sum()))
                    # Legacy fit_head calls soft target sum 'positive_instances'; avoid a misleading count.
                    if objective == "quality":
                        model.pop("positive_instances", None)
                    cp.parent.mkdir(parents=True, exist_ok=True)
                    temp = cp.with_suffix(".tmp.pt")
                    torch.save(model, temp)
                    os.replace(temp, cp)
                    dump(cp.with_suffix(".json"), dict(identity=identity, sha256=sha256_file(cp),
                                                       seconds=model["seconds"], loss=model["losses"][-1],
                                                       settings=settings))
                models[name] = model
    refit = models["G0_binary_42"]
    checks = {k: bool(np.allclose(refit[k].numpy(), old_dress[k].numpy(), atol=1e-6, rtol=0))
              for k in ("mean", "scale")}
    checks.update({"model_"+k: bool(np.allclose(v.numpy(), old_dress["model"][k].numpy(), atol=1e-6, rtol=0))
                   for k, v in refit["model"].items()})
    dump(root / "training_reproduction.json", dict(passed=all(checks.values()), checks=checks, counts=stats))
    if not all(checks.values()):
        raise ValueError("G0 binary refit differs from current v3; inspect before selecting")
    return models, fixed, old_dress


def sort_key(name, metrics):
    branch = name.split("_")[0]
    dress = metrics["per_class"]["3"]
    return (-dress["ap"], -dress["ap50"], -dress["ap75"], FACTORS[branch], name)


def select(root):
    root = Path(root)
    p, protocol = freeze(root)
    path = root / "decision.json"
    if path.exists():
        d = read(path)
        if d["experiment_identity"] != digest(protocol):
            raise ValueError("Frozen candidate identity changed")
        return d
    models, fixed, old_dress = training(root)
    names = [f"{b}_{o}" for b in FACTORS for o in p["config"]["objectives"]]
    compacts = {n: [] for n in names}
    repeat = {n: [] for n in names if n != "G0_binary"}
    for row in sorted(iter_rows(root / "subsets/development.jsonl"), key=lambda r: r["image_id"]):
        base, bx = load_fresh(root, "development", row, digest(p), list(FACTORS), "G0")
        for branch in FACTORS:
            raw, x = (base, bx) if branch == "G0" else load_fresh(root, "development", row, digest(p), list(FACTORS), branch)
            record = overlap(root, "development", row, branch, raw, digest(p))
            for objective in p["config"]["objectives"]:
                name = f"{branch}_{objective}"
                head = old_dress if name == "G0_binary" else models[name+"_42"]
                pred = score_branch(raw, x, base, bx, fixed, head)
                compacts[name].append(dict(record, scores=pred["scores"].tolist()))
                if name in repeat:
                    pred7 = score_branch(raw, x, base, bx, fixed, models[name+"_7"])
                    repeat[name].append(dict(record, scores=pred7["scores"].tolist()))
    metrics = {n: evaluate_curves(rows, "mask_ious") for n, rows in compacts.items()}
    geometry = {n: geometry_summary(rows) for n, rows in compacts.items()}
    details = {}
    for name in repeat:
        seed7 = evaluate_curves(repeat[name], "mask_ious")
        details[name] = dict(
            gate=gate(metrics["G0_binary"], metrics[name], geometry["G0_binary"], geometry[name]),
            seed7=seed7,
            seed7_direction_agrees=all(seed7["per_class"]["3"][m] > metrics["G0_binary"]["per_class"]["3"][m]
                                       for m in ("ap", "ap50", "ap75")))
    eligible = [n for n in details if details[n]["gate"]["passed"] and details[n]["seed7_direction_agrees"]]
    chosen = sorted(eligible or list(details), key=lambda n: sort_key(n, metrics[n]))[0]
    branch, objective = chosen.split("_")
    cp = root / "checkpoints" / (chosen+"_42.pt")
    d = dict(selected=chosen, branch=branch, objective=objective, export_seed=42,
             development_gate_passed=details[chosen]["gate"]["passed"],
             seed7_direction_agrees=details[chosen]["seed7_direction_agrees"],
             experiment_identity=digest(protocol),
             checkpoint=dict(path=str(cp), sha256=sha256_file(cp)),
             baseline=metrics["G0_binary"], candidates=metrics, geometry=geometry, details=details,
             formal_role="known_regression_not_unseen_confirmation", test_used=False)
    dump(root / "development_compact.json", compacts)
    dump(path, d)
    print("FROZEN_CANDIDATE", chosen, "gate", d["development_gate_passed"], flush=True)
    return d


def chosen_head(root):
    import torch
    d = read(Path(root) / "decision.json")
    cp = d["checkpoint"]
    if sha256_file(Path(cp["path"])) != cp["sha256"]:
        raise ValueError("Selected checkpoint changed")
    return torch.load(cp["path"], map_location="cpu", weights_only=True)


def check_parity(root):
    root = Path(root)
    p = verify(root)
    fixed, dress = baseline_heads(p)
    results = []
    for row in list(iter_rows(root / "subsets/development.jsonl"))[:5]:
        raw, x = load_fresh(root, "development", row, digest(p), list(FACTORS), "G0")
        old = load_prediction(Path(p["config"]["previous_raw_development"]) /
                              (row["image_id"].replace("/", "_")+".npz"))
        checks = {k: bool(np.array_equal(raw[k], old[k])) for k in
                  ("labels", "masks", "alias_indices", "leaf_category_ids")}
        checks.update({k: bool(np.allclose(raw[k], old[k], atol=1e-6, rtol=0)) for k in
                       ("boxes", "scores", "sam_quality", "alias_scores")})
        from multimodal_ecommerce.ap50_head import extract_features
        old_x = extract_features(row["image_path"], old)
        now = score_branch(raw, x, raw, x, fixed, dress)
        prior, _ = apply_adaptation(old, old_x, fixed, dress)
        checks["v3_scores"] = bool(np.allclose(now["scores"], prior["scores"], atol=1e-6, rtol=0))
        results.append(dict(image_id=row["image_id"], checks=checks, passed=all(checks.values())))
    dump(root / "parity.json", dict(status="passed" if all(r["passed"] for r in results) else "failed",
                                    images=5, comparison_only=True, results=results))
    if not all(r["passed"] for r in results):
        raise ValueError("G0/current-v3 first-five compatibility failed")


def evaluate(root, split):
    from multimodal_ecommerce.ap50_batch_report import supporting
    from multimodal_ecommerce.instance_confusion import InstanceConfusion
    root = Path(root)
    p, protocol = freeze(root)
    d = read(root / "decision.json")
    if d["experiment_identity"] != digest(protocol):
        raise ValueError("Frozen selection mismatch")
    output = root / "evaluation" / split
    output.mkdir(parents=True, exist_ok=True)
    head = chosen_head(root)
    fixed, baseline_head = baseline_heads(p)
    branches = branches_for(root, split)
    compacts, events, reverse = ({n: [] for n in ("baseline", "candidate")} for _ in range(3))
    confusions = {n: InstanceConfusion(classes=3) for n in compacts}
    receipts, case_groups = [], defaultdict(list)
    rows = sorted(iter_rows(root / "subsets" / (split+".jsonl")), key=lambda r: r["image_id"])
    decision_hash = sha256_file(root / "decision.json")
    for index, row in enumerate(rows):
        base, bx = load_fresh(root, split, row, digest(p), branches, "G0")
        raw, x = (base, bx) if d["branch"] == "G0" else load_fresh(root, split, row, digest(p), branches, d["branch"])
        baseline = score_branch(base, bx, base, bx, fixed, baseline_head)
        candidate = score_branch(raw, x, base, bx, fixed, head)
        gtlabels, gtmasks, _ = gt_arrays(mapped_row(row))
        per_image = {}
        for name, prediction, branch in (("baseline", baseline, "G0"), ("candidate", candidate, d["branch"])):
            record = overlap(root, split, row, branch, base if name == "baseline" else raw, digest(p))
            compact = dict(record, scores=prediction["scores"].tolist())
            compacts[name].append(compact)
            mi = np.asarray(compact["mask_ious"], float).reshape(len(prediction["labels"]), len(gtlabels))
            bi = np.asarray(compact["box_ious"], float).reshape(mi.shape)
            confusions[name].update(gtlabels, prediction["labels"], prediction["scores"], mi)
            diag = diagnose_dresses(row, prediction, mi, bi, gtlabels, gtmasks)
            events[name].extend(diag["targets"])
            reverse[name].extend(diag["reverse_candidates"])
            for event in diag["targets"]:
                for reason in event["reasons"]:
                    key = name+":"+reason
                    if len(case_groups[key]) < 6 and row["image_id"] not in case_groups[key]:
                        case_groups[key].append(row["image_id"])
            per_image[name] = geometry_summary([compact])["3"]["mean_best_iou"]
            pred_path = output / name / (row["image_id"].replace("/", "_")+".npz")
            if pred_path.exists():
                rr = read(pred_path.with_suffix(".json"))
                if rr["decision_sha256"] != decision_hash or rr["sha256"] != sha256_file(pred_path):
                    raise ValueError("Committed evaluated prediction changed")
            else:
                pred_path.parent.mkdir(parents=True, exist_ok=True)
                save_prediction(pred_path, prediction, (row["height"], row["width"]))
                dump(pred_path.with_suffix(".json"), dict(decision_sha256=decision_hash,
                                                          sha256=sha256_file(pred_path)))
        if per_image["baseline"] is not None:
            delta = per_image["candidate"] - per_image["baseline"]
            tag = "improved" if delta > 1e-12 else "regressed" if delta < -1e-12 else "unchanged"
            if len(case_groups[tag]) < 6:
                case_groups[tag].append(row["image_id"])
        receipts.append(completed(root, split, row, digest(p), branches))
        if (index+1) % 100 == 0:
            atomic_json(root / "state.json", dict(stage="evaluation", split=split, done=index+1, total=len(rows)))
            print("EVALUATED", split, index+1, flush=True)
    metrics = {n: evaluate_curves(v, "mask_ious") for n, v in compacts.items()}
    geometry = {n: geometry_summary(v) for n, v in compacts.items()}
    test_gate = gate(metrics["baseline"], metrics["candidate"], geometry["baseline"], geometry["candidate"])
    dump(output / "metrics.json", metrics)
    dump(output / "geometry.json", geometry)
    dump(output / "gate.json", test_gate)
    dump(output / "compact.json", compacts)
    dump(output / "supporting.json", {n: supporting(v) for n, v in compacts.items()})
    dump(output / "prediction_errors.json", {n: prediction_errors(v) for n, v in compacts.items()})
    dump(output / "confusions.json", {n: v.compute() for n, v in confusions.items()})
    dump(output / "dress_events.json", dict(events=events, reverse_candidates=reverse))
    groups = sorted({g for r in compacts["baseline"] for g in r["groups"]})
    dump(output / "groups.json", {g: {n: evaluate_curves([r for r in v if g in r["groups"]], "mask_ious")
                                     for n, v in compacts.items()} for g in groups})
    calls = {k: sum(r["calls"][k] for r in receipts) for k in ("dino", "sam_encode", "sam_decode")}
    if len(receipts) != p["config"]["counts"][split] or calls["dino"] != len(rows):
        raise ValueError("Incomplete full manifest execution")
    created = [r["created_unix"] for r in receipts]
    elapsed = max(created) - min(r["created_unix"]-r["wall_seconds"] for r in receipts)
    dump(output / "run_receipt.json", dict(status="completed", images=len(rows), actual_calls=calls,
         historical_prediction_reused=False, inference_gt_used=False, branches=branches,
         process_seconds_sum=sum(r["wall_seconds"] for r in receipts), observed_span_seconds=elapsed,
         max_worker_rss_bytes=max(r["max_rss_bytes"] for r in receipts),
         decision_sha256=decision_hash, candidate=d["selected"], known_regression=True))
    selected = sorted({i for ids in case_groups.values() for i in ids})
    dump(output / "cases/selection.json", dict(rule="first six sorted IDs per event and geometry outcome",
                                               groups=dict(case_groups), image_ids=selected))
    from multimodal_ecommerce.grounded_scoring_report import _draw
    by_id = {r["image_id"]: r for r in rows}
    for image_id in selected:
        name = image_id.replace("/", "_")
        pair = [("Current v3", load_prediction(output / "baseline" / (name+".npz"))),
                (d["selected"], load_prediction(output / "candidate" / (name+".npz")))]
        _draw(by_id[image_id], pair, output / "cases" / (name+".png"))
    return metrics, test_gate


def dispatch(args):
    root = args.output
    if args.command in ("run", "resume"):
        from module3_grounded_prompt import exclusive
        prepare(root, args.config)
        with exclusive(root / "pipeline"):
            started = time.time()
            freeze(root)
            run_workers(root, "development", stop=5)
            check_parity(root)
            run_workers(root, "development", stop=20)
            p = verify(root)
            rr = [read(stem(root, "development", r).with_suffix(".json"))
                  for r in list(iter_rows(root / "subsets/development.jsonl"))[:20]]
            dump(root / "throughput_preflight.json", dict(
                images=20, workers=2, threads_per_worker=2,
                mean_process_seconds=float(np.mean([r["wall_seconds"] for r in rr])),
                max_worker_rss_bytes=max(r["max_rss_bytes"] for r in rr),
                expected_remaining_hours=sum(p["config"]["counts"].values()) *
                    np.mean([r["wall_seconds"] for r in rr])/2/3600,
                estimate_excludes_load_training_evaluation=True))
            for split in ("train", "development"):
                run_workers(root, split)
            select(root)
            evaluate(root, "development")
            run_workers(root, "formal")
            evaluate(root, "formal")
            from multimodal_ecommerce.dress_quality_reporting import finish
            finish(root)
            atomic_json(root / "completed.json", dict(status="completed", unique_images=6012,
                seconds_this_attempt=time.time()-started, github_uploaded=False, test_used=False))
    elif args.command == "train":
        select(root)
    elif args.command == "evaluate":
        evaluate(root, args.split)
    elif args.command == "check":
        check_parity(root)
    else:
        from multimodal_ecommerce.dress_quality_reporting import report
        report(root)
