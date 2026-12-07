"""Train, calibrate, and advance one fixed-proposal verifier challenger."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from module3_dress_hard_capture import protocol, receipt, paths
from module3_dress_hard_data import COUNTS, ROOT
from module3_grounded import bbox_overlaps
from multimodal_ecommerce.dress_hard_verifier import ADD, VETO, HEADS, choose, design, evaluate, example, fit
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_rank_calibration import margin_scores
from multimodal_ecommerce.dress_visual_verifier import Verifier
from multimodal_ecommerce.grounded_segmentation import digest, gt_arrays, iter_rows, load_prediction, mapped_row, verify_input
from multimodal_ecommerce.module3_conditional_release import load_conditional_release
from multimodal_ecommerce.segmentation import sha256_file


def study_protocol(root, study):
    identity = protocol(study, root)
    sources = [Path(__file__), Path("src/multimodal_ecommerce/dress_hard_verifier.py")]
    state = dict(capture_identity=identity, source_hashes={str(p): sha256_file(p) for p in sources},
                 heads=list(HEADS), add=list(ADD), veto=list(VETO), min_total_precision=.80,
                 release_on_pass=False, history_before_confirmation=True)
    path = root / "study_protocol.json"
    if path.exists() and read(path) != state:
        raise ValueError("Verifier experiment source or configuration changed")
    if not path.exists():
        atomic_json(path, state)
    return identity


def collect(root, role, identity, config):
    summary = read(root / f"{role}.json")
    rows = sorted(iter_rows(root / "subsets" / f"{role}.jsonl"), key=lambda x: x["image_id"])
    if len(rows) != COUNTS[role] or summary["images"] != len(rows):
        raise ValueError("Incomplete frozen role: " + role)
    items, records, row_ious = [], {}, []
    for row in rows:
        record = receipt(root, role, row, identity)
        if record is None:
            raise ValueError("Missing capture: " + row["image_id"])
        records[row["image_id"]] = record
        verify_input(row)
        pred, vectors, _ = paths(root, role, row)
        prediction = load_prediction(pred)
        gt = gt_arrays(mapped_row(row))
        with np.load(vectors, allow_pickle=False) as f:
            item = example(row["image_id"], prediction, f, gt, config, training=role == "train")
        items.append(item)
        if role != "train":
            row_ious.append(bbox_overlaps(prediction["boxes"][:len(item.labels)], gt[2]))
    ordered = [records[row["image_id"]] for row in iter_rows(root / "subsets" / f"{role}.jsonl")]
    if digest(ordered) != summary["receipts_sha256"]:
        raise ValueError("Capture receipts differ from summary: " + role)
    return items, row_ious


def scores(model, items, head):
    return [model.predict_proba(design(item, head)) if len(item.ids) else np.empty(0)
            for item in items]


def outcomes(items, estimates, rule):
    return [choose(item, values, rule["add"], rule["veto"]) for item, values in zip(items, estimates, strict=True)]


def thresholds(items, estimates, allow_veto):
    grid = []
    for add in ADD:
        for veto in VETO if allow_veto else (None,):
            policy = dict(add=add, veto=veto)
            results = evaluate(items, outcomes(items, estimates, policy), metrics=False)
            eligible = results["precision"] >= .8 and results["old_correct_targets_lost"] == 0
            grid.append(dict(policy=policy, eligible=eligible, **results))
    selected = max(grid, key=lambda v: (v["eligible"], v["recovered"], -v["withdrawn"],
                                         v["precision"], v["policy"]["add"], -(v["policy"]["veto"] or 0)))
    return selected, grid


def ranking_only(items):
    results = []
    for item in items:
        pos = {int(idx): j for j, idx in enumerate(item.ids)}
        ids = [pos[idx] for idx in item.old_links]
        updated = margin_scores(item.old_scores, item.probabilities[ids], item.thresholds)
        results.append((list(zip(item.old_links, updated.astype(np.float32).tolist(), strict=True)), {}))
    return results


def errors(items, boxes, outputs):
    counts = Counter()
    details = []
    for item, box_iou, (supplements, _) in zip(items, boxes, outputs, strict=True):
        indices = [*np.flatnonzero(item.labels == 3), *(idx for idx, _ in supplements)]
        for target in np.flatnonzero(item.gt_labels == 3):
            if any(item.mask_ious[idx, target] >= .5 for idx in indices):
                continue
            mask = float(item.mask_ious[:, target].max(initial=0))
            box = float(box_iou[:, target].max(initial=0))
            category = "whole_wrong_category" if mask >= .5 else ("box_mask_low" if box >= .5 else "no_box")
            counts[category] += 1
            details.append(dict(image_id=item.image_id, target=int(target), error=category, best_mask=mask, best_box=box))
    return dict(counts=dict(counts), details=details)


def train(root, study, identity):
    path = root / "training.json"
    if path.exists():
        record = read(path)
        if (record["capture_sha256"] != sha256_file(root / "train.json")
                or any(sha256_file(root / "models" / f"{name}.npz") != record["heads"][name]["sha256"]
                       for name in HEADS)):
            raise ValueError("Frozen training evidence changed")
        return
    fit_rows, _ = collect(root, "train", identity, study.config)
    heads = {}
    root.joinpath("models").mkdir(exist_ok=True)
    for head in HEADS:
        model, record = fit(fit_rows, head)
        checkpoint = root / "models" / f"{head}.npz"
        model.save(checkpoint)
        heads[head] = dict(record, sha256=sha256_file(checkpoint))
        print("FITTED", head, record, flush=True)
    atomic_json(path, dict(heads=heads, capture_sha256=sha256_file(root / "train.json")))


def development(root, study, identity):
    decision_path = root / "decision.json"
    if decision_path.exists():
        validate_decision(root)
        return read(decision_path)
    train(root, study, identity)
    cal, _ = collect(root, "calibration", identity, study.config)
    dev, boxes = collect(root, "development", identity, study.config)
    candidates, grids = {}, {}
    for head in HEADS:
        model = Verifier.load(root / "models" / f"{head}.npz")
        on_cal = scores(model, cal, head)
        on_dev = scores(model, dev, head)
        for veto in (False, True):
            name = f"{head}_{'review' if veto else 'append'}"
            rule, grid = thresholds(cal, on_cal, veto)
            grids[name] = dict(chosen=rule, grid=grid)
            values = evaluate(dev, outcomes(dev, on_dev, rule["policy"]), metrics=True)
            candidates[name] = dict(values, calibration_eligible=rule["eligible"], head=head, policy=rule["policy"])
            print(name, {k: values[k] for k in ("delta_pp", "precision", "net_recovered", "passed")}, flush=True)
    stage1 = evaluate(dev, ranking_only(dev), metrics=True)
    viable = [name for name, value in candidates.items() if value["passed"] and value["calibration_eligible"]]
    winner = max(viable, key=lambda n: (candidates[n]["net_recovered"], candidates[n]["delta_pp"]["ap"],
                candidates[n]["delta_pp"]["ap75"], candidates[n]["delta_pp"]["ap50"],
                -candidates[n]["withdrawn"]), default=None)
    if winner:
        arm = candidates[winner]
        checkpoint = Verifier.load(root / "models" / f"{arm['head']}.npz")
        analyzed = outcomes(dev, scores(checkpoint, dev, arm["head"]), arm["policy"])
    else:
        analyzed = [(list(zip(item.old_links, item.old_scores, strict=True)), {}) for item in dev]
    atomic_json(root / "thresholds.json", grids)
    atomic_json(root / "development_evaluation.json", dict(arms=candidates, isolated_stage1=stage1,
                residual=errors(dev, boxes, analyzed)))
    evidence = (*("study_protocol.json", "training.json", "thresholds.json", "development_evaluation.json"),
                *(f"models/{head}.npz" for head in HEADS),
                "train.json", "calibration.json", "development.json")
    result = dict(winner=winner, eligible=viable, rule={k: candidates[winner][k] for k in ("head", "policy")}
                  if winner else None, evidence={p: sha256_file(root / p) for p in evidence})
    atomic_json(decision_path, result)
    print("HARD_VERIFIER_WINNER", winner, flush=True)


def validate_decision(root):
    decision = read(root / "decision.json")
    if any(sha256_file(root / p) != checksum for p, checksum in decision["evidence"].items()):
        raise ValueError("Development decision evidence changed")
    return decision


def advance(root, role, study, identity):
    decision = validate_decision(root)
    if not decision["winner"]:
        raise ValueError("Development has no eligible candidate")
    if role == "confirmation":
        gate = read(root / "formal_gate.json")
        if not gate["passed"] or gate["evaluation_sha256"] != sha256_file(root / "formal_evaluation.json"):
            raise ValueError("Historical regression has not passed")
    rule = decision["rule"]
    model = Verifier.load(root / "models" / f"{rule['head']}.npz")
    rows, boxes = collect(root, role, identity, study.config)
    selected = outcomes(rows, scores(model, rows, rule["head"]), rule["policy"])
    result = dict(evaluate(rows, selected, metrics=True), residual=errors(rows, boxes, selected))
    output = root / f"{role}_evaluation.json"
    atomic_json(output, result)
    atomic_json(root / f"{role}_gate.json", dict(passed=result["passed"], checks=result["checks"],
                evaluation_sha256=sha256_file(output), decision_sha256=sha256_file(root / "decision.json")))
    print(role, result["passed"], result["checks"], result["delta_pp"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("train", "development", "formal", "confirmation"))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    _, study, _ = load_conditional_release()
    identity = study_protocol(args.root, study)
    if args.role == "train":
        train(args.root, study, identity)
    elif args.role == "development":
        development(args.root, study, identity)
    else:
        advance(args.root, args.role, study, identity)
