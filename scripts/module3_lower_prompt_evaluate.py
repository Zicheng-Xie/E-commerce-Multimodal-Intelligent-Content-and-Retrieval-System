"""Compare the protected current release with each fixed lower admission policy."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from module3_class_regression import _mask_overlaps
from module3_classwise_study import METRICS, Study, deltas, improves, summarize
from module3_joint_data import load_cache
from module3_joint_evaluation import compact_output
from module3_lower_prompt_capture import BASE, ROOT, paths, verified
from module3_lower_selective import freeze
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.dress_joint_quality import load_quality, predict_quality
from multimodal_ecommerce.dress_joint_runtime import apply_quality
from multimodal_ecommerce.grounded_segmentation import (
    digest,
    gt_arrays,
    iter_rows,
    load_prediction,
    mapped_row,
)
from multimodal_ecommerce.lower_prompt_supplement import append_lower, screening
from multimodal_ecommerce.module3_joint_release import CURRENT_JOINT
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file


class CurrentReplay:
    """Replay the final C/B1 geometry and the adopted upper score on the same images."""

    def __init__(self, study, role):
        self.study, self.role = study, role
        self.source = Path(study.config["source_study"])
        self.release = read(BASE)
        self.joint = read(CURRENT_JOINT)
        self.model = load_quality(self.joint["checkpoint"])
        paper = self.source / "evaluation" / f"C_{role}_42.json"
        path = paper.with_suffix(".replay.jsonl")
        if sha256_file(path) != read(paper)["replay_sha256"]:
            raise ValueError("C evaluation receipts changed")
        self.evidence = {r["image_id"]: r["parts"]["0.5"] for r in iter_rows(path)}
        self.rows, _ = study.reference(role)
        for branch in self.release["branches"]:
            from multimodal_ecommerce.classwise_quality import apply_scores

            cp = Path(branch["checkpoint"])
            if sha256_file(cp) != branch["checkpoint_sha256"]:
                raise ValueError("Adopted score weights changed")
            cat, method = branch["category"], branch["method"]
            updates = study.updates(role, self.rows, cat, method, cp)
            self.rows = [
                apply_scores(row, cat, ids, values, branch["alpha"])
                for row, (ids, values) in zip(self.rows, updates, strict=True)
            ]
        self.curves = evaluate_curves(self.rows, "mask_ious")
        expected = self.release["metrics"].get(role)
        if expected and summarize(self.curves) != expected["per_class"]:
            raise ValueError("Replay does not match adopted current metrics")
        self.records = study.records(role)
        self.metadata = {r["image_id"]: r for r in study.rows[role]}

    def prediction(self, image_id, row):
        record = self.records[image_id]
        reference = self.evidence[image_id]
        new = [a for a in reference["audit"] if a["kind"] == "new"]
        pool, _ = load_cache(
            self.source, "C", self.role, record, self.study.execution["C_execution_id"]
        )
        pool["raw_supplement_scores"] = {
            a["native_index"]: a.get("raw_score") for a in new
        }
        teachers = {a["native_index"]: a.get("teacher_label") for a in new}
        margins = {a["native_index"]: a.get("margin") for a in new}
        _, _, parent, *_ = self.study.data.load(self.role, self.metadata[image_id])
        formal, _, audit = apply_quality(
            parent,
            pool,
            predict_quality(self.model, pool["x"]),
            self.joint["threshold"],
            teachers,
            margins,
        )
        observed = compact_output(record, parent, formal, pool)
        if observed != reference["compact"] or audit != reference["audit"]:
            raise ValueError(f"C prediction replay differs: {image_id}")
        with self.study.lower_cache(self.role, image_id) as z:
            masks = formal["masks"].copy()
            select = z["ids"]
            if not np.array_equal(select, np.flatnonzero(formal["labels"] == 2)):
                raise ValueError("B1 lower mask slots changed")
            masks[select] = np.unpackbits(
                z["mask_bits"], axis=-1, count=int(z["mask_shape"][-1])
            ).astype(bool)
        candidate = dict(
            formal,
            masks=masks,
            scores=np.asarray(row["scores"], dtype=np.float64),
        )
        if (
            candidate["labels"].tolist() != row["labels"]
            or candidate["scores"].tolist() != row["scores"]
        ):
            raise ValueError("Current score or proposal order changed in replay")
        return candidate


def summarize_recovery(row, gt, extra_iou, ids, scores):
    """Match new masks to previously uncovered lower targets at IoU .50."""
    labels = np.asarray(row["labels"])
    overlaps = np.asarray(row["mask_ious"]).reshape(len(labels), len(gt))
    before = overlaps[labels == 2].max(0, initial=0.0)
    missing = set(np.flatnonzero((before < 0.5) & (gt == 2)).tolist())
    found = set()
    assignments = []
    for order in sorted(range(len(ids)), key=lambda i: -float(scores[i])):
        idx = int(ids[order])
        possible = [k for k in sorted(missing - found) if extra_iou[idx, k] >= 0.5]
        if possible:
            target = max(possible, key=lambda k: extra_iou[idx, k])
            found.add(target)
            assignments.append(
                dict(
                    proposal=idx, target=int(target), iou=float(extra_iou[idx, target])
                )
            )
        else:
            assignments.append(dict(proposal=idx, target=None))
    return found, assignments


def evaluate(role):
    study = Study()
    guard = study.guard.__class__(ROOT / "storage")
    protocol = read(ROOT / "protocol.json")
    if protocol["baseline_sha256"] != sha256_file(BASE):
        raise ValueError("Current mainline changed during the study")
    source_files = [
        Path(__file__),
        Path("src/multimodal_ecommerce/lower_prompt_supplement.py"),
    ]
    binding = dict(
        protocol_id=digest(protocol),
        sources={str(p): sha256_file(p) for p in source_files},
    )
    freeze(ROOT / "evaluation_protocol.json", binding, guard)
    rules = protocol["candidate_rules"]
    if role != "development":
        selected = read(ROOT / "selected.json")
        if not selected["eligible"] or selected["protocol_id"] != digest(protocol):
            raise ValueError("Regression requires a development winner")
        rules = [selected["rule"]]
    output = ROOT / f"evaluation_{role}.json"
    if output.exists():
        prior = read(output)
        if prior["binding"] != binding or prior["rules"] != rules:
            raise ValueError("Prior evaluation used different evidence")
        study.close()
        return prior
    try:
        replay = CurrentReplay(study, role)
        processed = {r["name"]: [] for r in rules}
        counts = {r["name"]: Counter() for r in rules}
        decisions = {r["name"]: [] for r in rules}
        for j, row in enumerate(replay.rows, 1):
            image_id = row["image_id"]
            item = replay.metadata[image_id]
            if j % 50 == 1:
                guard.check()
                print("evaluate", role, j, "/", len(replay.rows), flush=True)
            receipt = verified(role, item, protocol)
            if receipt is None:
                raise RuntimeError(f"Incomplete capture for {image_id}")
            new = load_prediction(paths(role, item)[0])
            gt = np.asarray(row["gt_labels"])
            extra_iou = np.empty((0, len(gt)), float)
            possible = len(new["labels"]) and np.max(new["scores"]) >= min(
                r["confidence"] for r in rules
            )
            if possible:
                base = replay.prediction(image_id, row)
                results = {}
                for rule in rules:
                    ids, trace = screening(base, new, rule)
                    results[rule["name"]] = (
                        ids,
                        trace,
                        append_lower(base, new, ids, rule),
                    )
                if any(len(ids) for ids, _, _ in results.values()):
                    if (
                        sha256_file(Path(item["annotation_path"]))
                        != item["annotation_sha256"]
                    ):
                        raise ValueError("Annotation differs from manifest")
                    g, masks, _ = gt_arrays(mapped_row(item))
                    if not np.array_equal(g, gt):
                        raise ValueError("Annotation GT order differs from replay")
                    extra_iou = _mask_overlaps(new["masks"], masks)
            else:
                results = {r["name"]: (np.empty(0, int), [], None) for r in rules}

            for rule in rules:
                name = rule["name"]
                ids, trace, merged = results[name]
                extra_scores = (
                    merged["scores"][len(row["labels"]) :].tolist() if len(ids) else []
                )
                processed[name].append(
                    dict(
                        row,
                        labels=row["labels"] + [2] * len(ids),
                        scores=row["scores"] + extra_scores,
                        mask_ious=row["mask_ious"]
                        + (extra_iou[ids].tolist() if len(ids) else []),
                    )
                )
                found, assignments = summarize_recovery(
                    row, gt, extra_iou, ids, extra_scores
                )
                counts[name].update(
                    dict(
                        accepted=len(ids),
                        recovered=len(found),
                        other_accepted=len(ids) - len(found),
                    )
                )
                counts[name].update(
                    a["reason"] for a in trace if a["reason"] != "accepted"
                )
                if len(ids):
                    decisions[name].append(
                        dict(
                            image_id=image_id,
                            selected=ids.tolist(),
                            score=extra_scores,
                            recovered_targets=sorted(found),
                            matches=assignments,
                            proposals=trace,
                        )
                    )
        results = []
        for rule in rules:
            name = rule["name"]
            curves = evaluate_curves(processed[name], "mask_ious")
            if any(
                curves["per_class"][k] != replay.curves["per_class"][k]
                for k in ("1", "3")
            ):
                raise AssertionError("Protected class curves changed")
            delta = deltas(curves, replay.curves, 2)
            results.append(
                dict(
                    rule=rule,
                    delta=delta,
                    metrics=summarize(curves),
                    counts=dict(counts[name]),
                    eligible=improves(delta) and counts[name]["recovered"] > 0,
                    exact_protected_curves=True,
                    retained_original_predictions=True,
                    mean_ap=curves["mean_ap"],
                    curve_sha256=digest(curves),
                )
            )
        report = dict(
            role=role,
            binding=binding,
            images=len(replay.rows),
            rules=rules,
            reference=summarize(replay.curves),
            results=results,
            decision_rows_sha256=digest(decisions),
        )
        freeze(ROOT / f"decisions_{role}.json", decisions, guard)
        freeze(output, report, guard)
        if role == "development":
            eligible = [v for v in results if v["eligible"]]
            winner = (
                max(
                    eligible,
                    key=lambda v: (
                        min(v["delta"].values()),
                        *(v["delta"][k] for k in METRICS),
                        -v["counts"]["other_accepted"],
                    ),
                )
                if eligible
                else None
            )
            freeze(
                ROOT / "selected.json",
                dict(
                    eligible=winner is not None,
                    rule=winner["rule"] if winner else None,
                    protocol_id=digest(protocol),
                    evaluation_sha256=sha256_file(output),
                ),
                guard,
            )
        for result in results:
            print(
                role,
                result["rule"]["name"],
                result["delta"],
                result["counts"],
                result["eligible"],
                flush=True,
            )
        return report
    finally:
        study.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("development", "formal", "confirmation"))
    evaluate(parser.parse_args().role)
