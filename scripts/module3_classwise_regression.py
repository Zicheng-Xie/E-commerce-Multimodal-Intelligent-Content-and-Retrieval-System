"""Replay the four fixed variants and verify that composition preserves each class."""

from pathlib import Path

import numpy as np

from module3_classwise_study import ROOT, Study, exclusive_run, summarize
from module3_lower_selective import freeze
from multimodal_ecommerce.classwise_quality import apply_scores
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file


def compare(study):
    upper = read(ROOT / "selection_1.json")
    lower = read(ROOT / "lower_followup_selection.json")
    if not (upper["eligible"] and lower["eligible"]):
        return
    selection_keys = (
        "method",
        "category",
        "alpha",
        "checkpoint",
        "checkpoint_sha256",
        "seed",
    )
    selected = [{k: branch[k] for k in selection_keys} for branch in (upper, lower)]
    root = ROOT / "joint_regression"
    freeze(
        root / "frozen.json",
        dict(
            protocol_id=study.identity,
            branches=selected,
            evidence={
                str(p): sha256_file(p)
                for p in (
                    Path(__file__),
                    ROOT / "selection_1.json",
                    ROOT / "lower_followup_selection.json",
                )
            },
        ),
        study.guard,
    )
    complete = {}
    for role in ("formal", "confirmation"):
        study.stage("four_variant_regression", role=role)
        rows, base = study.reference(role)
        singles, curves, decisions = {}, {"B1": base}, {}
        for branch in selected:
            cat, method, alpha = (branch[k] for k in ("category", "method", "alpha"))
            cp = Path(branch["checkpoint"])
            if sha256_file(cp) != branch["checkpoint_sha256"]:
                raise ValueError("Frozen candidate weights changed")
            decisions[str(cat)] = study.evaluate(
                role, rows, base, cat, method, cp, 42, [alpha]
            )[0]
            updates = study.updates(role, rows, cat, method, cp)
            output = [
                apply_scores(row, cat, ids, values, alpha)
                for row, (ids, values) in zip(rows, updates, strict=True)
            ]
            singles[cat] = output
            tag = "upper" if cat == 1 else "lower"
            curves[tag] = evaluate_curves(output, "mask_ious")
            if digest(curves[tag]) != decisions[str(cat)]["curve_hash"]:
                raise AssertionError("Scoring replay differs from the single study")
        combined = []
        for original, one, two in zip(rows, singles[1], singles[2], strict=True):
            labels = np.asarray(original["labels"])
            scores = np.asarray(original["scores"]).copy()
            for cat, output in ((1, one), (2, two)):
                active = labels == cat
                candidate = np.asarray(output["scores"])
                if not np.array_equal(scores[labels == 3], candidate[labels == 3]):
                    raise AssertionError("Dress scores changed")
                scores[active] = candidate[active]
            combined.append(dict(original, scores=scores.tolist()))
        curves["both"] = evaluate_curves(combined, "mask_ious")
        for cat, variant in (("1", "upper"), ("2", "lower"), ("3", "B1")):
            if curves["both"]["per_class"][cat] != curves[variant]["per_class"][cat]:
                raise AssertionError(
                    "Combined AP curves differ from their source branch"
                )
        complete[role] = dict(
            images=len(rows),
            variants={k: summarize(v) for k, v in curves.items()},
            branches=decisions,
            exact_combination=True,
            new_model_calls=0,
            geometry_exact_by_construction=True,
        )
        freeze(root / f"{role}.json", complete[role], study.guard)
    passing = [
        c
        for c in ("1", "2")
        if all(r["branches"][c]["eligible"] for r in complete.values())
    ]
    freeze(
        root / "results.json",
        dict(
            cohorts=complete, passing_categories=passing, joint_passed=len(passing) == 2
        ),
        study.guard,
    )
    study.stage("four_variant_regression_complete", passing_categories=passing)


if __name__ == "__main__":
    with exclusive_run():
        study = Study()
        try:
            compare(study)
        finally:
            study.close()
