"""Audit all development D2 changes after selection; never changes the decision."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from multimodal_ecommerce.dress_inference import read, verify
from multimodal_ecommerce.dress_repair import apply_adaptation
from multimodal_ecommerce.dress_study import compact_for, load_fresh, overlap_record
from multimodal_ecommerce.grounded_segmentation import digest, dump, iter_rows
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.segmentation_release import load_heads, load_release


def audit(root):
    spec = verify(root)
    decision = read(root / "decision.json")
    fixed = load_heads(load_release(Path(spec["config"]["baseline_release"])))
    variants = {k: v for k, v in decision["details"].items() if k.startswith("D2")}
    all_results = {}
    for name, detail in variants.items():
        settings = detail["settings"]
        for seed in (42, 7):
            dress_path = (
                root
                / "checkpoints"
                / f"dress_{settings['dress_architecture']}_{seed}.pt"
            )
            classifier_path = root / "checkpoints" / f"classifier_{seed}.pt"
            dress = (
                torch.load(dress_path, map_location="cpu", weights_only=True)
                if dress_path.exists()
                else None
            )
            classifier = torch.load(
                classifier_path, map_location="cpu", weights_only=True
            )
            events, compacts = [], []
            for row in iter_rows(root / "subsets/development.jsonl"):
                raw, x = load_fresh(root, "development", row, digest(spec))
                record = overlap_record(root, "development", row, raw, digest(spec))
                pred, changes = apply_adaptation(
                    raw, x, fixed, dress, classifier, settings["correction_threshold"]
                )
                compacts.append(compact_for(record, pred))
                mi = np.asarray(record["mask_ious"]).reshape(
                    len(raw["labels"]), len(record["gt_labels"])
                )
                gt = np.asarray(record["gt_labels"])
                for change in changes:
                    j = change["instance"]
                    before = float(
                        max(mi[j, gt == change["original_class"]], default=0.0)
                    )
                    after = float(max(mi[j, gt == change["new_class"]], default=0.0))
                    outcome = (
                        "correct_to_wrong"
                        if before >= 0.5 and after < 0.5
                        else (
                            "wrong_to_correct"
                            if before < 0.5 and after >= 0.5
                            else (
                                "both_geometrically_supported"
                                if before >= 0.5
                                else "neither_supported"
                            )
                        )
                    )
                    events.append(
                        dict(
                            image_id=row["image_id"],
                            **change,
                            prior_same_class_iou=before,
                            new_same_class_iou=after,
                            outcome=outcome,
                        )
                    )
            actual = evaluate_curves(compacts, "mask_ious")
            expected = decision["candidates"][name] if seed == 42 else detail["seed7"]
            if actual != expected:
                raise ValueError(
                    "D2 audit does not reproduce frozen development metrics"
                )
            all_results[f"{name}_seed{seed}"] = dict(
                seed=seed,
                settings=settings,
                changes=events,
                counts=dict(Counter(e["outcome"] for e in events)),
                transition_counts=dict(
                    Counter(f"{e['original_class']}->{e['new_class']}" for e in events)
                ),
                classifier_sha256=sha256_file(classifier_path),
                dress_sha256=sha256_file(dress_path) if dress_path.exists() else None,
                metrics_exactly_reproduced=True,
            )
    result = dict(
        purpose="posthoc_candidate_change_audit_not_selection",
        development_images=500,
        source_sha256=sha256_file(Path(__file__)),
        decision_sha256=sha256_file(root / "decision.json"),
        inference_uses_gt=False,
        gt_only_in_outcome_diagnostics=True,
        variants=all_results,
    )
    dump(root / "development_candidate_audit.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/module3_dress_repair_v1")
    )
    args = parser.parse_args()
    value = audit(args.output)
    print({k: v["counts"] for k, v in value["variants"].items()})
