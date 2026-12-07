"""Evaluate same-box native, full and conditional HQ-SAM LoRA on the sealed pilot."""

import argparse
from collections import Counter
from math import isclose
from pathlib import Path

import numpy as np

from module3_dress_guard_edge_pilot import sample_inputs
from module3_dress_guard_edges import protocol as prior_inference
from multimodal_ecommerce.dress_class_evaluation import ground_truth
from multimodal_ecommerce.dress_class_study import heads
from multimodal_ecommerce.dress_conditional_lora import (
    LOGIT_OFFSET, LOOSE_CUTOFFS, PRIMARY_CUTOFFS, apply_triggered_masks, trigger_mask,
)
from multimodal_ecommerce.dress_conditional_lora_capture import (
    ADAPTER, PILOT, ROOT, load_capture, verified_adapter,
)
from multimodal_ecommerce.dress_conditional_lora_evaluation import (
    conditional_lora_row, evaluate_conditional_lora,
)
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_quality import score_branch
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.segmentation import sha256_file


POLICIES = {"strict": ("and", *PRIMARY_CUTOFFS), "loose": ("and", *LOOSE_CUTOFFS),
            "quality_only": ("quality", *PRIMARY_CUTOFFS), "stability_only": ("stability", *PRIMARY_CUTOFFS)}
GROUPS = ("edge", "ordinary")
MIN_EDGE_F1_GAIN = .02


def freeze(root):
    root = Path(root)
    verified_adapter()
    previous = read(PILOT / "result.json")
    sources = [*sorted(Path("scripts").glob("module3_dress_conditional_lora*.py")),
               *sorted(Path("src/multimodal_ecommerce").glob("dress_conditional_lora*.py")),
               PILOT / "result.json", PILOT / "pilot_manifest.json", ADAPTER]
    protocol = dict(
        stage=4, prior_pilot=previous["identity"], scenes=dict(edge=16, ordinary=16),
        adapter_retrained=False, only_class=3, threshold_offset=LOGIT_OFFSET,
        policies={name: list(values) for name, values in POLICIES.items()},
        min_edge_hem_f1_gain=MIN_EDGE_F1_GAIN, edge_ap75_must_improve=True,
        edge_whole_iou_and_ordinary_ap75_must_not_decrease=True, trigger_reads_gt=False,
        evidence={str(path): sha256_file(path) for path in sources},
    )
    path = root / "protocol.json"
    if path.exists() and read(path) != protocol:
        raise ValueError("Stage 4 conditional experiment protocol changed")
    if not path.exists():
        atomic_json(path, protocol)
    return protocol


def _predictions(row, raw, features, fixed, dress, captured):
    native = score_branch(raw, features, raw, features, fixed, dress)
    indices = captured["indices"]
    if (not np.array_equal(indices, np.flatnonzero(native["labels"] == 3))
            or not np.array_equal(native["boxes"][indices], captured["boxes"])
            or not np.array_equal(native["masks"][indices], captured["native_masks"])):
        raise ValueError("Same-box native rerun differs from the frozen pilot masks: " + row["image_id"])
    full, _ = apply_triggered_masks(native, indices, captured["lora_masks"], np.ones(len(indices), dtype=bool),
                                    adapted_valid=captured["adapted_valid"])
    return native, full


def _gated_predictions(row, captured, receipt, name, native):
    policy, quality, stability = POLICIES[name]
    selected = trigger_mask(captured["native_quality"], captured["hem_stability"], policy,
                            quality_cutoff=quality, stability_cutoff=stability)
    indices = captured["indices"]
    candidate, trace = apply_triggered_masks(native, indices, captured["lora_masks"], selected,
                                            adapted_valid=captured["adapted_valid"])
    times = receipt["timing"]
    common = times["encoding_seconds"] + times["native_seconds"]
    timing = dict(native=common, full=common + times["lora_seconds"])
    if name in ("strict", "loose"):
        if (not np.array_equal(selected, captured[f"{name}_trigger"])
                or not np.array_equal(candidate["masks"][indices], captured[f"{name}_masks"])
                or not receipt["subset_parity"][name]):
            raise ValueError("Measured conditional decode differs from the same frozen adapter: " + row["image_id"])
        timing["conditional"] = (common + times["feature_seconds"]
                                 + times[f"{name}_trigger_seconds"] + times[f"{name}_lora_seconds"])
    for i, entry in enumerate(trace):
        for key in ("native_quality", "hem_stability"):
            signal = captured[key][i]
            entry[key] = float(signal) if np.isfinite(signal) else None
        entry["hem_roi"] = captured["hem_roi"][i].tolist()
    return candidate, selected, timing, trace


def _prior_parity(arms):
    prior = read(PILOT / "result.json")["groups"]
    fields = {"hem_boundary_f1": "f1", "whole_mask_iou": "iou", "image_dress_ap75": "ap75"}
    for arm in arms.values():
        for group in GROUPS:
            for head, suffix in (("native", "before"), ("full", "after")):
                for metric, key in fields.items():
                    observed = arm["groups"][group][head][metric]
                    previous = prior[group][f"{key}_{suffix}"]
                    if not isclose(observed, previous, rel_tol=0., abs_tol=1e-12):
                        raise ValueError(f"Native/full pilot metric differs from its sealed reference: {group}/{head}/{metric}")


def evaluate(root):
    freeze(root)
    previous = read(PILOT / "pilot_manifest.json")
    case_lists = previous["cases"]
    spec = prior_inference()
    fixed, dress = heads(spec)
    results = {name: [] for name in POLICIES}
    capture_summary = root / "fresh/pilot/summary.json"
    summary = read(capture_summary)
    if summary["images"] != 32:
        raise ValueError("Stage 4 pilot capture is incomplete")
    calls = Counter()
    receipts_by_image = {}
    durations = Counter()
    for group in GROUPS:
        if len(case_lists[group]) != 16:
            raise ValueError("Stage 4 requires the frozen 16/16 pilot cohorts")
        for case, row, raw, features, _ in sample_inputs(PILOT, spec, case_lists[group]):
            captured, receipt = load_capture(root, "pilot", row)
            image_id = row["image_id"]
            receipts_by_image[image_id] = receipt
            calls.update(receipt["calls"])
            durations.update(receipt["timing"])
            native, full = _predictions(row, raw, features, fixed, dress, captured)
            gt = ground_truth(row)
            for name in POLICIES:
                candidate, selected, timing, trace = _gated_predictions(row, captured, receipt, name, native)
                results[name].append(conditional_lora_row(
                    image_id, dict(case, group=group), native, full, candidate, gt,
                    selected_indices=captured["indices"][selected], timings=timing, trigger_trace=trace,
                ))
    expected_order = [case["image_id"] for group in GROUPS for case in case_lists[group]]
    receipts = [receipts_by_image[image_id] for image_id in expected_order]
    if (len(receipts_by_image) != 32 or calls["dino"] or calls["sam_encode"] != 32
            or dict(calls) != summary["calls"] or digest(receipts) != summary["receipts_sha256"]):
        raise ValueError("Stage 4 receipt failed the once-per-original-image encoding contract")
    arms = {name: evaluate_conditional_lora(rows, min_edge_f1_gain=MIN_EDGE_F1_GAIN)
            for name, rows in results.items()}
    _prior_parity(arms)
    value = dict(images=32, groups={name: len(case_lists[name]) for name in GROUPS}, arms=arms, calls=dict(calls),
                 timing_components_seconds=dict(durations), prior_pilot_reproduced=True,
                 captured_receipt_digest=digest(receipts), capture_summary_sha256=sha256_file(capture_summary))
    atomic_json(root / "evaluation/pilot.json", value)
    eligible = [name for name in ("strict", "loose") if arms[name]["conditional_gate"]["passed"]]
    winner = max(eligible, key=lambda name: arms[name]["groups"]["edge"]["conditional"]["hem_boundary_f1"],
                 default=None)
    decision = dict(winner=winner, eligible=eligible, oracle=arms["strict"]["oracle"],
                    evidence={path: sha256_file(root / path) for path in ("protocol.json", "evaluation/pilot.json")})
    atomic_json(root / "decision.json", decision)
    print("CONDITIONAL_LORA_WINNER", winner, decision["oracle"], flush=True)


def capture_eligible(root, split):
    if split != "development":
        return split == "pilot"
    root = Path(root)
    path = root / "decision.json"
    if not path.exists():
        return False
    decision = read(path)
    if any(sha256_file(root / name) != value for name, value in decision["evidence"].items()):
        raise ValueError("Conditional LoRA pilot evidence changed")
    return decision["winner"] in ("strict", "loose")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    (args.output / "evaluation").mkdir(parents=True, exist_ok=True)
    evaluate(args.output)


if __name__ == "__main__":
    main()
