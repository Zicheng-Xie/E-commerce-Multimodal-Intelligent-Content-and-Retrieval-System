"""Run and audit true isolated dress prompts on the original 500-image set."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import time

from module3_grounded_prompt import exclusive
from multimodal_ecommerce.dress_class_inference import load_fresh, verify
from multimodal_ecommerce.dress_class_study import heads
from multimodal_ecommerce.dress_guard_prompt import (
    PHRASES, IsolatedDressProbe, load_prompt_record, save_prompt_record,
)
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_protected_output import append_dress_supplements
from multimodal_ecommerce.dress_protected_retrieval import RecoveryConfig
from multimodal_ecommerce.dress_protected_study import (
    candidates_from_prediction, compact_with_delta, summarize_records,
)
from multimodal_ecommerce.dress_quality import score_branch
from multimodal_ecommerce.grounded_segmentation import (
    digest, file_bundle_identity, gt_arrays, iter_rows, mapped_row,
)
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file

PRIOR = Path("artifacts/module3_dress_class_v1")
DEFAULT = Path("artifacts/module3_dress_guard_prompts_v1")


def protocol(root, spec):
    from multimodal_ecommerce import dress_guard_prompt

    manifest = PRIOR / "subsets/development.jsonl"
    files = [manifest, Path(__file__), Path(dress_guard_prompt.__file__)]
    frozen = dict(
        base=spec["base"], upstream_identity=digest(spec), phrases=list(PHRASES),
        recovery=asdict(RecoveryConfig()), files={str(f): sha256_file(f) for f in files},
        development_images=500, input_role="development", inference_gt_used=False,
        native_hq_only=True, shared_hq_encoding=True, detector_labels=[3],
    )
    frozen["identity"] = digest(frozen)
    path = root / "protocol.json"
    if path.exists():
        if read(path) != frozen:
            raise ValueError("Prompt protocol differs from the frozen execution")
    else:
        root.mkdir(parents=True, exist_ok=True)
        atomic_json(path, frozen)
    return frozen, sorted(iter_rows(manifest), key=lambda r: r["image_id"])


def base_prediction(row, identity, fixed, dress):
    raw, features = load_fresh(PRIOR, "development", "v4", row, identity)
    return score_branch(raw, features, raw, features, fixed, dress)


def run(root, spec, frozen, rows, fixed, dress):
    with exclusive(root / "locks/forward"):
        for key in ("dino", "sam"):
            if file_bundle_identity(spec["base"][key + "_path"]) != spec["models"][key]:
                raise ValueError("Pretrained model assets changed")
        probe = IsolatedDressProbe(frozen["base"], recovery=RecoveryConfig(**frozen["recovery"]))
        started = time.perf_counter()
        completed = 0
        calls = Counter()
        for row in rows:
            try:
                _, receipt = load_prompt_record(root, row, frozen["identity"], predictions=False)
            except FileNotFoundError:
                path = Path(row["image_path"])
                if row["split"] != "validation" or sha256_file(path) != row["image_sha256"]:
                    raise ValueError("Input bytes or split changed: " + row["image_id"])
                base = base_prediction(row, frozen["upstream_identity"], fixed, dress)
                raw, receipt = probe.predict(path, base)
                save_prompt_record(root, row, frozen["identity"], raw, receipt)
            completed += 1
            calls.update(receipt["calls"])
            if completed % 20 == 0 or completed == len(rows):
                print("GUARD_PROMPT", completed, len(rows), dict(calls), flush=True)
        atomic_json(root / "execution.json", dict(
            identity=frozen["identity"], images=completed, actual_calls=dict(calls),
            wall_seconds=time.perf_counter() - started,
        ))


def report(root, frozen, rows, fixed, dress):
    scores = {name: [] for name in ("v4", *PHRASES)}
    additions = {phrase: [] for phrase in PHRASES}
    counts = {phrase: Counter() for phrase in PHRASES}
    trig, pairs, calls = 0, 0, Counter()
    for row in rows:
        base = base_prediction(row, frozen["upstream_identity"], fixed, dress)
        predictions, receipt = load_prompt_record(root, row, frozen["identity"])
        trig += receipt["triggered"]
        pairs += len(receipt["pairs"])
        calls.update(receipt["calls"])
        gt = gt_arrays(mapped_row(row))
        base_eval, _ = compact_with_delta(row["image_id"], base, base, gt)
        scores["v4"].append(base_eval)
        for phrase in PHRASES:
            if phrase not in predictions:
                scores[phrase].append(base_eval)
                continue
            arm = receipt["arms"][phrase]
            counts[phrase].update(detector=arm["detector_instances"], decoded=arm["decoded_instances"],
                                  coverage_both=len(arm["eligible_indices"]))
            candidates = candidates_from_prediction(predictions[phrase], arm["eligible_indices"])
            output = append_dress_supplements(
                base, candidates, source="isolated:" + phrase,
                max_supplements=2, dress_mask_iou_threshold=.5,
            )
            compact, cases = compact_with_delta(row["image_id"], base, output, gt)
            scores[phrase].append(compact)
            additions[phrase].extend(cases)
    metrics = {name: evaluate_curves(values, "mask_ious") for name, values in scores.items()}
    for phrase in PHRASES:
        if any(metrics[phrase]["per_class"][c] != metrics["v4"]["per_class"][c] for c in ("1", "2")):
            raise ValueError("A zero-shot prompt arm changed protected class evaluation")
    result = dict(
        identity=frozen["identity"], images=len(rows), triggered_images=trig, triggered_pairs=pairs,
        actual_calls=dict(calls), verified_head_used=False, protected_metrics_exact=True,
        arms={p: dict(**counts[p], **summarize_records(additions[p])) for p in PHRASES},
        dress_metrics={
            name: {k: result["per_class"]["3"][k] for k in ("ap", "ap50", "ap75")}
            for name, result in metrics.items()
        },
    )
    atomic_json(root / "zero_shot_summary.json", result)
    atomic_json(root / "zero_shot_additions.json", additions)
    atomic_json(root / "zero_shot_metrics.json", metrics)
    print("GUARD_PROMPT_COMPLETE", result, flush=True)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("stage", choices=("run", "report"))
    args.add_argument("--output", type=Path, default=DEFAULT)
    options = args.parse_args()
    spec = verify(PRIOR)
    frozen, rows = protocol(options.output, spec)
    if (len(rows) != frozen["development_images"] or len({r["image_id"] for r in rows}) != len(rows)
            or any(r["split"] != "validation" for r in rows)):
        raise ValueError("Original 500-image development manifest required")
    fixed, dress = heads(spec)
    if options.stage == "run":
        run(options.output, spec, frozen, rows, fixed, dress)
    report(options.output, frozen, rows, fixed, dress)


if __name__ == "__main__":
    main()
