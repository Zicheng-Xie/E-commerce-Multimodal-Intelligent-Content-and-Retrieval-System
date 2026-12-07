"""Evaluate append-only dress admission against the frozen Stage 1 predictions."""

import numpy as np

from multimodal_ecommerce.dress_protected_output import FIELDS, _same_bytes
from multimodal_ecommerce.dress_protected_study import compact_with_delta, summarize_records
from multimodal_ecommerce.dress_rank_evaluation import DRESS_METRICS, RECOVERED, _supplement_mask
from multimodal_ecommerce.regression_metrics import evaluate_curves


def _verify_append(native, baseline, candidate):
    native_count = len(native["labels"])
    baseline_count = len(baseline["labels"])
    frozen = _supplement_mask(baseline)
    expanded = _supplement_mask(candidate)
    if (native_count > baseline_count or baseline_count > len(expanded)
            or frozen[:native_count].any() or not frozen[native_count:].all()
            or not expanded[baseline_count:].all()):
        raise ValueError("Stage 2 requires the original native prefix and appended dress supplements")
    for key in FIELDS:
        if not _same_bytes(np.asarray(native[key]), np.asarray(baseline[key])[:native_count]):
            raise ValueError(f"Frozen native prediction changed: {key}")
    for key, value in baseline.items():
        old = np.asarray(value)
        if key not in candidate:
            raise ValueError(f"Missing frozen Stage 1 field: {key}")
        new = np.asarray(candidate[key])
        if key == "verifier_probabilities":
            new = new[:int(frozen.sum())]
        elif old.ndim and len(old) == baseline_count and key != "verifier_thresholds":
            new = new[:baseline_count]
        if key == "source" and old.dtype.kind == new.dtype.kind == "U":
            # New provenance text may need a wider string array. Existing
            # provenance values must still agree exactly, without truncation.
            if new.dtype.itemsize >= old.dtype.itemsize and np.array_equal(old, new):
                continue
        if not _same_bytes(old, new):
            raise ValueError(f"Frozen Stage 1 prediction changed: {key}")


def admission_row(image_id, native, baseline, candidate, gt):
    """Build one compact paired row and record both native and Stage 1 attribution."""
    _verify_append(native, baseline, candidate)
    compact, additions = compact_with_delta(image_id, native, candidate, gt)
    baseline_count = len(baseline["labels"])
    baseline_compact = dict(compact)
    for field in ("labels", "scores", "mask_ious"):
        baseline_compact[field] = compact[field][:baseline_count]
    baseline_additions = [item for item in additions if item["instance"] < baseline_count]

    # A candidate does not recover a new garment if any existing Stage 1 dress
    # already covers it at IoU .5, even when that older mask was ambiguous for
    # the stricter dress-vs-upper/lower classification gate.
    overlaps = np.asarray(baseline_compact["mask_ious"]).reshape(
        baseline_count, len(compact["gt_labels"]),
    )
    coverage = (
        overlaps[np.asarray(baseline["labels"]) == 3] >= .5
    ).any(axis=0)
    additional = []
    for item in additions[len(baseline_additions):]:
        target = item["target"]
        covered = target is not None and bool(coverage[target])
        outcome = "redundant" if covered and item["outcome"] in RECOVERED else item["outcome"]
        additional.append(dict(item, baseline_covered=covered, outcome=outcome))

    return dict(
        image_id=image_id, baseline=baseline_compact, candidate=compact,
        baseline_additions=baseline_additions, candidate_additions=additions, additional=additional,
    )


def admission_gate(baseline, candidate, additional, *, min_precision=.8):
    """Preserve all protected metrics and require reliable additional recovery."""
    if not 0 < min_precision <= 1:
        raise ValueError("The admission precision threshold must be in (0, 1]")
    old = baseline["metrics"]["per_class"]
    new = candidate["metrics"]["per_class"]
    delta = {
        key: new["3"][key] - old["3"][key]
        if new["3"][key] is not None and old["3"][key] is not None else None
        for key in DRESS_METRICS
    }
    recovery = candidate["recovery"]
    increment = additional["recovery"]
    checks = dict(
        protected_metrics_exact=all(old[key] == new[key] for key in ("1", "2")),
        dress_ap_improved=delta["ap"] is not None and delta["ap"] > 0,
        dress_ap50_retained=delta["ap50"] is not None and delta["ap50"] >= 0,
        dress_ap75_retained=delta["ap75"] is not None and delta["ap75"] >= 0,
        total_supplement_precision=recovery["incremental_precision"] >= min_precision,
        more_true_recoveries=recovery["recovered"] > baseline["recovery"]["recovered"]
        and increment["recovered"] > 0,
    )
    return dict(passed=all(checks.values()), checks=checks,
                delta_pp={key: 100 * gain if gain is not None else None for key, gain in delta.items()})


def evaluate_admission(rows, *, min_precision=.8):
    """Replay image-ID-ordered AP and compare frozen, total, and marginal recovery."""
    rows = sorted(rows, key=lambda row: row["image_id"])
    ids = [row["image_id"] for row in rows]
    if not rows or len(set(ids)) != len(ids):
        raise ValueError("Expected nonempty rows with unique image IDs")

    def recovery(key):
        additions = [item for row in rows for item in row[key]]
        return dict(recovery=summarize_records(additions), additions=additions)

    baseline = recovery("baseline_additions")
    candidate = recovery("candidate_additions")
    additional = recovery("additional")
    for arm, result in (("baseline", baseline), ("candidate", candidate)):
        result["metrics"] = evaluate_curves([row[arm] for row in rows], "mask_ious")
    gate = admission_gate(baseline, candidate, additional, min_precision=min_precision)
    return dict(images=len(rows), baseline=baseline, candidate=candidate, additional=additional, gate=gate)
