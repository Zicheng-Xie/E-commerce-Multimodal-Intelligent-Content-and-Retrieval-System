"""Evaluate new scores on the exact set of already accepted dress predictions."""

from collections import defaultdict

import numpy as np

from multimodal_ecommerce.dress_protected_output import _same_bytes
from multimodal_ecommerce.dress_protected_study import summarize_records
from multimodal_ecommerce.regression_metrics import _arrays, evaluate_curves


BASELINE = "baseline"
DRESS_METRICS = ("ap", "ap50", "ap75")
RECOVERED = {"recovered_wrong_class", "recovered_new_mask"}


def _supplement_mask(prediction):
    labels = np.asarray(prediction["labels"])
    flags = np.asarray(prediction["is_supplement"])
    if flags.dtype != np.bool_ or flags.shape != labels.shape or flags.ndim != 1:
        raise ValueError("Expected a Boolean supplement flag for each prediction")
    if np.any(flags & (labels != 3)):
        raise ValueError("Stage 1 only scores dress supplements")
    return flags


def _validated_replacements(values, count):
    scores = np.asarray(values, dtype=np.float64)
    if scores.shape != (count,) or not np.all(np.isfinite(scores)) or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Expected one finite score in [0,1] per dress supplement")
    return scores


def assert_score_only(baseline, candidate):
    """Check identity, geometry, instance order and all retained native scores."""
    flags = _supplement_mask(baseline)
    if set(baseline) != set(candidate):
        raise ValueError("Prediction fields changed during dress rescoring")
    for key, value in baseline.items():
        old, new = np.asarray(value), np.asarray(candidate[key])
        if key == "scores":
            if old.dtype != new.dtype or old.shape != flags.shape or new.shape != old.shape:
                raise ValueError("Score shape or dtype changed")
            if not _same_bytes(old[~flags], new[~flags]):
                raise ValueError("A native prediction score changed")
            _validated_replacements(new[flags], int(flags.sum()))
        elif value is not candidate[key] and not _same_bytes(old, new):
            raise ValueError(f"Prediction field {key} changed during dress rescoring")


def apply_rank_scores(prediction, supplement_scores):
    """Clone only the scores and leave the actual output order intact."""
    flags = _supplement_mask(prediction)
    scores = np.asarray(prediction["scores"]).copy()
    if scores.dtype.kind != "f" or scores.shape != flags.shape:
        raise ValueError("Expected one floating-point score per prediction")
    scores[flags] = _validated_replacements(supplement_scores, int(flags.sum()))
    result = dict(prediction, scores=scores)
    assert_score_only(prediction, result)
    return result


def _indexed_additions(row):
    labels = np.asarray(row["labels"])
    indices = np.asarray(row["supplement_indices"])
    if indices.ndim != 1 or (len(indices) and indices.dtype.kind not in "iu"):
        raise ValueError("Expected an integer index for each dress supplement")
    index_list = indices.tolist()
    if index_list != sorted(set(index_list)) or any(i < 0 or i >= len(labels) or labels[i] != 3 for i in index_list):
        raise ValueError("Invalid original dress supplement indices")
    additions = row["additions"]
    if [item["instance"] for item in additions] != index_list or any(
        item["image_id"] != row["image_id"] for item in additions
    ):
        raise ValueError("Frozen supplement outcomes must match candidate identities in order")
    return index_list, {item["instance"]: item["outcome"] for item in additions}


def _rescore_row(row, indices, scores):
    # Runtime restores scores to the original float32 prediction array.
    # Round here identically so the evaluator also resolves score ties identically.
    dtype = np.dtype(row.get("score_dtype", "float32"))
    if dtype.kind != "f":
        raise ValueError("Compact predictions require a floating-point score dtype")
    original = np.asarray(row["scores"], dtype=dtype)
    flags = np.zeros(len(original), dtype=bool)
    flags[indices] = True
    prediction = dict(labels=row["labels"], scores=original, is_supplement=flags)
    updated = apply_rank_scores(prediction, scores)
    return dict(row, scores=updated["scores"].tolist())


def _top_prefix(ranking, k):
    prefix = ranking[:k]
    false = [entry for entry in prefix if not entry["matched_at_iou50"]]
    return dict(
        predictions=len(prefix),
        true_positives=len(prefix) - len(false),
        false_positives=len(false),
        false_supplements=sum(entry["is_supplement"] for entry in false),
        recovered_supplements=sum(entry["frozen_outcome"] in RECOVERED for entry in prefix),
    )


def _rank_dresses(rows, statuses, top_ks):
    ground_truth, predictions = {}, []
    for row, status in zip(rows, statuses, strict=True):
        gt, labels, scores, overlaps = _arrays(row, "mask_ious")
        image = row["image_id"]
        ground_truth[image] = np.flatnonzero(gt == 3)
        predictions.extend(
            (float(scores[j]), image, int(j), overlaps[j], status.get(j))
            for j in np.flatnonzero(labels == 3)
        )
    # Input rows are in image-ID order and candidate indices in instance order.
    predictions.sort(key=lambda item: -item[0])
    used = defaultdict(set)
    ranking = []
    for rank, (score, image, idx, overlaps, outcome) in enumerate(predictions, 1):
        available = [i for i in ground_truth[image] if i not in used[image]]
        gt_index = max(available, key=lambda i: overlaps[i], default=None)
        matched = gt_index is not None and overlaps[gt_index] >= .5
        if matched:
            used[image].add(gt_index)
        ranking.append(dict(rank=rank, image_id=image, instance=idx, score=score,
                            matched_at_iou50=bool(matched), is_supplement=outcome is not None,
                            frozen_outcome=outcome))
    recovered = [entry for entry in ranking if entry["frozen_outcome"] in RECOVERED]
    return dict(
        total_dress=len(ranking),
        **{f"top{k}": _top_prefix(ranking, k) for k in top_ks},
        correct_supplement_ranks=recovered,
        false_supplement_ranks=[entry for entry in ranking
                                if entry["is_supplement"] and entry["frozen_outcome"] not in RECOVERED],
        median_correct_supplement_rank=float(np.median([e["rank"] for e in recovered])) if recovered else None,
    )


def stage1_gate(baseline_result, variant_result):
    """Require a better dress AP and protect both other thresholds and classes."""
    base = baseline_result["metrics"]["per_class"]
    new = variant_result["metrics"]["per_class"]
    deltas = {
        key: float(new["3"][key] - base["3"][key]) if base["3"][key] is not None else None
        for key in DRESS_METRICS
    }
    checks = dict(
        protected_metrics_exact=all(base[c] == new[c] for c in ("1", "2")),
        prediction_counts_exact=all(base[c]["predictions"] == new[c]["predictions"] for c in ("1", "2", "3")),
        frozen_recovery_exact=baseline_result["recovery"] == variant_result["recovery"],
        dress_ap_improved=deltas["ap"] is not None and deltas["ap"] > 0,
        dress_ap50_retained=deltas["ap50"] is not None and deltas["ap50"] >= 0,
        dress_ap75_retained=deltas["ap75"] is not None and deltas["ap75"] >= 0,
    )
    return dict(passed=all(checks.values()), checks=checks,
                delta_pp={key: None if delta is None else 100 * delta for key, delta in deltas.items()})


def evaluate(rows, variants, *, top_ks=(100, 500)):
    """Replay AP with original geometry and scores after quota and deduplication.

    Each variant supplies one vector of supplemental scores per input row, in
    original instance order. Additions and correctness remain attached to the
    original identities, separately from score-ordered TP/FP matching.
    """
    if BASELINE in variants:
        raise ValueError("The baseline always uses original scores")
    rows = list(rows)
    images = [row["image_id"] for row in rows]
    if not rows or len(set(images)) != len(rows):
        raise ValueError("Expected nonempty rows with unique image IDs")
    if len(set(top_ks)) != len(top_ks) or any(not isinstance(k, int) or k < 1 for k in top_ks):
        raise ValueError("Expected unique positive ranking cutoffs")
    order = sorted(range(len(rows)), key=lambda i: images[i])
    rows = [rows[i] for i in order]
    indices, statuses = zip(*(_indexed_additions(row) for row in rows), strict=True)
    recovery = summarize_records([item for row in rows for item in row["additions"]])

    def measure(values):
        return dict(metrics=evaluate_curves(values, "mask_ious"),
                    ranking=_rank_dresses(values, statuses, top_ks), recovery=recovery)

    results = {BASELINE: measure(rows)}
    for name, replacement in variants.items():
        replacement = list(replacement)
        if len(replacement) != len(rows):
            raise ValueError("Each ranking variant must score every original image")
        updated = [
            _rescore_row(row, index, replacement[i])
            for row, index, i in zip(rows, indices, order, strict=True)
        ]
        result = measure(updated)
        result["gate"] = stage1_gate(results[BASELINE], result)
        result["delta_pp"] = result["gate"]["delta_pp"]
        results[name] = result
    return results
