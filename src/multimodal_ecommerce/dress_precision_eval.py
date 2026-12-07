"""Evaluate a replacement for the adopted dress supplement branch."""

from collections import Counter, defaultdict

import numpy as np

from multimodal_ecommerce.dress_hard_verifier import choose, compact, credit
from multimodal_ecommerce.regression_metrics import evaluate_curves


THRESHOLDS = tuple(step / 100 for step in range(30, 100, 5))
MIN_PRECISION = 0.80
MIN_RETENTION = 0.90
METRICS = ("ap", "ap50", "ap75")


def _unmatched(kind):
    return {
        -1: "ambiguous_or_weak_geometry",
        0: "negligible_overlap",
        1: "clear_upper_lower",
        2: "clear_upper_lower",
        3: "duplicate_target",
    }[kind]


def _compare(item, old, new):
    old_rows, _ = old
    new_rows, _ = new
    parent = list(zip(item.old_links, item.old_scores, strict=True))
    parent_ids = set(item.old_links)
    old_ids = {idx for idx, _ in old_rows}
    new_ids = {idx for idx, _ in new_rows}
    old_credit = credit(item, old_rows)
    new_credit = credit(item, new_rows)
    old_hard_targets = {target for idx, target in old_credit.items() if idx not in parent_ids}
    new_hard_targets = {target for idx, target in new_credit.items() if idx not in parent_ids}
    positions = dict(zip(item.ids.tolist(), item.class_targets.tolist(), strict=True))
    old_false_ids = old_ids - old_credit.keys()
    new_false_ids = new_ids - new_credit.keys()
    added_ids = new_ids - old_ids
    added_correct = sum(new_credit[idx] not in old_credit.values() for idx in added_ids & new_credit.keys())
    hard_unmatched = Counter(_unmatched(positions[idx]) for idx in new_false_ids - parent_ids)
    counts = dict(
        baseline_predicted=len(old_rows), predicted=len(new_rows),
        baseline_correct=len(old_credit), correct=len(new_credit),
        baseline_false=len(old_false_ids), false=len(new_false_ids),
        baseline_hard_correct=len(old_hard_targets), hard_correct=len(new_hard_targets),
        baseline_hard_false=len(old_false_ids - parent_ids), hard_false=len(new_false_ids - parent_ids),
        hard_correct_retained=len(old_hard_targets & new_hard_targets),
        hard_correct_lost=len(old_hard_targets - new_hard_targets),
        hard_correct_new=len(new_hard_targets - old_hard_targets),
        added=len(added_ids), added_correct=added_correct,
        added_false=len(added_ids & new_false_ids), removed=len(old_ids - new_ids),
        removed_false=len(old_false_ids - new_ids),
        unmatched_clear_upper_lower=hard_unmatched["clear_upper_lower"],
        ambiguous_unmatched=hard_unmatched["ambiguous_or_weak_geometry"],
        negligible_overlap_unmatched=hard_unmatched["negligible_overlap"],
        duplicate_target_unmatched=hard_unmatched["duplicate_target"],
    )
    parent_exact = (old_rows[:len(parent)] == new_rows[:len(parent)] == parent
                    and len(old_ids) == len(old_rows) <= 2 and len(new_ids) == len(new_rows) <= 2)
    return counts, parent_exact, old_credit, new_credit


def _audit(item, old, new, old_credit, new_credit, old_probs, probs):
    old_rows, old_trace = old
    new_rows, new_trace = new
    old_ids = {idx for idx, _ in old_rows}
    new_ids = {idx for idx, _ in new_rows}
    parent_ids = set(item.old_links)
    entries = []
    for position, (idx, kind) in enumerate(zip(item.ids.tolist(), item.class_targets.tolist(), strict=True)):
        reason, probability = new_trace.get(idx, ("below_threshold", None))
        previous_reason, previous_probability = old_trace.get(idx, ("below_threshold", None))
        if probs is not None:
            probability = float(probs[position])
        if old_probs is not None:
            previous_probability = float(old_probs[position])
        action = reason
        if idx in new_ids:
            action = "retained" if idx in old_ids else "added"
        elif idx in old_ids:
            action = "removed"
        entries.append(dict(
            image_id=item.image_id, native_index=idx, source="dual" if idx in parent_ids else "hard",
            action=action, decision=reason, baseline_decision=previous_reason,
            baseline_probability=previous_probability, verifier_score=probability,
            baseline_target=old_credit.get(idx), candidate_target=new_credit.get(idx),
            clear_class=kind if kind > 0 else None,
            error_type=_unmatched(kind) if idx in new_ids and idx not in new_credit else None,
            baseline_error_type=_unmatched(kind) if idx in old_ids and idx not in old_credit else None,
            occupied_slots=len(new_rows),
        ))
    return entries


def _ratios(counts):
    return dict(
        baseline_precision=counts["baseline_correct"] / counts["baseline_predicted"] if counts["baseline_predicted"] else 0.,
        precision=counts["correct"] / counts["predicted"] if counts["predicted"] else 0.,
        retention=counts["hard_correct_retained"] / counts["baseline_hard_correct"] if counts["baseline_hard_correct"] else 1.,
        hard_precision=counts["hard_correct"] / (counts["hard_correct"] + counts["hard_false"])
        if counts["hard_correct"] + counts["hard_false"] else 0.,
        added_precision=counts["added_correct"] / counts["added"] if counts["added"] else 0.,
    )


def evaluate(items, old_outputs, new_outputs, *, metrics=True, baseline_probabilities=None, probabilities=None):
    total = Counter()
    protected = True
    before, after, audit = [], [], []
    for i, (item, old, new) in enumerate(zip(items, old_outputs, new_outputs, strict=True)):
        counts, parent_exact, old_credit, new_credit = _compare(item, old, new)
        total.update(counts)
        protected &= parent_exact
        if metrics:
            before.append(compact(item, old[0]))
            after.append(compact(item, new[0]))
            baseline_probs = baseline_probabilities[i] if baseline_probabilities is not None else None
            probs = probabilities[i] if probabilities is not None else None
            audit.extend(_audit(item, old, new, old_credit, new_credit, baseline_probs, probs))
    result = dict(total, **_ratios(total))
    checks = dict(protected_exact=protected, supplement_precision=result["precision"] >= MIN_PRECISION,
                  existing_dress_retention=result["retention"] >= MIN_RETENTION)
    if metrics:
        base = evaluate_curves(before, "mask_ious")["per_class"]
        candidate = evaluate_curves(after, "mask_ious")["per_class"]
        delta = {m: 100 * (candidate["3"][m] - base["3"][m]) if base["3"][m] is not None else None for m in METRICS}
        checks["protected_exact"] &= all(base[cls] == candidate[cls] for cls in ("1", "2"))
        checks["dress_metrics_retained"] = all(v is not None and v >= 0 for v in delta.values())
        checks["dress_metric_improved"] = any(v is not None and v > 0 for v in delta.values())
        result.update(baseline=base, candidate=candidate, delta_pp=delta, audit=audit)
    result.update(checks=checks, passed=all(checks.values()))
    return result


def select_threshold(items, old_outputs, predictions):
    grid = []
    for threshold in THRESHOLDS:
        selected = [choose(item, values, threshold, None) for item, values in zip(items, predictions, strict=True)]
        stats = evaluate(items, old_outputs, selected, metrics=False)
        grid.append(dict(threshold=threshold, eligible=stats["passed"], **stats))

    def rank(row):
        if row["eligible"]:
            return 1, row["correct"], -row["false"], row["threshold"]
        return 0, row["retention"] >= MIN_RETENTION, row["precision"], row["correct"], -row["false"], row["threshold"]

    return max(grid, key=rank), grid


def _dress_row(item, output):
    row = compact(item, output[0])
    gt = item.gt_labels == 3
    predictions = np.asarray(row["labels"], dtype=int) == 3
    overlaps = np.asarray(row["mask_ious"]).reshape(len(predictions), len(gt))
    return dict(image_id=item.image_id, gt_labels=[3] * int(gt.sum()), labels=[3] * int(predictions.sum()),
                scores=np.asarray(row["scores"])[predictions].tolist(), mask_ious=overlaps[predictions][:, gt].tolist())


def _interval(values):
    return dict(valid_repetitions=len(values), interval=np.percentile(values, [2.5, 97.5]).tolist() if values else None)


def bootstrap(items, old_outputs, new_outputs, groups, *, repetitions=300, seed=42):
    """Resample complete paired product groups and recompute mask AP."""
    by_group = defaultdict(list)
    group_counts = {}
    affected = set()
    before, after = [], []
    for i, (item, old, new, group) in enumerate(zip(items, old_outputs, new_outputs, groups, strict=True)):
        by_group[group].append(i)
        group_counts.setdefault(group, Counter()).update(_compare(item, old, new)[0])
        if old[0] != new[0]:
            affected.add(group)
        before.append(_dress_row(item, old))
        after.append(_dress_row(item, new))
    keys = list(by_group)
    if not keys or repetitions < 1:
        raise ValueError("Expected paired observations in at least one group and a positive bootstrap count")
    rng = np.random.default_rng(seed)
    deltas = {name: [] for name in METRICS}
    precision, retention = [], []
    for _ in range(repetitions):
        sampled = [keys[i] for i in rng.integers(0, len(keys), size=len(keys))]
        indices = sorted(i for group in sampled for i in by_group[group])
        old = evaluate_curves([before[i] for i in indices], "mask_ious")["per_class"]["3"]
        new = evaluate_curves([after[i] for i in indices], "mask_ious")["per_class"]["3"]
        for name in METRICS:
            if old[name] is not None:
                deltas[name].append(100 * (new[name] - old[name]))
        counts = Counter()
        for group in sampled:
            counts.update(group_counts[group])
        if counts["predicted"]:
            precision.append(counts["correct"] / counts["predicted"])
        if counts["baseline_hard_correct"]:
            retention.append(counts["hard_correct_retained"] / counts["baseline_hard_correct"])
    return dict(groups=len(keys), affected_groups=len(affected), repetitions=repetitions, seed=seed,
                delta_pp={key: _interval(values) for key, values in deltas.items()},
                precision=_interval(precision), retention=_interval(retention))
