"""Fixed-proposal dress features, train-only fitting and supplemental decisions."""

from dataclasses import dataclass

import numpy as np

from multimodal_ecommerce.dress_admission import admit_supplements
from multimodal_ecommerce.dress_guard_model import CONTAINMENT
from multimodal_ecommerce.dress_protected_fusion_model import _fit_linear
from multimodal_ecommerce.dress_repair import classification_targets
from multimodal_ecommerce.regression_metrics import evaluate_curves

HEADS = ("original", "relations", "weighted_hard")
ADD = (.50, .60, .70, .80, .90, .95)
VETO = (.02, .05, .10, .15, .20)


def intersections(masks):
    areas = np.count_nonzero(masks, axis=(1, 2))
    values = np.diag(areas)
    for i, mask in enumerate(masks):
        for j in range(i):
            values[i, j] = values[j, i] = np.count_nonzero(mask & masks[j])
    return areas, values


def relations(labels, masks, ids, areas, overlap):
    """Describe the best same-image upper/lower competitors to an existing mask."""
    features = []
    for idx in ids:
        mask = masks[idx]
        y = np.flatnonzero(mask.any(axis=1))
        if not len(y):
            raise ValueError("Empty local candidate")
        upper, waist, lower = np.array_split(mask[y[0]:y[-1]+1].sum(axis=1), 3)
        widths = [a.mean() if len(a) else 0. for a in (upper, waist, lower)]
        continuity = widths[1] / max(1., (widths[0] + widths[2]) / 2)
        peers = []
        values = []
        for cls in (1, 2):
            choices = [j for j in np.flatnonzero(labels == cls) if j != idx and overlap[idx, j] > 0]
            peer = max(choices, key=lambda j: overlap[idx, j], default=None)
            peers.append(peer)
            values.extend((float(peer is None), 0. if peer is None else overlap[idx, peer] / areas[idx],
                           0. if peer is None else overlap[idx, peer] / areas[peer]))
        union_iou = 0.
        if all(peer is not None for peer in peers):
            union = masks[peers[0]] | masks[peers[1]]
            union_iou = np.count_nonzero(mask & union) / np.count_nonzero(mask | union)
        features.append([*values, union_iou, continuity])
    return np.asarray(features, dtype=np.float32).reshape(-1, 8)


@dataclass
class Example:
    image_id: str
    labels: np.ndarray
    scores: np.ndarray
    ids: np.ndarray
    supplement_scores: np.ndarray
    probabilities: np.ndarray
    thresholds: np.ndarray
    old_links: tuple
    old_scores: tuple
    dedup: np.ndarray
    gt_labels: np.ndarray
    mask_ious: np.ndarray
    class_targets: np.ndarray
    x: np.ndarray
    relation: np.ndarray
    hard: np.ndarray


def example(image_id, prediction, vectors, gt, config, *, training=False):
    from module3_class_regression import _mask_overlaps

    n = int(np.count_nonzero(~prediction["is_supplement"]))
    native = {name: value[:n] for name, value in prediction.items()}
    labels = native["labels"]
    old = tuple(int(i) for i in prediction["linked_baseline_indices"][n:])
    ids = vectors["ids"]
    probabilities = vectors["probabilities"]
    if (not np.array_equal(prediction["is_supplement"], np.arange(len(prediction["labels"])) >= n)
            or len(old) != len(set(old)) or not set(old) <= set(ids.tolist())
            or np.any(prediction["labels"][n:] != 3) or np.any(~np.isin(labels[ids], (1, 2)))
            or any(not np.array_equal(prediction[key][n:], native[key][list(old)]) for key in ("boxes", "masks"))
            or vectors["x"].shape[0] != len(ids)):
        raise ValueError("Candidate/source identities do not match: " + image_id)
    areas, overlap = intersections(native["masks"])
    containment = overlap / np.maximum(1, areas[:, None])
    union = areas[:, None] + areas[None, :] - overlap
    dedup = (containment >= CONTAINMENT) | (overlap / np.maximum(union, 1) >= config["dress_dedup_iou"])
    gt_labels, gt_masks, _ = gt
    ious = _mask_overlaps(native["masks"], gt_masks)
    classes = classification_targets(gt_labels, ious[ids])
    hard = np.zeros(len(ids), dtype=bool)
    if training:
        admitted, _ = admit_supplements(prediction, native, ids, probabilities, vectors["thresholds"],
                                        vectors["scores"], max_supplements=config["max_supplements"],
                                        dress_dedup_iou=config["dress_dedup_iou"])
        mistaken = np.isin(ids, admitted["linked_baseline_indices"][n:])
        hard = mistaken & np.isin(classes, (1, 2))
    return Example(image_id, labels, native["scores"], ids, vectors["scores"], probabilities,
                   vectors["thresholds"], old, tuple(float(s) for s in prediction["scores"][n:]),
                   dedup, gt_labels, ious, classes, vectors["x"],
                   relations(labels, native["masks"], ids, areas, overlap), hard)


def design(item, head):
    return item.x if head == "original" else np.concatenate((item.x, item.relation), axis=1)


def fit(items, head):
    eligible = [item for item in items if np.any(item.class_targets >= 0)]
    x = np.concatenate([design(item, head)[item.class_targets >= 0] for item in eligible])
    y = np.concatenate([item.class_targets[item.class_targets >= 0] == 3 for item in eligible])
    hard = np.concatenate([item.hard[item.class_targets >= 0] for item in eligible])
    applied = hard if head == "weighted_hard" else np.zeros_like(hard)
    model = _fit_linear(x, y, applied, visual_weight=1.)
    return model, dict(examples=len(y), positive=int(y.sum()), hard=int(hard.sum()), upweighted=int(applied.sum()))


def choose(item, values, add, veto, quota=2):
    """Preserve order and scores of retained supplements, fill remaining places only."""
    positions = {int(i): j for j, i in enumerate(item.ids)}
    kept, audit = [], {}
    for idx, score in zip(item.old_links, item.old_scores, strict=True):
        value = float(values[positions[idx]])
        if veto is not None and value < veto:
            audit[idx] = ("withdrawn", value)
        else:
            kept.append((idx, score))
            audit[idx] = ("retained", value)
    dresses = [*np.flatnonzero(item.labels == 3), *(idx for idx, _ in kept)]
    previously_admitted = set(item.old_links)
    eligible = [j for j in range(len(values)) if item.ids[j] not in previously_admitted and values[j] >= add]
    eligible.sort(key=lambda j: (-float(values[j]), -float(item.supplement_scores[j]), int(item.ids[j])))
    for j in eligible:
        idx = int(item.ids[j])
        if len(kept) >= quota:
            audit[idx] = ("quota", float(values[j]))
        elif item.dedup[idx, dresses].any():
            audit[idx] = ("duplicate_mask", float(values[j]))
        else:
            kept.append((idx, float(item.supplement_scores[j])))
            dresses.append(idx)
            audit[idx] = ("added", float(values[j]))
    return kept, audit


def compact(item, supplements):
    ids = [idx for idx, _ in supplements]
    n = len(item.labels)
    rows = list(range(n)) + ids
    return dict(image_id=item.image_id, gt_labels=item.gt_labels.tolist(),
                labels=[*item.labels.tolist(), *([3] * len(ids))],
                scores=[*item.scores.tolist(), *(score for _, score in supplements)],
                mask_ious=item.mask_ious[rows].tolist())


def credit(item, supplements):
    """Count distinct truths reached by clearly matched supplements."""
    target = {}
    dresses = item.gt_labels == 3
    already = set(np.flatnonzero((item.mask_ious[item.labels == 3] >= .5).any(axis=0)))
    positions = dict(zip(item.ids.tolist(), item.class_targets.tolist(), strict=True))
    for idx, _ in supplements:
        if positions[idx] != 3:
            continue
        j = int(np.argmax(np.where(dresses, item.mask_ious[idx], -1)))
        if j not in already:
            already.add(j)
            target[idx] = j
    return target


def evaluate(items, outputs, *, metrics):
    before, after = [], []
    total = true = original = lost = added = added_true = withdrawn = withdrawn_false = withdrawn_true = 0
    audit = []
    for item, (new, trace) in zip(items, outputs, strict=True):
        old = list(zip(item.old_links, item.old_scores, strict=True))
        credited, previous = credit(item, new), credit(item, old)
        old_targets, new_targets = set(previous.values()), set(credited.values())
        total += len(new)
        true += len(new_targets)
        original += len(old_targets)
        lost += len(old_targets - new_targets)
        for idx, (action, score) in trace.items():
            if action == "added":
                added += 1
                added_true += int(idx in credited and credited[idx] not in old_targets)
            if action == "withdrawn":
                withdrawn += 1
                withdrawn_true += int(idx in previous)
                withdrawn_false += int(idx not in previous)
            if metrics:
                audit.append(dict(image_id=item.image_id, native_index=idx, action=action, verifier_score=score,
                                  old_target=previous.get(idx), new_target=credited.get(idx)))
        if metrics:
            before.append(compact(item, old))
            after.append(compact(item, new))
    precision = true / total if total else 0.
    result = dict(predicted=total, recovered=true, original_recovered=original, net_recovered=true-original,
                  old_correct_targets_lost=lost, precision=precision, added=added, added_correct=added_true,
                  added_precision=added_true/added if added else 0., withdrawn=withdrawn,
                  withdrawn_false=withdrawn_false, withdrawn_correct=withdrawn_true)
    if metrics:
        old = evaluate_curves(before, "mask_ious")["per_class"]
        new = evaluate_curves(after, "mask_ious")["per_class"]
        delta = {m: 100 * (new["3"][m] - old["3"][m]) for m in ("ap", "ap50", "ap75")}
        gate = dict(protected_exact=all(old[c] == new[c] for c in ("1", "2")), dress_ap_positive=delta["ap"] > 0,
                    ap50_ap75_retained=min(delta["ap50"], delta["ap75"]) >= 0,
                    correct_recoveries_increased=true > original, supplement_precision=precision >= .8,
                    old_correct_preserved=lost == 0)
        result.update(baseline=old, candidate=new, delta_pp=delta, checks=gate, passed=all(gate.values()), audit=audit)
    return result
