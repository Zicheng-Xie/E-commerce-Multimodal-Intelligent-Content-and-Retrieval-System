"""Train-only dress quality/class adaptation and independent error diagnostics."""

from __future__ import annotations

import time
from collections import Counter

import numpy as np

from multimodal_ecommerce.ap50_head import (
    FEATURE_NAMES,
    head_probabilities,
    rescore,
)


def classification_targets(gt_labels, mask_ious):
    """Four classes: 0=other; uncertain IoU and cross-class ties are ignored (-1)."""
    labels = np.asarray(gt_labels, int)
    overlaps = np.asarray(mask_ious, float)
    if overlaps.ndim != 2 or overlaps.shape[1] != len(labels):
        raise ValueError("Training IoU/GT shape mismatch")
    if not np.isfinite(overlaps).all() or np.any((overlaps < 0) | (overlaps > 1)):
        raise ValueError("Invalid training IoU")
    if any(c not in (1, 2, 3) for c in labels):
        raise ValueError("Unknown training category")
    y = np.full(len(overlaps), -1, dtype=np.int64)
    for j, row in enumerate(overlaps):
        best_by_class = np.array(
            [max(row[labels == c], default=0.0) for c in (1, 2, 3)]
        )
        order = np.argsort(-best_by_class, kind="stable")
        best, second = best_by_class[order[:2]]
        if best < 0.1:
            y[j] = 0
        elif best >= 0.5 and best - second >= 0.1 - 1e-12:
            y[j] = order[0] + 1
    return y


def classifier_network():
    import torch

    return torch.nn.Sequential(
        torch.nn.Linear(len(FEATURE_NAMES), 16), torch.nn.ReLU(), torch.nn.Linear(16, 4)
    )


def fit_classifier(features, targets, settings):
    """Fit on train candidates only, with train-only scaling and class balancing."""
    import torch

    torch.set_num_threads(settings["threads"])
    torch.manual_seed(settings["seed"])
    keep = targets >= 0
    x, y = np.asarray(features[keep], np.float32), np.asarray(targets[keep], np.int64)
    counts = np.bincount(y, minlength=4)
    if counts.min() < settings["minimum_positive_and_negative"]:
        raise ValueError(
            "Insufficient classifier class counts: " + str(counts.tolist())
        )
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-6] = 1
    tx, ty = torch.from_numpy((x - mean) / scale), torch.from_numpy(y)
    weight = torch.from_numpy((len(y) / (4 * counts)).astype(np.float32))
    model = classifier_network()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings["learning_rate"]["mlp16"],
        weight_decay=settings["weight_decay"],
    )
    generator = torch.Generator().manual_seed(settings["seed"])
    started, losses = time.perf_counter(), []
    for _ in range(settings["epochs"]):
        order = torch.randperm(len(tx), generator=generator)
        total = 0.0
        for offset in range(0, len(tx), settings["batch_size"]):
            ids = order[offset : offset + settings["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(
                model(tx[ids]), ty[ids], weight=weight
            )
            loss.backward()
            optimizer.step()
            total += loss.detach().item() * len(ids)
        losses.append(total / len(tx))
    return dict(
        model=model.state_dict(),
        optimizer=optimizer.state_dict(),
        torch_rng_state=torch.get_rng_state(),
        generator_state=generator.get_state(),
        mean=torch.from_numpy(mean),
        scale=torch.from_numpy(scale),
        settings=settings,
        class_counts=counts.tolist(),
        losses=losses,
        ignored_instances=int((~keep).sum()),
        seconds=time.perf_counter() - started,
    )


def classifier_probabilities(features, checkpoint):
    import torch

    if not len(features):
        return np.zeros((0, 4), np.float32)
    model = classifier_network()
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    x = (
        torch.from_numpy(np.asarray(features, np.float32)) - checkpoint["mean"]
    ) / checkpoint["scale"]
    with torch.inference_mode():
        return torch.softmax(model(x), dim=1).numpy()


def route_labels(labels, probabilities, threshold, margin=0.2):
    """Only dress<->upper/lower, never upper<->lower or automatic deletion."""
    labels = np.asarray(labels, np.int64)
    p = np.asarray(probabilities, float)
    if p.shape != (len(labels), 4) or not np.isfinite(p).all():
        raise ValueError("Invalid classifier outputs")
    if np.any((p < 0) | (p > 1)) or not np.allclose(p.sum(1), 1, atol=1e-5):
        raise ValueError("Invalid categorical probabilities")
    out = labels.copy()
    changes = []
    for j, old in enumerate(labels):
        new = int(np.argmax(p[j]))
        allowed = (old == 3 and new in (1, 2)) or (old in (1, 2) and new == 3)
        if (
            allowed
            and p[j, new] >= threshold
            and p[j, new] - p[j, old] >= margin - 1e-12
        ):
            out[j] = new
            changes.append(
                dict(
                    instance=j,
                    original_class=int(old),
                    new_class=new,
                    probabilities=p[j].tolist(),
                    reason="confident_dress_class_correction",
                )
            )
    return out, changes


def apply_adaptation(
    raw, features, fixed_heads, dress_head=None, classifier=None, threshold=None
):
    """Image/prediction-only transformation, from native scores exactly once."""
    if "original_detection_scores" in raw:
        raise ValueError(
            "Adaptation requires raw native scores, not already mixed scores"
        )
    out = rescore(raw, features, fixed_heads, 0.5)
    original_labels = np.asarray(raw["labels"], np.int64)
    labels, changes = original_labels.copy(), []
    if classifier is not None:
        if threshold not in (0.8, 0.9):
            raise ValueError("Unknown frozen correction threshold")
        labels, changes = route_labels(
            labels, classifier_probabilities(features, classifier), threshold
        )
    scores = out["scores"].copy()
    for category in (1, 2, 3):
        chosen = labels == category
        if category in (1, 2):
            chosen &= original_labels != category
            head = fixed_heads[str(category)]
        else:
            head = dress_head
        if not np.any(chosen):
            continue
        scores[chosen] = raw["scores"][chosen]
        if head is not None:
            scores[chosen] = 0.5 * raw["scores"][chosen] + 0.5 * head_probabilities(
                features[chosen], head
            )
    return (
        dict(out, labels=labels, scores=scores, original_labels=original_labels.copy()),
        changes,
    )


def upgrade_gate(baseline, candidate, settings):
    """Compare unrounded metrics, with explicit protection of upper/lower AP50."""
    deltas = {
        f"{c}_{k}": candidate["per_class"][c][k] - baseline["per_class"][c][k]
        for c in ("1", "2", "3")
        for k in ("ap", "ap50", "ap75")
    }
    checks = dict(
        dress_ap=deltas["3_ap"] >= settings["minimum_dress_ap_gain"] - 1e-12,
        dress_ap50=deltas["3_ap50"] >= settings["minimum_dress_ap50_gain"] - 1e-12,
        mean_ap=candidate["mean_ap"] > baseline["mean_ap"],
        upper_lower_ap50=all(deltas[f"{c}_ap50"] >= -1e-12 for c in ("1", "2")),
        upper_lower_ap_ap75=all(
            deltas[f"{c}_{k}"] >= -settings["maximum_upper_lower_ap_ap75_drop"] - 1e-12
            for c in ("1", "2")
            for k in ("ap", "ap75")
        ),
        dress_ap75=deltas["3_ap75"] >= -1e-12,
    )
    return dict(
        passed=all(checks.values()),
        checks=checks,
        deltas=deltas,
        mean_ap_gain=candidate["mean_ap"] - baseline["mean_ap"],
    )


def candidate_key(name, metrics):
    d = metrics["per_class"]["3"]
    return (-d["ap"], -d["ap50"], -metrics["mean_ap"], int(name.startswith("D2")), name)


def diagnose_dresses(raw_row, prediction, mask_ious, box_ious, gt_labels, gt_masks):
    """Nonexclusive GT-side events; geometric splitting is not visual confirmation."""
    labels = prediction["labels"]
    masks = prediction["masks"]
    events = []
    for k in np.flatnonzero(np.asarray(gt_labels) == 3):
        target = gt_masks[k]
        area = max(1, int(target.sum()))
        good = np.flatnonzero((labels == 3) & (mask_ious[:, k] >= 0.5))
        wrong = np.flatnonzero((labels != 3) & (mask_ious[:, k] >= 0.5))
        reasons = []
        if len(wrong):
            reasons.append("whole_dress_wrong_class")
        if not len(good):
            reasons.append("no_correct_mask50")
            if len(wrong):
                reasons.append("whole_wrong_without_correct")
            if not np.any(box_ious[:, k] >= 0.5):
                reasons.append("no_covering_box50")
            elif np.any((labels == 3) & (box_ious[:, k] >= 0.5)):
                reasons.append("same_class_box_mask_low")
        else:
            reasons.append("correct_candidate_present")
        pieces = {1: [], 2: []}
        for j, c in enumerate(labels):
            if c not in pieces:
                continue
            inside = int(np.logical_and(masks[j], target).sum())
            if inside / area >= 0.2 and inside / max(1, int(masks[j].sum())) >= 0.5:
                pieces[int(c)].append(j)
        pairs = []
        for a in pieces[1]:
            for b in pieces[2]:
                if (
                    prediction["boxes"][a, [1, 3]].mean()
                    >= prediction["boxes"][b, [1, 3]].mean()
                ):
                    continue
                union = np.logical_or(masks[a], masks[b])
                iou = np.logical_and(union, target).sum() / max(
                    1, np.logical_or(union, target).sum()
                )
                if iou >= 0.5:
                    competing = []
                    for j in (a, b):
                        competing.extend(
                            int(t)
                            for t in range(len(gt_labels))
                            if t != k
                            and gt_labels[t] == labels[j]
                            and mask_ious[j, t] >= 0.5
                        )
                    pairs.append(
                        dict(
                            upper=a,
                            lower=b,
                            union_iou=float(iou),
                            competing_annotated_targets=sorted(set(competing)),
                        )
                    )
        if pairs:
            reasons.append("split_geometric_candidate")
            if not len(good):
                reasons.append("split_without_correct_geometric")
        events.append(
            dict(
                image_id=raw_row["image_id"],
                target=int(k),
                leaf_category_id=int(raw_row["objects"][k]["category_id"]),
                reasons=reasons,
                split_pairs=pairs,
                wrong_class_instances=wrong.tolist(),
                visual_confirmation="not_reviewed",
            )
        )
    reverse = []
    for j in np.flatnonzero(labels == 3):
        if not np.any((np.asarray(gt_labels) == 3) & (mask_ious[j] >= 0.5)):
            for a in np.flatnonzero(np.asarray(gt_labels) == 1):
                for b in np.flatnonzero(np.asarray(gt_labels) == 2):
                    union = np.logical_or(gt_masks[a], gt_masks[b])
                    inside_a = np.logical_and(masks[j], gt_masks[a]).sum()
                    inside_b = np.logical_and(masks[j], gt_masks[b]).sum()
                    iou = np.logical_and(masks[j], union).sum() / max(
                        1, np.logical_or(masks[j], union).sum()
                    )
                    if (
                        inside_a / max(1, gt_masks[a].sum()) >= 0.2
                        and inside_b / max(1, gt_masks[b].sum()) >= 0.2
                        and iou >= 0.5
                    ):
                        reverse.append(
                            dict(
                                image_id=raw_row["image_id"],
                                instance=int(j),
                                upper_gt=int(a),
                                lower_gt=int(b),
                                union_iou=float(iou),
                                reason="separate_clothes_as_dress_geometric",
                                visual_confirmation="not_reviewed",
                            )
                        )
    return dict(
        targets=events,
        reverse_candidates=reverse,
        counts=dict(Counter(reason for e in events for reason in e["reasons"])),
    )
