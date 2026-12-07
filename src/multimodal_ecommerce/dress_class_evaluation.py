"""GT-side error attribution and selection for dress category correction."""

from collections import Counter, defaultdict

import numpy as np

from multimodal_ecommerce.dress_repair import diagnose_dresses
from multimodal_ecommerce.grounded_segmentation import gt_arrays, mapped_row


def diagnostics(row, pred, gt):
    from module3_class_regression import _mask_overlaps
    from module3_grounded import bbox_overlaps

    gt_labels, masks, boxes = gt
    masks_iou = _mask_overlaps(pred["masks"], masks)
    boxes_iou = bbox_overlaps(pred["boxes"], boxes)
    diagnoses = diagnose_dresses(row, pred, masks_iou, boxes_iou, gt_labels, masks)
    compact = dict(image_id=row["image_id"], gt_labels=gt_labels.tolist(),
                   labels=pred["labels"].tolist(), scores=pred["scores"].tolist(),
                   mask_ious=masks_iou.tolist(), box_ious=boxes_iou.tolist())
    for event in diagnoses["targets"]:
        k = event["target"]
        obj = row["objects"][k]
        # DeepFashion2 has sleeve/style categories, not garment length labels.
        ratio = obj["bbox"][3] / row["height"]
        event["bbox_height_ratio"] = ratio
        event["extent_proxy"] = "shorter_in_image" if ratio < 0.5 else "taller_in_image"
        dress = pred["labels"] == 3
        event["best_correct_mask_iou"] = float(max(masks_iou[dress, k], default=0.))
        event["correct_class_box75_mask_under75"] = bool(np.any(
            dress & (boxes_iou[:, k] >= .75) & (masks_iou[:, k] >= .5) & (masks_iou[:, k] < .75)))
    return compact, diagnoses


def match_masks(old_masks, new_masks):
    """Greedy one-to-one links at mask IoU>=0.5, with a stable tie break."""
    from module3_class_regression import _mask_overlaps

    pair = _mask_overlaps(old_masks, new_masks)
    candidates = sorted(((-pair[i, j], int(i), int(j)) for i, j in zip(*np.where(pair >= .5))))
    used_old, matches = set(), {}
    for _, i, j in candidates:
        if i not in used_old and j not in matches:
            used_old.add(i)
            matches[j] = i
    return matches


def attribution(row, old, new, old_diag, new_diag, compact, probabilities=None):
    from multimodal_ecommerce.dress_repair import classification_targets

    base = {e["target"]: e for e in old_diag["targets"]}
    new_events = {e["target"]: e for e in new_diag["targets"]}
    restored, lost = [], []
    for k, prior in base.items():
        after = new_events[k]
        had = "correct_candidate_present" in prior["reasons"]
        has = "correct_candidate_present" in after["reasons"]
        if has and not had:
            reason = ("whole_wrong_class_recovered" if "whole_wrong_without_correct" in prior["reasons"]
                      else "whole_candidate_recovered")
            restored.append(dict(target=k, reason=reason, leaf=prior["leaf_category_id"],
                                 extent_proxy=prior["extent_proxy"]))
        elif had and not has:
            lost.append(dict(target=k, leaf=prior["leaf_category_id"], extent_proxy=prior["extent_proxy"]))
    old_label, new_label = old["labels"], new["labels"]
    fixed_geometry = old is new or old["masks"] is new["masks"]
    links = {j: j for j in range(len(new_label))} if fixed_geometry else match_masks(old["masks"], new["masks"])
    g = np.asarray(compact["gt_labels"])
    ious = np.asarray(compact["mask_ious"]).reshape(len(new_label), len(g))
    for event in restored:
        k = event["target"]
        good = [int(j) for j in np.flatnonzero((new_label == 3) & (ious[:, k] >= .5))]
        old_wrong = set(base[k].get("wrong_class_instances", ()))
        relabeled = [j for j in good if links.get(j) in old_wrong]
        event["matched_original_whole_mask"] = bool(relabeled)
        event["matching_basis"] = "one_to_one_mask_iou_at_least_0.5"
        event["new_instance"] = max(relabeled or good, key=lambda j: ious[j, k])
        event["linked_baseline_instance"] = links.get(event["new_instance"])
        event["baseline_whole_wrong_instances"] = sorted(old_wrong)
    matched = classification_targets(g, ious)
    edits = []
    counted_targets = set()
    for j in np.argsort(-new["scores"], kind="stable"):
        if new_label[j] != 3:
            continue
        i = links.get(j)
        previous = None if i is None else int(old_label[i])
        if previous == 3:
            continue
        if matched[j] == 3:
            k = max(np.flatnonzero(g == 3), key=lambda k: ious[j, k])
            outcome = "correct_dress" if k not in counted_targets else "redundant_dress"
            counted_targets.add(k)
        else:
            k = None
            outcome = "incorrect_or_ambiguous_dress"
        edits.append(dict(image_id=row["image_id"], instance=int(j), baseline_instance=i,
                          original_class=previous, new_class=3, outcome=outcome,
                          target=int(k) if k is not None else None,
                          probability=float(probabilities[j]) if probabilities is not None else None,
                          matched_class=int(matched[j]),
                          best_mask_iou=float(max(ious[j], default=0.))))
    return dict(image_id=row["image_id"], restored=restored, lost=lost, edits=edits)


def summarize(diagnoses, comparisons):
    counts = Counter()
    length = defaultdict(Counter)
    leaf = defaultdict(Counter)
    for diag in diagnoses:
        counts.update(diag["counts"])
        counts["gt"] += len(diag["targets"])
        counts["reverse_geometric"] += len(diag["reverse_candidates"])
        for event in diag["targets"]:
            for group in (length[event["extent_proxy"]], leaf[str(event["leaf_category_id"])]):
                group.update(event["reasons"])
                group["gt"] += 1
            counts["correct_class_box75_mask_under75"] += event["correct_class_box75_mask_under75"]
    for record in comparisons:
        counts.update(e["reason"] for e in record["restored"])
        counts["linked_original_wrong_mask_recovered"] += sum(
            e["matched_original_whole_mask"] for e in record["restored"]
        )
        counts["lost_targets"] += len(record["lost"])
        counts.update(e["outcome"] for e in record["edits"])
    return dict(counts=dict(counts), image_extent_proxy=dict(length), by_leaf=dict(leaf))


def selection_gate(base, candidate, base_diag, candidate_diag, config):
    # All deltas are expressed as fractions, and comparisons use unrounded output.
    eps = 1e-12
    delta = {c: {m: candidate["per_class"][c][m] - base["per_class"][c][m]
                 for m in ("ap", "ap50", "ap75")} for c in ("1", "2", "3")}
    old, new = base_diag["counts"], candidate_diag["counts"]
    checks = {
        "dress_ap": delta["3"]["ap"] >= config["min_dress_gain"] - eps,
        "dress_ap50": delta["3"]["ap50"] >= config["min_dress_gain"] - eps,
        "dress_ap75": delta["3"]["ap75"] >= -eps,
        "protected_ap50": all(delta[c]["ap50"] >= -eps for c in ("1", "2")),
        "protected_ap_and_ap75": all(delta[c][m] >= -config["max_protected_ap_drop"] - eps
                                     for c in ("1", "2") for m in ("ap", "ap75")),
        "fewer_unresolved_whole_wrong_targets": new.get("whole_wrong_without_correct", 0)
        < old.get("whole_wrong_without_correct", 0),
        "more_correct_repairs_than_false_changes": (
            new.get("whole_wrong_class_recovered", 0) + new.get("whole_candidate_recovered", 0)
            > new.get("incorrect_or_ambiguous_dress", 0) + new.get("redundant_dress", 0)),
    }
    return dict(passed=all(checks.values()), deltas=delta, checks=checks)


def ground_truth(row):
    return gt_arrays(mapped_row(row))
