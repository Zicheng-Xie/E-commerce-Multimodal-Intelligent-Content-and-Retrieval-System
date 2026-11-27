"""Post-hoc top-level diagnostics. Coverage counts are deliberately not AP."""

from collections import Counter
import numpy as np

GT_REASONS = ("box_not_covered", "class_confusion", "mask_below_threshold", "covered")


def require_end_to_end(protocol):
    identity = protocol.get("identity", {})
    if any(
        protocol.get(k) or identity.get(k)
        for k in ["gt_boxes_used", "gt_classes_used", "not_end_to_end"]
    ):
        raise ValueError("GT-assisted diagnostic cannot enter end-to-end evaluation")
    if protocol.get("purpose", "end_to_end") != "end_to_end":
        raise ValueError("Diagnostic protocol is not end-to-end")


def classify_stages(gt_labels, labels, scores, box_ious, mask_ious, threshold=0.5):
    """GT coverage is independent per object; prediction matches are one-to-one.

    A good same-class mask is required to come from a same-class covering box.
    Unmatched predictions are called duplicates only if their same-class target
    was already consumed by a higher score. Low-overlap extras are not asserted
    to be background errors.
    """
    gt, pred = np.asarray(gt_labels, int), np.asarray(labels, int)
    scores = np.asarray(scores, float)
    b, m = np.asarray(box_ious, float), np.asarray(mask_ious, float)
    if (
        b.shape != (len(pred), len(gt))
        or m.shape != b.shape
        or len(scores) != len(pred)
    ):
        raise ValueError("Diagnostic shape mismatch")
    if not all(np.isfinite(a).all() for a in [scores, b, m]):
        raise ValueError("Nonfinite diagnostic arrays")
    if any(int(c) not in [1, 2, 3] for c in [*gt, *pred]):
        raise ValueError("Invalid top-level category")
    targets = []
    for k, category in enumerate(gt):
        covering = np.flatnonzero(b[:, k] >= threshold)
        same = covering[pred[covering] == category]
        if not len(covering):
            reason = "box_not_covered"
        elif not len(same):
            reason = "class_confusion"
        elif m[same, k].max() < threshold:
            reason = "mask_below_threshold"
        else:
            reason = "covered"
        best = int(same[np.argmax(m[same, k])]) if len(same) else None
        targets.append(
            dict(
                target=k,
                category_id=int(category),
                reason=reason,
                max_box_iou=float(b[:, k].max()) if len(pred) else 0.0,
                best_same_class_prediction=best,
                max_same_covering_mask_iou=(
                    float(m[same, k].max()) if len(same) else 0.0
                ),
            )
        )
    used = set()
    predictions = []
    for j in np.argsort(-scores, kind="stable"):
        same = [k for k in range(len(gt)) if gt[k] == pred[j] and m[j, k] >= threshold]
        available = [k for k in same if k not in used]
        if available:
            k = max(available, key=lambda k: m[j, k])
            used.add(k)
            reason = "matched"
        elif same:
            k = max(same, key=lambda k: m[j, k])
            reason = "duplicate"
        else:
            wrong = [
                k for k in range(len(gt)) if gt[k] != pred[j] and m[j, k] >= threshold
            ]
            k = max(wrong, key=lambda k: m[j, k]) if wrong else None
            reason = "wrong_class_overlap" if wrong else "other_unmatched"
        predictions.append(
            dict(prediction=int(j), category_id=int(pred[j]), target=k, reason=reason)
        )
    return dict(
        targets=targets,
        predictions=predictions,
        gt_counts=dict(Counter(r["reason"] for r in targets)),
        prediction_counts=dict(Counter(r["reason"] for r in predictions)),
        gt_coverage_is_not_one_to_one_ap=True,
        threshold=threshold,
    )
