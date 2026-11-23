"""Score-ordered class-agnostic matching for diagnostic confusion counts."""

import numpy as np


class InstanceConfusion:
    """Rows=GT classes, columns=predicted classes; 0 means unmatched/background."""

    def __init__(self, classes=13, iou_threshold=0.5):
        self.classes = classes
        self.iou_threshold = iou_threshold
        self.matrix = np.zeros((classes + 1, classes + 1), dtype=np.int64)

    def update(self, gt_labels, labels, scores, overlaps):
        gt = np.asarray(gt_labels, dtype=int)
        pred = np.asarray(labels, dtype=int)
        scores = np.asarray(scores, dtype=float)
        overlaps = np.asarray(overlaps, dtype=float)
        if overlaps.shape != (len(pred), len(gt)) or len(scores) != len(pred):
            raise ValueError("Confusion shape mismatch")
        if any(c < 1 or c > self.classes for c in list(gt) + list(pred)):
            raise ValueError("Category outside declared range")
        used = set()
        events = []
        for j in np.argsort(-scores, kind="stable"):
            candidates = [k for k in range(len(gt)) if k not in used]
            best = max(candidates, key=lambda k: overlaps[j, k]) if candidates else None
            if best is not None and overlaps[j, best] >= self.iou_threshold:
                used.add(best)
                self.matrix[gt[best], pred[j]] += 1
                events.append(
                    dict(
                        prediction=int(j),
                        target=int(best),
                        reason="correct" if gt[best] == pred[j] else "wrong_class",
                    )
                )
            else:
                self.matrix[0, pred[j]] += 1
                events.append(
                    dict(prediction=int(j), target=None, reason="extra_prediction")
                )
        for k in range(len(gt)):
            if k not in used:
                self.matrix[gt[k], 0] += 1
                events.append(dict(prediction=None, target=k, reason="missed"))
        return events

    def compute(self):
        per_class = {}
        for c in range(1, self.classes + 1):
            tp = int(self.matrix[c, c])
            gt = int(self.matrix[c, :].sum())
            pred = int(self.matrix[:, c].sum())
            per_class[str(c)] = dict(
                true_positive=tp,
                ground_truth=gt,
                predictions=pred,
                precision=tp / pred if pred else None,
                recall=tp / gt if gt else None,
            )
        return dict(
            matrix=self.matrix.tolist(),
            axes="rows=ground_truth; columns=prediction; index0=unmatched",
            iou_threshold=self.iou_threshold,
            matching="class_agnostic_score_descending_greedy_one_to_one",
            per_class=per_class,
            wrong_class=int(self.matrix[1:, 1:].sum() - np.trace(self.matrix[1:, 1:])),
            missed=int(self.matrix[1:, 0].sum()),
            extra_predictions=int(self.matrix[0, 1:].sum()),
            note="Diagnostic counts at saved score threshold; separate from class-aware AP",
        )
