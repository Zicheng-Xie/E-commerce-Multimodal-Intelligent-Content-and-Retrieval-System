"""Exact project AP with per-image masks released after overlap computation."""

import numpy as np


class InstanceAccumulator:
    """Retain only score/label arrays and pairwise IoUs, never image masks."""

    def __init__(self):
        self.images = []

    def update(self, row):
        gt = np.asarray(row["gt_labels"], dtype=int)
        labels = np.asarray(row["labels"], dtype=int)
        scores = np.asarray(row["scores"], dtype=float)
        if (
            len(labels) != len(scores)
            or len(labels) != len(row["masks"])
            or len(gt) != len(row["gt_masks"])
        ):
            raise ValueError("Instance array lengths differ")
        overlaps = np.zeros((len(labels), len(gt)), dtype=float)
        for j, predicted in enumerate(row["masks"]):
            predicted = np.asarray(predicted, dtype=bool)
            for k, target in enumerate(row["gt_masks"]):
                target = np.asarray(target, dtype=bool)
                if predicted.shape != target.shape:
                    raise ValueError("Mask shape mismatch")
                union = np.logical_or(predicted, target).sum()
                overlaps[j, k] = (
                    np.logical_and(predicted, target).sum() / union if union else 0
                )
        self.images.append(
            dict(
                gt_labels=gt.copy(),
                labels=labels.copy(),
                scores=scores.copy(),
                overlaps=overlaps,
            )
        )

    def compute(self, thresholds=None):
        thresholds = (
            np.linspace(0.5, 0.95, 10) if thresholds is None else list(thresholds)
        )
        classes = sorted(
            {
                int(c)
                for r in self.images
                for c in list(r["gt_labels"]) + list(r["labels"])
            }
        )
        results = {}
        for c in classes:
            count = sum(int((r["gt_labels"] == c).sum()) for r in self.images)
            if not count:
                results[str(c)] = None
                continue
            predictions = sorted(
                [
                    (float(score), i, j)
                    for i, r in enumerate(self.images)
                    for j, (label, score) in enumerate(zip(r["labels"], r["scores"]))
                    if label == c
                ],
                key=lambda v: -v[0],
            )
            aps = []
            for threshold in thresholds:
                used = set()
                tp = []
                for _, i, j in predictions:
                    r = self.images[i]
                    candidates = [
                        k
                        for k, label in enumerate(r["gt_labels"])
                        if label == c and (i, k) not in used
                    ]
                    best = (
                        max(candidates, key=lambda k: r["overlaps"][j, k])
                        if candidates
                        else None
                    )
                    matched = best is not None and r["overlaps"][j, best] >= threshold
                    tp.append(int(matched))
                    if matched:
                        used.add((i, best))
                cumulative = np.cumsum(tp)
                recall = cumulative / count
                precision = cumulative / np.arange(1, len(tp) + 1)
                aps.append(
                    float(
                        np.mean(
                            [
                                max(precision[recall >= r], default=0)
                                for r in np.linspace(0, 1, 101)
                            ]
                        )
                    )
                )
            results[str(c)] = dict(
                ap=float(np.mean(aps)), ap50=aps[0], ground_truth=count
            )
        valid = [v for v in results.values() if v is not None]
        return dict(
            mask_map=float(np.mean([v["ap"] for v in valid])) if valid else None,
            mask_ap50=float(np.mean([v["ap50"] for v in valid])) if valid else None,
            per_class=results,
            protocol="greedy_class_aware_101_point_no_crowd_no_area_ranges",
        )
