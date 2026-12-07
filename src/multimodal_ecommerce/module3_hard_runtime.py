"""Run the frozen append-only dress verifier on top of conditional HQ-SAM."""

from pathlib import Path
from threading import Lock
import time
from types import SimpleNamespace

import numpy as np

from multimodal_ecommerce.dress_guard_model import CONTAINMENT
from multimodal_ecommerce.dress_hard_verifier import choose, intersections, relations
from multimodal_ecommerce.dress_protected_study import supplement_scores
from multimodal_ecommerce.dress_visual_verifier import Verifier
from multimodal_ecommerce.module3_conditional_release import load_conditional_release
from multimodal_ecommerce.module3_conditional_runtime import ConditionalGuardPredictor
from multimodal_ecommerce.module3_hard_release import CURRENT_HARD, load_hard_release


def append_verified(current, ids, features, raw_scores, verifier, cutoff, dedup_iou):
    if not len(ids):
        return current, {}

    native_count = np.count_nonzero(~current["is_supplement"])
    native_masks = current["masks"][:native_count]
    labels = current["labels"][:native_count]
    areas, overlap = intersections(native_masks)
    union = areas[:, None] + areas[None, :] - overlap
    dedup = ((overlap / np.maximum(1, areas[:, None]) >= CONTAINMENT)
             | (overlap / np.maximum(1, union) >= dedup_iou))
    relation = relations(labels, native_masks, ids, areas, overlap)
    values = verifier.predict_proba(np.concatenate((features, relation), axis=1))
    old_links = tuple(int(i) for i in current["linked_baseline_indices"][native_count:])
    pool = SimpleNamespace(ids=ids, labels=labels, supplement_scores=raw_scores, dedup=dedup,
                           old_links=old_links, old_scores=tuple(current["scores"][native_count:]))
    selected, trace = choose(pool, values, cutoff, None)
    additions = selected[len(old_links):]
    if not additions:
        return current, trace

    links, scores = zip(*additions, strict=True)
    links = np.asarray(links, dtype=np.int64)
    new_rows = dict(labels=np.full(len(links), 3), scores=scores, boxes=current["boxes"][links],
                    masks=current["masks"][links], is_supplement=np.ones(len(links), dtype=bool),
                    source=np.full(len(links), "hard_verifier"), source_indices=links,
                    linked_baseline_indices=links, region_indices=current["region_indices"][links])
    output = {key: np.concatenate((current[key], np.asarray(rows, dtype=current[key].dtype)))
              for key, rows in new_rows.items()}
    return dict(current, **output), trace


class HardVerifierPredictor:
    def __init__(self, path=CURRENT_HARD):
        self.release = load_hard_release(path)
        parent, _, _ = load_conditional_release(Path(self.release["baseline_release"]))
        self.verifier = Verifier.load(Path(self.release["checkpoint"]))
        self.predictor = ConditionalGuardPredictor(Path(parent["baseline_release"]))
        infer = self.predictor.infer
        combine = infer.combine
        self.dedup_iou = infer.guard.config["dress_dedup_iou"]
        self.cutoff = self.release["rule"]["policy"]["add"]
        self._lock = Lock()
        self._pending = None

        def capture(base, raw, geometry, ids, visual, context, *args):
            features = None
            if len(ids):
                fused = np.concatenate((geometry[ids], visual), axis=1)
                probabilities = np.column_stack((infer.fusion_model.predict_proba(fused),
                                                 infer.fg_model.predict_proba(context)))
                features = np.column_stack((geometry[ids], visual, context, probabilities)).astype(np.float32)
            self._pending = ids, features, supplement_scores(raw, geometry, ids, infer.dress)
            return combine(base, raw, geometry, ids, visual, context, *args)

        infer.combine = capture

    def predict(self, path):
        with self._lock:
            start = time.perf_counter()
            try:
                base, record = self.predictor.predict(path)
                ids, features, scores = self._pending
                result, trace = append_verified(base, ids, features, scores, self.verifier, self.cutoff, self.dedup_iou)
            finally:
                self._pending = None
            record["hard_verifier"] = dict(
                arm=self.release["selected_candidate"], cutoff=self.cutoff,
                added=len(result["labels"]) - len(base["labels"]),
                decisions=[dict(native_index=idx, action=action, probability=probability)
                           for idx, (action, probability) in trace.items()],
            )
            record["wall_seconds"] = time.perf_counter() - start
            return result, record

    def close(self):
        with self._lock:
            self.predictor.close()
