"""Apply the frozen supplemental tiers to image-only hard verifier predictions."""

import time
from pathlib import Path
from threading import local

from multimodal_ecommerce.dress_supplement_tiers import partition_supplements
from multimodal_ecommerce.module3_hard_runtime import HardVerifierPredictor
from multimodal_ecommerce.module3_tier_release import CURRENT_TIERS, load_tier_release


class TieredSupplementPredictor:
    def __init__(self, path=CURRENT_TIERS):
        self.release = load_tier_release(path)
        self.predictor = HardVerifierPredictor(Path(self.release["baseline_release"]))
        self._last = local()

    @property
    def last_supplemental(self):
        return getattr(self._last, "supplemental", None)

    def predict(self, path):
        self._last.supplemental = None
        start = time.perf_counter()
        prediction, record = self.predictor.predict(path)
        decisions = record["hard_verifier"]["decisions"]
        probabilities = {
            row["native_index"]: row["probability"]
            for row in decisions
            if row["action"] == "added"
        }
        partition_start = time.perf_counter()
        formal, supplemental, audit = partition_supplements(
            prediction, probabilities, self.release["policy"]
        )
        self._last.supplemental = supplemental
        record = dict(record)
        record["supplement_tiers"] = dict(
            selected_candidate=self.release["selected_candidate"],
            policy=self.release["policy"],
            decisions=audit,
            seconds=time.perf_counter() - partition_start,
        )
        record["wall_seconds"] = time.perf_counter() - start
        return formal, record

    def close(self):
        self._last.supplemental = None
        self.predictor.close()
