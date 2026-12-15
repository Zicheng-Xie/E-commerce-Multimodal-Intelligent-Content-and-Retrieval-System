"""Experimental image-only wrapper: rescore upper/lower after complete C output."""

from pathlib import Path
import threading

import numpy as np

from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.module3_joint_release import CurrentJointPredictor
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.upper_lower_quality import array_hash, predict, rescore


class UpperLowerPredictor:
    def __init__(self, root="artifacts/module3_upper_lower_v1", *, base=None):
        self.root = Path(root)
        self.protocol = read(self.root / "protocol.json")
        self.frozen = read(self.root / "frozen_candidate.json")
        if self.frozen["protocol_id"] != digest(self.protocol):
            raise ValueError("Frozen experiment identity changed")
        self.base = base or CurrentJointPredictor(
            Path(self.protocol["config"]["baseline_release"])
        )
        self._lock = threading.Lock()
        self.last_features = None
        self.last_baseline = None

    @property
    def last_supplemental(self):
        return self.base.last_supplemental

    def _verify(self):
        for filename, checksum in {
            **self.protocol["sources"],
            **self.frozen["models"],
        }.items():
            if sha256_file(Path(filename)) != checksum:
                raise ValueError("Experimental source/model changed: " + filename)

    def predict(self, image_path):
        with self._lock:
            self._verify()
            original = self.base.predictor._capture
            observed = {}

            def capture(*args, **kwargs):
                pool, receipt = original(*args, **kwargs)
                chosen = np.asarray(pool["branches"]) == "G0"
                observed.update(
                    ids=np.asarray(pool["ids"])[chosen].copy(),
                    x=np.asarray(pool["x"])[chosen].copy(),
                )
                return pool, receipt

            self.base.predictor._capture = capture
            try:
                baseline, receipt = self.base.predict(image_path)
            finally:
                self.base.predictor._capture = original
            labels = np.asarray(baseline["labels"])
            ids = observed["ids"]
            chosen = np.isin(labels[ids], [1, 2])
            ids, x = ids[chosen], observed["x"][chosen]
            if not np.array_equal(ids, np.flatnonzero(np.isin(labels, [1, 2]))):
                raise ValueError("Real G0 does not cover all upper/lower instances")
            q = np.empty(len(ids), np.float32)
            for cat in (1, 2):
                part = labels[ids] == cat
                path = (
                    self.root / "models" / f"{self.frozen['variant']}_42_class{cat}.pt"
                )
                q[part] = predict(path, x[part])[:, 0]
            result = rescore(baseline, ids, q, self.frozen["alphas"])
            self.last_features = dict(ids=ids.copy(), x=x.copy())
            self.last_baseline = baseline
            self._verify()
            return result, dict(
                receipt,
                upper_lower=dict(
                    experiment_only=True,
                    variant=self.frozen["variant"],
                    alphas=self.frozen["alphas"],
                    protocol_id=digest(self.protocol),
                    dress_scores_sha256=array_hash(
                        np.asarray(result["scores"])[labels == 3]
                    ),
                    prediction_gt_used=False,
                    new_foundation_model_calls=0,
                    feature_source="observed_real_C_G0",
                    base_model_calls=receipt["actual_model_calls"],
                ),
            )

    def close(self):
        self.base.close()
