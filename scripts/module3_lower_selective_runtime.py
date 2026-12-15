"""Image-only experiment after the complete adopted U2 result, with R0 fallback."""

from pathlib import Path
import threading

import numpy as np

from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.lower_gain_selector import predict
from multimodal_ecommerce.lower_selective_refinement import (
    apply_lower,
    boundary_mask,
    pair_features,
)
from multimodal_ecommerce.module3_upper_lower_release import CurrentUpperLowerPredictor
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.upper_lower_refinement import NativeUpperLowerRefiner


class LowerSelectivePredictor:
    def __init__(
        self, root="artifacts/module3_lower_selective_refinement_v1", *, base=None
    ):
        self.root = Path(root)
        self.protocol = read(self.root / "protocol.json")
        self.execution = read(self.root / "execution.json")
        self.frozen = read(self.root / "frozen_candidate.json")
        self.frozen_sha256 = sha256_file(self.root / "frozen_candidate.json")
        if self.frozen["execution_id"] != digest(self.execution):
            raise ValueError("Frozen candidate identity changed")
        self.checkpoint = self.root / "models/gain_42.pt"
        self.base = base or CurrentUpperLowerPredictor(
            Path(self.protocol["config"]["baseline_release"])
        )
        self._lock = threading.Lock()
        self.last_baseline = None
        self.last_decisions = None

    @property
    def last_supplemental(self):
        return self.base.last_supplemental

    def _verify(self):
        if sha256_file(self.root / "frozen_candidate.json") != self.frozen_sha256:
            raise ValueError("Frozen selection changed during prediction")
        for filename, checksum in {
            **self.protocol["files"],
            **self.execution["files"],
        }.items():
            if sha256_file(Path(filename)) != checksum:
                raise ValueError("Frozen dependency changed")
        if (
            self.frozen["variant"] == "B2"
            and sha256_file(self.checkpoint) != self.frozen["model_sha256"]
        ):
            raise ValueError("Gain weights changed")

    def predict(self, image_path):
        with self._lock:
            self._verify()
            baseline, parent = self.base.predict(image_path)
            labels = np.asarray(baseline["labels"])
            ids = np.flatnonzero(labels == 2)
            snapshot = self.base.predictor.last_features
            positions = {int(i): j for j, i in enumerate(snapshot["ids"])}
            if any(int(i) not in positions for i in ids):
                raise ValueError("Missing image-derived lower features")
            x0 = snapshot["x"][[positions[int(i)] for i in ids]]
            native = NativeUpperLowerRefiner(
                read(self.protocol["config"]["native_refiner_config"])
            )
            try:
                lower = {
                    k: (
                        v[ids]
                        if isinstance(v, np.ndarray)
                        and v.ndim
                        and len(v) == len(labels)
                        else v
                    )
                    for k, v in baseline.items()
                }
                refined, receipt = native.predict(image_path, lower)
            finally:
                # Avoid carrying extra HQ weights through the next heavy C forward.
                native.close()
            masks = []
            infos = []
            for a, b in zip(baseline["masks"][ids], refined["masks"], strict=True):
                m, info = boundary_mask(a, b)
                masks.append(m)
                infos.append(info)
            masks = np.asarray(masks, bool).reshape(
                len(ids), *baseline["masks"].shape[1:]
            )
            x = np.concatenate(
                (x0, pair_features(baseline["masks"][ids], masks)), axis=1
            )
            probability = (
                predict(self.checkpoint, x)
                if self.frozen["variant"] == "B2"
                else np.ones(len(ids), np.float32)
            )
            changed = np.asarray([v["changed_pixels"] > 0 for v in infos], bool)
            accept = (
                changed
                if self.frozen["variant"] == "B1"
                else changed & (probability >= self.frozen["threshold"])
            )
            output = apply_lower(baseline, ids, masks, accept)
            self.last_baseline = baseline
            self.last_decisions = dict(
                ids=ids.tolist(),
                accept=accept.tolist(),
                probability=probability.tolist(),
                band=infos,
                GT_used_for_decisions=False,
            )
            self._verify()
            return output, dict(
                experiment_only=True,
                default_mainline_changed=False,
                selected_candidate=self.frozen["variant"],
                threshold=self.frozen["threshold"],
                execution_id=digest(self.execution),
                parent=parent,
                native_refinement=receipt,
                decisions=self.last_decisions,
                upper_and_dress_protected=True,
                scores_boxes_labels_order_unchanged=True,
                prediction_GT_used=False,
            )

    def close(self):
        self.base.close()
