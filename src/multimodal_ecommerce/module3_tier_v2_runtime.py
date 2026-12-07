"""Image-only conditional multiview review over the frozen hard-verifier output."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from threading import Lock, local
import time
from typing import Any

import numpy as np
from PIL import Image

from multimodal_ecommerce.dress_hard_verifier import intersections, relations
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.dress_supplement_tiers_v2 import (
    needs_review,
    partition_reviewed,
    validate_review_policy,
)
from multimodal_ecommerce.dress_tier_views_v2 import FrozenMultiviewEncoder
from multimodal_ecommerce.module3_hard_release import CURRENT_HARD
from multimodal_ecommerce.module3_hard_runtime import HardVerifierPredictor
from multimodal_ecommerce.segmentation import sha256_file


class TierV2Scorer:
    """Rescore fixed regions using the two existing frozen visual towers."""

    def __init__(self, config, fusion_model, fg_model, hard_model):
        self.config = dict(config)
        self.fusion_model = fusion_model
        self.fg_model = fg_model
        self.hard_model = hard_model
        self.encoders = None
        self.last_record = {}

    def attach_encoders(self, encoders: Mapping[str, Any]) -> None:
        """Reuse an image runtime's already loaded frozen vision towers.

        Args:
            encoders: The existing OpenCLIP and FG-CLIP2 crop encoders.
        """
        if set(encoders) != {"openclip", "fgclip2"}:
            raise ValueError("Conditional review requires both frozen visual encoders")
        self.encoders = {
            name: FrozenMultiviewEncoder.from_encoder(encoder)
            for name, encoder in encoders.items()
        }

    def _load_encoders(self):
        if self.encoders is None:
            self.encoders = {
                "openclip": FrozenMultiviewEncoder(
                    self.config["visual_checkpoint"],
                    batch_size=16,
                    threads=2,
                    backend=self.config.get("visual_backend", "laion_openclip"),
                ),
                "fgclip2": FrozenMultiviewEncoder(
                    self.config["second_visual_checkpoint"],
                    batch_size=16,
                    threads=2,
                    backend=self.config.get("second_visual_backend", "fgclip2_native"),
                ),
            }

    def score_views(
        self,
        image_path: str | Path,
        current: dict[str, np.ndarray],
        ids: np.ndarray,
        geometry: np.ndarray,
        include_v0: bool = False,
    ) -> np.ndarray:
        """Score new crop views while retaining original geometry and mask relations.

        Args:
            image_path: Original input image path, with no annotation information.
            current: Current hard-verifier prediction, including native instances.
            ids: Unique native indices selected for conditional review.
            geometry: Original 36-dimensional features for all native instances.
            include_v0: Include an exact legacy-view score before V1 and V2.

        Returns:
            One row per requested index, ordered V1/V2 or V0/V1/V2.
        """
        started = time.perf_counter()
        views = ("v0", "v1", "v2") if include_v0 else ("v1", "v2")
        ids = np.asarray(ids)
        native_count = int(np.count_nonzero(~current["is_supplement"]))
        geometry = np.asarray(geometry, dtype=np.float32)
        if (
            ids.ndim != 1
            or not np.issubdtype(ids.dtype, np.integer)
            or len(set(ids.tolist())) != len(ids)
            or np.any(ids < 0)
            or np.any(ids >= native_count)
            or geometry.shape != (native_count, 36)
            or not np.isfinite(geometry).all()
        ):
            raise ValueError("Review indices and original geometry do not align")
        self.last_record = dict(
            instances=len(ids),
            views=list(views),
            visual_view_calls=0,
            visual_crop_inputs=0,
            detector_calls=0,
            segmenter_calls=0,
        )
        if not len(ids):
            self.last_record["seconds"] = time.perf_counter() - started
            return np.empty((0, len(views)), dtype=np.float64)
        self._load_encoders()
        masks = current["masks"][:native_count]
        labels = current["labels"][:native_count]
        areas, overlap = intersections(masks)
        relation = relations(labels, masks, ids, areas, overlap)
        result = []
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            if masks.shape[1:] != (image.height, image.width):
                raise ValueError(
                    "Conditional review masks differ from the original image"
                )
            for view in views:
                features = {
                    name: encoder.encode_view(
                        image, masks[ids], current["boxes"][ids], view
                    )
                    for name, encoder in self.encoders.items()
                }
                first = np.concatenate((geometry[ids], features["openclip"]), axis=1)
                probabilities = np.column_stack(
                    (
                        self.fusion_model.predict_proba(first),
                        self.fg_model.predict_proba(features["fgclip2"]),
                    )
                )
                values = np.column_stack(
                    (
                        geometry[ids],
                        features["openclip"],
                        features["fgclip2"],
                        probabilities,
                    )
                ).astype(np.float32)
                scores = self.hard_model.predict_proba(
                    np.concatenate((values, relation), axis=1)
                )
                result.append(scores)
                self.last_record["visual_view_calls"] += len(self.encoders)
                self.last_record["visual_crop_inputs"] += (
                    2 * len(ids) * len(self.encoders)
                )
        output = np.column_stack(result)
        if output.shape != (len(ids), len(views)) or not np.isfinite(output).all():
            raise ValueError("Conditional view scores have invalid shape or values")
        self.last_record.update(
            seconds=time.perf_counter() - started,
            encoders={
                name: {view: encoder.view_identity(view) for view in views}
                for name, encoder in self.encoders.items()
            },
        )
        return output

    def close(self) -> None:
        """Release references to owned or borrowed frozen visual towers."""
        self.encoders = None


class TierV2Predictor:
    """Run the optional experimental branch using only the original image path."""

    def __init__(self, path):
        self.release = read(path)
        self.policy = validate_review_policy(self.release["policy"])
        baseline = Path(self.release.get("baseline_release", str(CURRENT_HARD)))
        if baseline.resolve() != CURRENT_HARD.resolve():
            raise ValueError("V2 review requires the adopted hard-verifier baseline")
        for filename, expected in self.release.get("evidence", {}).items():
            if sha256_file(Path(filename)) != expected:
                raise ValueError("Conditional review evidence changed: " + filename)
        self.parent = HardVerifierPredictor(baseline)
        self.infer = self.parent.predictor.infer
        self.scorer = TierV2Scorer(
            self.infer.guard.config,
            self.infer.fusion_model,
            self.infer.fg_model,
            self.parent.verifier,
        )
        self.scorer.attach_encoders(self.infer.encoders)
        self._combine = self.infer.combine
        self._pending = None
        self._lock = Lock()
        self._last = local()
        self._closed = False

        def observe(base, raw, geometry, ids, visual, context, *args):
            probabilities = np.empty((0, 2), dtype=np.float64)
            if len(ids):
                probabilities = np.column_stack(
                    (
                        self.infer.fusion_model.predict_proba(
                            np.column_stack((geometry[ids], visual))
                        ),
                        self.infer.fg_model.predict_proba(context),
                    )
                )
            self._pending = ids, geometry, probabilities
            return self._combine(base, raw, geometry, ids, visual, context, *args)

        self.infer.combine = observe

    @property
    def last_supplemental(self):
        """Return this thread's latest low-confidence output."""
        return getattr(self._last, "supplemental", None)

    def predict(self, image_path: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Predict an image and review selected hard supplements conditionally.

        Args:
            image_path: Original input image, without GT or dataset metadata.

        Returns:
            Formal predictions and an auditable image-only runtime receipt.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("Conditional review predictor is closed")
            self._last.supplemental = None
            started = time.perf_counter()
            try:
                prediction, record = self.parent.predict(image_path)
                if self._pending is None:
                    raise ValueError(
                        "Current prediction omitted its original crop evidence"
                    )
                ids, geometry, original_visual = self._pending
            finally:
                self._pending = None
            positions = {int(idx): position for position, idx in enumerate(ids)}
            rows = np.flatnonzero(prediction["source"] == "hard_verifier")
            sources = prediction["linked_baseline_indices"][rows].astype(np.int64)
            original = {
                int(value["native_index"]): float(value["probability"])
                for value in record["hard_verifier"]["decisions"]
                if value["action"] == "added"
            }
            visual = np.asarray(
                [original_visual[positions[int(idx)]] for idx in sources]
            ).reshape(-1, 2)
            probabilities = np.asarray([original[int(idx)] for idx in sources])
            thresholds = np.asarray(
                [self.infer.fusion_model.threshold, self.infer.fg_model.threshold]
            )
            review = needs_review(probabilities, visual, thresholds)
            requested = sources[review]
            support = {
                int(idx): bool(value)
                for idx, value in zip(
                    sources, (visual >= thresholds).any(axis=1), strict=True
                )
            }
            evidence = {}
            failure = None
            if len(requested):
                try:
                    scores = self.scorer.score_views(
                        image_path, prediction, requested, geometry
                    )
                    evidence = {
                        int(idx): [original[int(idx)], *values.tolist()]
                        for idx, values in zip(requested, scores, strict=True)
                    }
                except (ValueError, RuntimeError, OSError) as error:
                    failure = f"{type(error).__name__}: {error}"
                    evidence = {int(idx): {"error": failure} for idx in requested}
            formal, supplemental, audit = partition_reviewed(
                prediction, original, support, evidence, self.policy
            )
            self._last.supplemental = supplemental
            result_record = dict(record)
            result_record["supplement_tiers_v2"] = dict(
                policy=self.policy,
                requested=int(review.sum()),
                decisions=audit,
                view_calls=dict(self.scorer.last_record) if len(requested) else {},
                review_failure=failure,
                gt_used=False,
            )
            result_record["wall_seconds"] = time.perf_counter() - started
            return formal, result_record

    def close(self) -> None:
        """Restore the parent callback and release the experimental resources."""
        with self._lock:
            if not self._closed:
                self.infer.combine = self._combine
                self.scorer.close()
                self.parent.close()
                self._last.supplemental = None
                self._closed = True
