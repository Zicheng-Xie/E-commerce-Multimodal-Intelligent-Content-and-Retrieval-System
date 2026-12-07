"""Explicit image-only V3 review with sequential local model ownership."""

from __future__ import annotations

import gc
from pathlib import Path
from threading import Lock, local
import time
from typing import Any

import numpy as np

from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.dress_protected_study import supplement_scores
from multimodal_ecommerce.module3_hard_release import CURRENT_HARD, load_hard_release
from multimodal_ecommerce.module3_hard_runtime import HardVerifierPredictor
from multimodal_ecommerce.semantic_tier_adapter import TipCacheAdapter
from multimodal_ecommerce.semantic_tier_encoder import GROUPS, SemanticEncoder
from multimodal_ecommerce.semantic_tier_policy import partition
from multimodal_ecommerce.semantic_tier_teacher import MODELS, Teacher, TeacherError
from multimodal_ecommerce.ollama_client import OllamaError
from multimodal_ecommerce.segmentation import sha256_file


def _policy(value):
    required = {"head", "alpha", "beta", "threshold", "cap", "allow_new"}
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError("Semantic V3 policy must provide the six frozen parameters")
    if value["head"] not in ("semantic", "free", "fit42", "fit7"):
        raise ValueError("Unknown semantic V3 adapter head")
    for key in ("alpha", "beta", "threshold"):
        if (
            isinstance(value[key], bool)
            or not isinstance(value[key], (int, float, np.integer, np.floating))
            or not np.isfinite(value[key])
        ):
            raise ValueError("Semantic V3 score parameters must be finite numbers")
    if value["alpha"] < 0 or value["beta"] <= 0 or value["threshold"] < 0:
        raise ValueError(
            "Semantic V3 score parameters are outside their supported range"
        )
    if type(value["cap"]) is not int or value["cap"] not in (2, 4):
        raise ValueError("Semantic V3 supplement cap must be two or four")
    if type(value["allow_new"]) is not bool:
        raise ValueError("Semantic V3 candidate expansion must be explicit")
    return dict(value)


class V3Predictor:
    """Run an explicit experimental semantic branch while preserving native rows."""

    def __init__(self, config: str | Path):
        self.path = Path(config)
        self.release = read(self.path)
        self.config_sha256 = sha256_file(self.path)
        self.policy = _policy(self.release["policy"])
        self.baseline = Path(self.release["baseline_release"])
        if self.baseline.resolve() != CURRENT_HARD.resolve():
            raise ValueError("Semantic V3 requires the adopted 0.50 baseline")
        load_hard_release(self.baseline)
        evidence = self.release.get("evidence")
        if not isinstance(evidence, dict) or str(self.baseline) not in evidence:
            raise ValueError("Semantic V3 must bind its adopted baseline evidence")
        for filename, checksum in evidence.items():
            if not Path(filename).is_file() or sha256_file(Path(filename)) != checksum:
                raise ValueError("Semantic V3 evidence changed: " + filename)
        self.teacher_model = self.release["teacher_model"]
        if self.teacher_model not in MODELS:
            raise ValueError("Semantic V3 teacher must be a benchmarked local model")
        self.teacher_root = Path(
            self.release.get(
                "teacher_cache_root",
                "artifacts/module3_semantic_tiers_v3/runtime_teacher",
            )
        )
        self.adapter = None
        if self.policy["head"] != "semantic":
            checkpoint = Path(self.release["adapter_checkpoint"])
            if str(checkpoint) not in evidence:
                raise ValueError(
                    "Semantic V3 adapter checkpoint must be in frozen evidence"
                )
            self.adapter = TipCacheAdapter.load(checkpoint)
        self._lock = Lock()
        self._last = local()
        self._closed = False

    @property
    def last_supplemental(self):
        """Return the calling thread's latest complementary candidate arrays."""
        return getattr(self._last, "supplemental", None)

    def _parent_prediction(self, image_path):
        parent = HardVerifierPredictor(self.baseline)
        infer = parent.predictor.infer
        previous = infer.combine
        captured = None

        def observe(base, raw, geometry, ids, visual, context, *args):
            nonlocal captured
            indices = np.asarray(ids, dtype=np.int64).copy()
            fg = (
                np.asarray(context, dtype=np.float32).copy()
                if len(indices)
                else np.empty((0, 1536), np.float32)
            )
            scores = supplement_scores(raw, geometry, indices, infer.dress)
            captured = dict(
                ids=indices,
                cached_fg=fg,
                raw_supp_scores=np.asarray(scores, dtype=np.float32).copy(),
            )
            return previous(base, raw, geometry, ids, visual, context, *args)

        infer.combine = observe
        try:
            current, record = parent.predict(str(image_path))
            if captured is None:
                raise ValueError(
                    "Current image inference omitted its candidate evidence"
                )
            n = len(captured["ids"])
            if captured["cached_fg"].shape != (n, 1536) or captured[
                "raw_supp_scores"
            ].shape != (n,):
                raise ValueError(
                    "Parent candidate features differ from the frozen FG layout"
                )
            return current, record, captured
        finally:
            infer.combine = previous
            parent.close()
            # Drop all references to the heavy parent graph before native FG or Qwen.
            parent = infer = previous = None
            gc.collect()

    def _semantic(self, image_path, current, captured):
        ids = captured["ids"]
        if not len(ids):
            return {}, dict(candidates=0, inference_gt_used=False), None
        encoder = None
        try:
            encoder = SemanticEncoder()
            encoded = encoder.encode(
                image_path,
                current["masks"][ids],
                current["boxes"][ids],
                cached_fg=captured["cached_fg"],
            )
            scores = np.asarray(encoded["scores"], dtype=np.float32)
            if scores.shape != (len(ids), len(GROUPS)) or not np.isfinite(scores).all():
                raise ValueError(
                    "Semantic score groups differ from the frozen text bank"
                )
            logits = 100 * np.column_stack(
                (scores[:, 2], scores[:, [0, 1, 3, 4, 5]].max(axis=1))
            )
            if self.adapter is not None:
                logits = self.adapter.predict_logits(
                    encoded["features"],
                    logits,
                    alpha=self.policy["alpha"],
                    beta=self.policy["beta"],
                )
                values = (logits[:, 0] - logits[:, 1]) / 100
            else:
                values = np.asarray(encoded["margin"], dtype=np.float32)
            if values.shape != (len(ids),) or not np.isfinite(values).all():
                raise ValueError("Semantic margins are nonfinite or misaligned")
            margins = dict(zip(map(int, ids), map(float, values), strict=True))
            evidence = dict(
                candidates=len(ids),
                encoder=encoder.identity,
                text_sha256=encoder.text_bank()["text_sha256"],
                cache_parity=encoded["cache_parity"],
                cached_fg_reused=encoded["cached_fg_reused"],
                roi_boxes=np.asarray(encoded["roi_boxes"]).tolist(),
                inference_gt_used=False,
            )
            return margins, evidence, None
        except (RuntimeError, ValueError, OSError) as error:
            failure = dict(error_type=type(error).__name__, error=str(error))
            return (
                {},
                dict(candidates=len(ids), failure=failure, inference_gt_used=False),
                failure,
            )
        finally:
            if encoder is not None:
                encoder.close()
            encoder = None
            gc.collect()

    def _judge(self, image_path, current, ids, margins, semantic_failure):
        hard = current["linked_baseline_indices"][current["source"] == "hard_verifier"]
        hard = set(map(int, hard))
        requested = sorted(
            index
            for index in map(int, ids)
            if index in hard
            or (
                self.policy["allow_new"]
                and margins.get(index, -np.inf) > self.policy["threshold"]
            )
        )
        labels = {int(i): "uncertain" for i in ids}
        results, failures = {}, []
        if semantic_failure is not None:
            return {}, dict(
                requested=requested,
                responses={},
                failures=[semantic_failure],
                status="semantic_failed_no_teacher_call",
                inference_gt_used=False,
            )
        teacher = None
        try:
            if requested:
                teacher = Teacher(self.teacher_model, root=self.teacher_root)
                expected = self.release.get("teacher_identity")
                if expected is not None and teacher.identity != expected:
                    raise TeacherError(
                        "Live semantic teacher differs from the frozen selection"
                    )
            for index in requested:
                try:
                    verdict = teacher.judge(
                        image_path, current["masks"][index], current["boxes"][index]
                    )
                    label = verdict["label"]
                    if label not in ("dress", "non_dress", "uncertain"):
                        raise TeacherError(
                            "Teacher verdict differs from semantic schema"
                        )
                    labels[index] = label
                    results[str(index)] = verdict
                except (TeacherError, OllamaError, OSError, ValueError) as error:
                    labels[index] = "invalid"
                    failure = dict(
                        native_index=index,
                        error_type=type(error).__name__,
                        error=str(error),
                    )
                    failures.append(failure)
                    results[str(index)] = dict(failure=failure)
        except (TeacherError, OllamaError, OSError, ValueError) as error:
            failure = dict(error_type=type(error).__name__, error=str(error))
            failures.append(failure)
            labels.update({i: "invalid" for i in requested})
        finally:
            if teacher is not None:
                try:
                    teacher.close()
                except (TeacherError, OllamaError, OSError, ValueError) as error:
                    failures.append(
                        dict(
                            stage="teacher_unload",
                            error_type=type(error).__name__,
                            error=str(error),
                        )
                    )
            teacher = None
            gc.collect()
        return labels, dict(
            requested=requested,
            responses=results,
            failures=failures,
            unrequested=[int(i) for i in ids if int(i) not in requested],
            unrequested_status="not_requested_by_semantic_gate",
            inference_gt_used=False,
        )

    def predict(self, image_path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run the explicit image-only branch using sequential local models.

        Args:
            image_path: Original image path, without labels or dataset metadata.

        Returns:
            Formal predictions and parent/semantic/teacher decision receipts.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("Semantic V3 predictor is closed")
            self._last.supplemental = None
            started = time.perf_counter()
            checksum = sha256_file(Path(image_path))
            if sha256_file(self.path) != self.config_sha256:
                raise ValueError("Semantic V3 configuration changed after loading")
            current, record, captured = self._parent_prediction(image_path)
            semantic_started = time.perf_counter()
            margins, semantic, semantic_failure = self._semantic(
                image_path, current, captured
            )
            semantic["seconds"] = time.perf_counter() - semantic_started
            teacher_started = time.perf_counter()
            labels, teacher = self._judge(
                image_path, current, captured["ids"], margins, semantic_failure
            )
            teacher["seconds"] = time.perf_counter() - teacher_started
            formal, supplemental, decisions = partition(
                current,
                captured["ids"],
                margins,
                labels,
                captured["raw_supp_scores"],
                self.policy["threshold"],
                self.policy["cap"],
                allow_new=self.policy["allow_new"],
            )
            requested = set(teacher["requested"])
            for decision in decisions:
                decision["teacher_requested"] = decision["native_index"] in requested
            if sha256_file(Path(image_path)) != checksum:
                raise ValueError(
                    "Input image changed during sequential semantic inference"
                )
            self._last.supplemental = supplemental
            receipt = dict(record)
            receipt["semantic_tiers_v3"] = dict(
                policy=self.policy,
                image_sha256=checksum,
                config_sha256=self.config_sha256,
                semantic=semantic,
                teacher=teacher,
                decisions=decisions,
                model_ownership="parent_then_fg_then_qwen",
                gt_used=False,
                adoption="experiment_only",
            )
            receipt["wall_seconds"] = time.perf_counter() - started
            return formal, receipt

    def close(self) -> None:
        """Close the lightweight wrapper after all per-image models are released."""
        with self._lock:
            self._closed = True
            self._last.supplemental = None
            self.adapter = None
