"""Explicit image-only prediction for a frozen joint-quality experiment.

This module never changes the adopted release or chooses a policy from the
input's dataset identity. Original-region teacher verdicts are not presented as
new reviews of a different, refined mask.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from threading import Lock, local
import time

import numpy as np

from module3_grounded_prompt import exclusive
from module3_joint_data import JointCapture
from module3_joint_protocol import freeze_json, validate_protocol
from module3_semantic_expanded_adoption import _release
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_joint_quality import load_quality, predict_quality
from multimodal_ecommerce.dress_joint_runtime import apply_quality
from multimodal_ecommerce.dress_protected_study import supplement_scores
from multimodal_ecommerce.grounded_segmentation import (
    digest,
    load_prediction,
    save_prediction,
)
from multimodal_ecommerce.module3_hard_runtime import HardVerifierPredictor
from multimodal_ecommerce.semantic_tier_adapter import TipCacheAdapter
from multimodal_ecommerce.semantic_tier_encoder import GROUPS, SemanticEncoder
from multimodal_ecommerce.semantic_tier_teacher import Teacher
from multimodal_ecommerce.segmentation import sha256_file


class JointQualityPredictor:
    """Run one preselected experimental quality branch on image pixels alone."""

    def __init__(self, root, config_path):
        self.root, self.config_path = Path(root), Path(config_path)
        frozen_path = self.root / "frozen_candidate.json"
        execution_path = self.root / "execution_identity.json"
        if not frozen_path.is_file() or not execution_path.is_file():
            raise ValueError(
                "Image prediction requires a unique frozen experimental candidate"
            )
        self.protocol = validate_protocol(
            self.root, self.config_path, verify_images=False
        )
        self.config = read(self.config_path)
        self.execution, self.frozen = read(execution_path), read(frozen_path)
        if self.protocol.get("config") != self.config:
            raise ValueError(
                "Prediction configuration differs from the frozen protocol"
            )
        if self.execution.get("protocol_sha256") != digest(self.protocol):
            raise ValueError("Execution identity differs from the frozen protocol")
        if self.frozen.get("protocol_id") != digest(self.execution):
            raise ValueError("Candidate belongs to a different execution identity")
        self.arm, self.threshold = self.frozen.get("candidate"), self.frozen.get(
            "threshold"
        )
        if (
            self.arm not in ("A", "B", "C")
            or self.arm not in self.config.get("arms", ())
            or self.frozen.get("seed") != 42
            or isinstance(self.threshold, bool)
            or self.threshold not in self.config["admission_thresholds"]
            or self.frozen.get("automatic_adoption") is not False
        ):
            raise ValueError("Prediction requires the frozen seed-42 experiment policy")
        if self.execution.get("sam_device") not in ("cpu", "mps"):
            raise ValueError(
                "Joint prediction supports measured local CPU/MPS devices only"
            )
        if (
            self.execution.get("semantic_device") != "cpu"
            or self.execution.get("quality_device") != "cpu"
        ):
            raise ValueError("The frozen feature and quality stages must remain on CPU")
        benchmark = self.root / "benchmark.json"
        selection = self.root / "development_selection.json"
        if sha256_file(benchmark) != self.execution.get(
            "benchmark_sha256"
        ) or sha256_file(selection) != self.frozen.get("selection_sha256"):
            raise ValueError("Frozen benchmark or development selection changed")
        self.checkpoint = Path(self.frozen["checkpoint"])
        if sha256_file(self.checkpoint) != self.frozen.get("checkpoint_sha256"):
            raise ValueError("Frozen quality checkpoint changed")
        self.lora_checkpoint = self.frozen.get("lora_checkpoint")
        if self.arm == "C":
            if not self.lora_checkpoint or sha256_file(
                Path(self.lora_checkpoint)
            ) != self.frozen.get("lora_checkpoint_sha256"):
                raise ValueError(
                    "Adapted prediction requires the frozen LoRA checkpoint hash"
                )
        elif self.lora_checkpoint is not None:
            raise ValueError("An unadapted branch must not silently enable LoRA")
        self.release = _release(Path(self.config["current_release"]))
        if (
            Path(self.release["baseline_release"]).resolve()
            != Path(self.config["baseline_release"]).resolve()
        ):
            raise ValueError(
                "Semantic release and quality experiment use different parents"
            )
        adapter_path = Path(self.release["adapter_checkpoint"])
        self.adapter = TipCacheAdapter.load(adapter_path)
        self.quality = load_quality(self.checkpoint)
        self.teacher_root = self.root / "runtime_teacher"
        tracked = [
            self.config_path,
            self.root / "protocol.json",
            frozen_path,
            execution_path,
            benchmark,
            selection,
            self.checkpoint,
            adapter_path,
            Path(self.config["current_release"]),
            Path(self.config["baseline_release"]),
        ]
        if self.lora_checkpoint:
            tracked.append(Path(self.lora_checkpoint))
        self.files = {str(path): sha256_file(path) for path in tracked}
        self.identity = dict(
            candidate=self.arm,
            threshold=self.threshold,
            protocol_id=self.frozen["protocol_id"],
            frozen_candidate_sha256=self.files[str(frozen_path)],
            checkpoint_sha256=self.frozen["checkpoint_sha256"],
            lora_checkpoint_sha256=self.frozen.get("lora_checkpoint_sha256"),
            adoption="experiment_only",
            automatic_adoption=False,
        )
        self._lock, self._last, self._closed = Lock(), local(), False

    @property
    def last_supplemental(self):
        return getattr(self._last, "supplemental", None)

    def _verify_files(self):
        for name, expected in {**self.protocol["input_sha256"], **self.files}.items():
            if not Path(name).is_file() or sha256_file(Path(name)) != expected:
                raise ValueError("Frozen prediction evidence changed: " + name)

    def _parent_prediction(self, image_path):
        parent = HardVerifierPredictor(Path(self.config["baseline_release"]))
        infer = parent.predictor.infer
        previous = infer.combine
        captured = None

        def observe(base, raw, geometry, ids, visual, context, *args):
            nonlocal captured
            indices = np.asarray(ids, dtype=np.int64).copy()
            captured = dict(
                ids=indices,
                geometry=np.asarray(geometry[indices], dtype=np.float32).copy(),
                cached_fg=(
                    np.asarray(context, dtype=np.float32).copy()
                    if len(indices)
                    else np.empty((0, 1536), np.float32)
                ),
                raw_supplement_scores=np.asarray(
                    supplement_scores(raw, geometry, indices, infer.dress),
                    dtype=np.float32,
                ).copy(),
            )
            return previous(base, raw, geometry, ids, visual, context, *args)

        infer.combine = observe
        try:
            current, receipt = parent.predict(str(image_path))
            if captured is None:
                raise RuntimeError(
                    "Actual parent inference did not expose its model region evidence"
                )
            count = len(captured["ids"])
            if (
                captured["geometry"].shape != (count, 36)
                or captured["cached_fg"].shape != (count, 1536)
                or captured["raw_supplement_scores"].shape != (count,)
            ):
                raise ValueError("Parent feature dimensions differ from the experiment")
            return current, receipt, captured
        finally:
            infer.combine = previous
            parent.close()
            parent = infer = previous = None
            gc.collect()

    def _semantic(self, image_path, current, captured):
        ids = captured["ids"]
        if not len(ids):
            return (
                np.empty((0, 2304), np.float32),
                {},
                dict(candidates=0, actual_fg_regions=0),
            )
        encoder = None
        try:
            encoder = SemanticEncoder(threads=2)
            value = encoder.encode(
                image_path,
                current["masks"][ids],
                current["boxes"][ids],
                cached_fg=captured["cached_fg"],
            )
            scores = np.asarray(value["scores"], np.float32)
            features = np.asarray(value["features"], np.float32)
            if features.shape != (len(ids), 2304) or scores.shape != (
                len(ids),
                len(GROUPS),
            ):
                raise ValueError(
                    "Native semantic features and phrase groups are misaligned"
                )
            logits = 100 * np.column_stack(
                (scores[:, 2], scores[:, [0, 1, 3, 4, 5]].max(axis=1))
            )
            adapted = self.adapter.predict_logits(features, logits, alpha=4.0, beta=5.0)
            margin = (adapted[:, 0] - adapted[:, 1]) / 100
            if not np.isfinite(features).all() or not np.isfinite(margin).all():
                raise ValueError("Semantic region features or margins are nonfinite")
            return (
                features,
                dict(zip(map(int, ids), map(float, margin), strict=True)),
                dict(
                    candidates=len(ids),
                    actual_fg_regions=len(ids),
                    encoder=encoder.identity,
                    text_sha256=encoder.text_bank()["text_sha256"],
                    cached_fg_reused=value["cached_fg_reused"],
                    cache_parity=value["cache_parity"],
                    prediction_gt_used=False,
                ),
            )
        finally:
            if encoder is not None:
                encoder.close()
            encoder = None
            gc.collect()

    def _capture(self, image_path, current, captured, semantic, margins):
        model = JointCapture(
            self.config, self.execution["sam_device"], self.lora_checkpoint
        )
        try:
            pool, receipt = model.capture(
                image_path,
                current,
                captured["ids"],
                semantic,
                captured["geometry"],
                margins,
                refine_masks=self.arm != "A",
            )
            pool["raw_supplement_scores"] = dict(
                zip(
                    map(int, captured["ids"]),
                    map(float, captured["raw_supplement_scores"]),
                    strict=True,
                )
            )
            return pool, receipt
        finally:
            model.close()
            model = None
            gc.collect()

    def _judge(self, image_path, current, ids, margins):
        existing = set(
            map(int, current["linked_baseline_indices"][current["is_supplement"]])
        )
        requested = sorted(
            int(i)
            for i in ids
            if int(i) not in existing and margins.get(int(i), -np.inf) > 0
        )
        labels, results = {}, {}
        before = (
            {
                str(path)
                for path in self.teacher_root.rglob("prompt_*.json")
                if not path.name.endswith(".failed.json")
            }
            if self.teacher_root.exists()
            else set()
        )
        teacher = None
        try:
            if requested:
                teacher = Teacher(self.release["teacher_model"], root=self.teacher_root)
                if teacher.identity != self.release["teacher_identity"]:
                    raise ValueError(
                        "Actual visual teacher differs from the frozen model and prompts"
                    )
            for index in requested:
                verdict = teacher.judge(
                    image_path, current["masks"][index], current["boxes"][index]
                )
                label = verdict.get("label")
                if label not in ("dress", "non_dress", "uncertain"):
                    raise RuntimeError(
                        "Actual teacher failed to return a completed verdict"
                    )
                labels[index] = label
                results[str(index)] = verdict
        finally:
            if teacher is not None:
                teacher.close()
            teacher = None
            gc.collect()
        new_paths = set()
        for value in results.values():
            for prompt in value.get("prompts", []):
                path = prompt.get("receipt_path")
                if (
                    path is None
                    or not Path(path).is_file()
                    or sha256_file(Path(path)) != prompt.get("receipt_sha256")
                ):
                    raise ValueError(
                        "Completed visual verdict lacks its original prompt evidence"
                    )
                if path not in before:
                    new_paths.add(path)
        return labels, dict(
            requested=requested,
            responses=results,
            original_coarse_regions_only=True,
            refined_masks_rejudged=False,
            actual_new_teacher_prompts=len(new_paths),
            cached_prompt_receipts=2 * len(requested) - len(new_paths),
            inference_gt_used=False,
        )

    def predict(self, image_path):
        """Predict from a real image; dataset membership and annotations are not inputs."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Joint quality predictor is closed")
            self._last.supplemental = None
            self._verify_files()
            path = Path(image_path)
            checksum, started = sha256_file(path), time.perf_counter()
            current, parent_receipt, captured = self._parent_prediction(path)
            semantic, margins, semantic_receipt = self._semantic(
                path, current, captured
            )
            pool, capture_receipt = self._capture(
                path, current, captured, semantic, margins
            )
            teachers, teacher_receipt = self._judge(
                path, current, captured["ids"], margins
            )
            quality = predict_quality(self.quality, pool["x"])
            formal, side, decisions = apply_quality(
                current, pool, quality, self.threshold, teachers, margins
            )
            if sha256_file(path) != checksum:
                raise ValueError("Image bytes changed during prediction")
            self._verify_files()
            self._last.supplemental = side
            return formal, dict(
                identity=self.identity,
                image_sha256=checksum,
                image_path=str(path),
                prediction_gt_used=False,
                adoption="experiment_only",
                parent=parent_receipt,
                semantic=semantic_receipt,
                capture=capture_receipt,
                teacher=teacher_receipt,
                decisions=decisions,
                quality_output_columns=["mask_iou", "p50", "p75"],
                model_ownership="parent_then_semantic_then_joint_capture_then_teacher",
                actual_model_calls=dict(
                    parent=parent_receipt.get(
                        "baseline_calls", parent_receipt.get("actual_calls")
                    ),
                    capture=capture_receipt.get("calls"),
                    semantic_fg_regions=semantic_receipt["actual_fg_regions"],
                    teacher_prompts=teacher_receipt["actual_new_teacher_prompts"],
                ),
                wall_seconds=time.perf_counter() - started,
            )

    def close(self):
        with self._lock:
            self._closed = True
            self._last.supplemental = None
            self.adapter = self.quality = None


def predict_to_directory(root, config_path, image_path, output):
    """Save lossless formal/side outputs; resume only a complete matching receipt."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with exclusive(output):
        model = JointQualityPredictor(root, config_path)
        try:
            identity = dict(
                experiment=model.identity, image_sha256=sha256_file(Path(image_path))
            )
            freeze_json(output / "request.json", identity)
            receipt_path = output / "receipt.json"
            formal_path, side_path = output / "formal.npz", output / "supplemental.npz"
            if receipt_path.exists():
                result = read(receipt_path)
                if result.get("output_identity") != identity:
                    raise ValueError(
                        "Existing image output belongs to a different frozen request"
                    )
                for path, field in (
                    (formal_path, "formal_sha256"),
                    (side_path, "supplemental_sha256"),
                ):
                    if not path.is_file() or sha256_file(path) != result.get(field):
                        raise ValueError("Stored joint prediction payload changed")
                    load_prediction(path)
                return result
            formal, receipt = model.predict(image_path)
            side = model.last_supplemental
            if side is None:
                raise RuntimeError(
                    "Successful prediction did not expose supplemental hypotheses"
                )
            hw = formal["masks"].shape[1:]
            save_prediction(formal_path, formal, hw)
            save_prediction(side_path, side, hw)
            result = dict(
                receipt,
                output_identity=identity,
                formal_sha256=sha256_file(formal_path),
                supplemental_sha256=sha256_file(side_path),
            )
            atomic_json(receipt_path, result)
            return result
        finally:
            model.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--root", type=Path, default=Path("artifacts/module3_dress_joint_quality_v1")
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/module3_dress_joint_quality_v1.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = predict_to_directory(args.root, args.config, args.image, args.output)
    print({"adoption": result["adoption"], "wall_seconds": result["wall_seconds"]})
