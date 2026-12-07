"""Image-only opt-in runtime for the independently confirmed protected dual candidate."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_protected_dual_runtime import (
    _DualInference,
    _aggregate_visual_calls,
    _verify_variant,
)
from multimodal_ecommerce.dress_protected_dual_study import DualStudy, WINNER
from multimodal_ecommerce.dress_protected_runtime import _finalized, _stage_protocol
from multimodal_ecommerce.dress_protected_study import COUNTS
from multimodal_ecommerce.dress_quality import score_branch
from multimodal_ecommerce.grounded_segmentation import digest, load_prediction, save_prediction
from multimodal_ecommerce.segmentation import sha256_file

RELEASE_CONFIG_KEYS = (
    "visual_checkpoint", "visual_backend", "second_visual_checkpoint", "second_visual_backend",
    "max_supplements", "dress_dedup_iou",
)


@dataclass(frozen=True)
class _ImageModelContext:
    """Model paths and settings consumed at inference, with no dataset rows."""

    root: Path
    config: dict
    base_config: dict
    upstream: dict

    @staticmethod
    def score(raw, geometry, fixed, dress):
        return score_branch(raw, geometry, raw, geometry, fixed, dress)


def _verify_dual_evidence(study, stage, stage_identity):
    folder = study.root / "evaluation" / stage["split"]
    seal = folder / "seal.json"
    visual_receipt = folder / "dual_visual_receipt.json"
    if not visual_receipt.is_file():
        raise ValueError("A confirmed dual stage requires receipts for both encoders")
    evidence = dict(
        stage_identity=stage_identity, sealed_stage_sha256=sha256_file(seal),
        images=COUNTS[stage["split"]], counts=_aggregate_visual_calls(study, stage, stage_identity),
    )
    if read(visual_receipt) != evidence:
        raise ValueError("Dual-encoder stage evidence changed")
    return {str(seal): sha256_file(seal), str(visual_receipt): sha256_file(visual_receipt)}


def _read_confirmed_model_context(root, config_path):
    root, config_path = Path(root), Path(config_path)
    result_file = root / "result.json"
    if not result_file.is_file():
        raise ValueError("Dual opt-in requires completed formal regression and independent confirmation")
    result = read(result_file)
    if (result.get("status") != "confirmed_release_candidate" or result.get("candidate") != WINNER
            or result.get("default") != "v4" or result.get("test_used") is not False
            or result.get("formal_images") != COUNTS["formal"]
            or result.get("confirmation_images") != COUNTS["confirmation"]):
        raise ValueError("Dual opt-in requires a confirmed release candidate and unchanged default v4")

    # The loader can verify reports and hashes, but must never recreate missing evidence.
    cfg = read(config_path)
    fusion_config = read(cfg["fusion_config"])
    for study_dir in (root, cfg["fusion_study"], cfg["fg_study"], fusion_config["reference_study"]):
        if not (Path(study_dir) / "protocol.json").is_file():
            raise ValueError("A frozen dual-release dependency is missing")

    study = DualStudy(root, config_path)
    protocol_identity = study.freeze()
    decision_path = root / "decision.json"
    decision = read(decision_path)
    _verify_variant(decision)
    if decision["winner"] != WINNER or result["candidate"] != decision["winner"]:
        raise ValueError("The confirmed result disagrees with the frozen development decision")

    # Preparing the existing confirmation identity independently validates the
    # complete passing formal seal and locks that seal into confirmation.
    confirmation, confirmation_id, _ = _stage_protocol(
        study, protocol_identity, decision, "confirmation", prepare=False,
    )
    confirmation_gate = _finalized(study, confirmation, confirmation_id)
    if confirmation_gate is None or confirmation_gate.get("passed") is not True:
        raise ValueError("Dual opt-in requires a sealed, passing independent confirmation gate")
    formal = read(root / "stage_protocols/formal.json")
    evidence = {str(model): sha256_file(model) for model in (result_file, decision_path, config_path)}
    evidence.update(_verify_dual_evidence(study, formal, digest(formal)))
    evidence.update(_verify_dual_evidence(study, confirmation, confirmation_id))
    context = _ImageModelContext(
        root=root,
        config={key: study.config[key] for key in RELEASE_CONFIG_KEYS},
        base_config=dict(study.base_config),
        upstream=dict(
            base=dict(study.base_config), models=dict(study.upstream["models"]),
            config=dict(baseline_release=study.config["baseline_release"]),
        ),
    )
    stage = {key: confirmation[key] for key in ("variant", "visual_batch_size")}
    release = dict(candidate=WINNER, default="v4", protocol_identity=protocol_identity,
                   verified_evidence=evidence)
    return context, stage, dict(release, release_identity=digest(release))


class ConfirmedDualPredictor:
    """One worker of the opt-in release; predict accepts the original image path only."""

    def __init__(self, study_root, config_path):
        context, stage, metadata = _read_confirmed_model_context(study_root, config_path)
        self._infer = _DualInference(context, stage)
        self.metadata = metadata

    def predict(self, image_path):
        if self._infer is None:
            raise RuntimeError("The confirmed predictor has already been closed")
        path = Path(image_path)
        original_sha = sha256_file(path)
        _, prediction, record = self._infer(path)
        if sha256_file(path) != original_sha:
            raise ValueError("Image bytes changed during prediction")
        receipt = dict(
            record, candidate=self.metadata["candidate"],
            release_identity=self.metadata["release_identity"],
            protocol_identity=self.metadata["protocol_identity"],
            verified_release_evidence=dict(self.metadata["verified_evidence"]),
            image_sha256=original_sha, inference_gt_used=False, historical_prediction_reused=False,
        )
        return prediction, receipt

    def close(self):
        if self._infer is not None:
            self._infer.close()
            self._infer = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def save_confirmed_prediction(destination, prediction, receipt):
    """Verify the serialized result before publishing its NPZ and JSON receipt."""
    from module3_grounded_prompt import exclusive

    destination = Path(destination)
    if destination.suffix != ".npz":
        raise ValueError("A confirmed prediction requires an .npz destination")
    destination.parent.mkdir(parents=True, exist_ok=True)
    receipt_path = destination.with_suffix(".json")
    with exclusive(destination.parent / ".locks" / destination.stem):
        if destination.exists() or receipt_path.exists():
            raise FileExistsError(f"A prediction or receipt already exists for {destination.name}")
        with TemporaryDirectory(dir=destination.parent) as scratch:
            file = Path(scratch) / "prediction.npz"
            save_prediction(file, prediction, prediction["masks"].shape[1:])
            checked = load_prediction(file)
            if any(checked[key].dtype != prediction[key].dtype
                   or not np.array_equal(checked[key], prediction[key]) for key in prediction):
                raise ValueError("Serialized prediction differs from the original model output")
            metadata = dict(receipt, prediction_sha256=sha256_file(file), serialized_verified=True)
            marker = Path(scratch) / "receipt.json"
            atomic_json(marker, metadata)
            file.replace(destination)
            marker.replace(receipt_path)
    return metadata
