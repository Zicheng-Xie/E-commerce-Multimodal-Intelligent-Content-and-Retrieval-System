"""Optional schema-v3 dress adaptation on the unchanged image-only mainline."""

from __future__ import annotations

import time
from pathlib import Path

from multimodal_ecommerce.ap50_head import extract_features
from multimodal_ecommerce.dress_repair import apply_adaptation
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.selected_segmentation import SelectedPredictor


def verify_v3(raw, load_parent):
    """Require frozen complete evidence for both development and known-5000 gates."""
    from multimodal_ecommerce.dress_inference import read

    if raw.get("schema_version") != 3 or raw.get("effective_mask_mode") != "hq_only":
        raise ValueError("Invalid dress release version/mask mode")
    adoption = raw.get("adoption", {})
    if adoption.get("basis") != "gated_development_and_known5000" or not adoption.get(
        "passed"
    ):
        raise ValueError("Dress release requires passed gates")
    for name, expected in raw["evidence"].items():
        if sha256_file(Path(name)) != expected:
            raise ValueError("Dress release evidence changed: " + name)
    decision = read(raw["decision"])
    for key in ("development_gate_passed", "seed7_direction_agrees"):
        if not decision[key]:
            raise ValueError("Dress development gate not passed")
    formal = read(raw["formal_gate"])
    receipt = read(raw["formal_receipt"])
    if (
        not formal["passed"]
        or receipt["status"] != "completed"
        or receipt["images"] != 5000
        or receipt["actual_calls"]["dino"] != 5000
        or receipt["historical_prediction_reused"]
    ):
        raise ValueError("Incomplete real-inference dress release")
    parent = load_parent(Path(raw["parent_release"]))
    if parent["selected_candidate"] != "H1_AP50":
        raise ValueError("Wrong frozen parent release")
    return dict(
        raw,
        parent=parent["parent"],
        scoring=parent["scoring"],
        baseline_release=parent,
        dress_decision=decision,
    )


class DressPredictor:
    """Fresh detection and HQ-only segmentation followed by frozen adaptation."""

    def __init__(self, release, fixed_heads):
        from multimodal_ecommerce.dress_study import load_candidate

        self.release = release
        self.predictor = SelectedPredictor(release["parent"])
        self.heads = fixed_heads
        self.adaptation = load_candidate(release["dress_decision"])

    def predict(self, image_path):
        started = time.perf_counter()
        raw, timing = self.predictor.predict(image_path)
        features = extract_features(image_path, raw)
        prediction, changes = apply_adaptation(
            raw,
            features,
            self.heads,
            self.adaptation.get("dress"),
            self.adaptation.get("classifier"),
            self.release["dress_decision"]["settings"]["correction_threshold"],
        )
        return prediction, dict(
            timing,
            total_seconds=time.perf_counter() - started,
            class_corrections=changes,
            dress_adaptation=True,
            gt_used=False,
        )
