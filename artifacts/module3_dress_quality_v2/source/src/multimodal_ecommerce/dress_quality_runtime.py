"""Annotation-free runtime for the frozen dress-quality candidate and v4 release."""

from pathlib import Path
import time

from multimodal_ecommerce.ap50_head import extract_features
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.dress_quality import BranchPredictor, score_branch
from multimodal_ecommerce.dress_quality_study import baseline_heads
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.segmentation_release import load_release


def load_quality_release(path):
    raw = read(path)
    if raw.get("schema_version") != 4 or not raw.get("passed") or raw.get("test_used"):
        raise ValueError("Invalid v4 quality release")
    for name, expected in raw["evidence"].items():
        if sha256_file(Path(name)) != expected:
            raise ValueError("Quality release evidence changed")
    decision = read(raw["decision"])
    formal_path = Path(raw["decision"]).parent / "evaluation/formal"
    if (not decision["development_gate_passed"] or not decision["seed7_direction_agrees"]
            or not read(formal_path / "gate.json")["passed"]
            or read(formal_path / "run_receipt.json")["images"] != 5000):
        raise ValueError("Quality release gates incomplete")
    load_release(Path(raw["baseline_release"]))
    return raw


def load_any_release(path):
    """Public dispatch retaining v1/v2/v3 loaders unchanged."""
    if read(path).get("schema_version") == 4:
        return load_quality_release(path)
    return load_release(path)


class AnyQualityPredictor:
    def __init__(self, release):
        if release.get("schema_version") == 4:
            self.predictor = QualityRuntime(release["baseline_release"], release["decision"])
        else:
            from multimodal_ecommerce.segmentation_release import AdoptedPredictor
            self.predictor = AdoptedPredictor(release)

    def predict(self, image_path):
        return self.predictor.predict(image_path)


class QualityRuntime:
    def __init__(self, baseline_release, decision):
        import torch
        self.release = load_release(Path(baseline_release))
        self.decision = read(decision)
        cp = self.decision["checkpoint"]
        if sha256_file(Path(cp["path"])) != cp["sha256"]:
            raise ValueError("Candidate checkpoint changed")
        self.head = torch.load(cp["path"], map_location="cpu", weights_only=True)
        self.fixed, _ = baseline_heads(dict(config=dict(baseline_release=str(baseline_release))))
        self.predictor = BranchPredictor(self.release["parent"])

    def predict(self, image_path):
        started = time.perf_counter()
        branches = list(dict.fromkeys(["G0", self.decision["branch"]]))
        raw, timing = self.predictor.predict(image_path, branches)
        base = raw["G0"]
        bx = extract_features(image_path, base)
        selected = raw[self.decision["branch"]]
        x = bx if self.decision["branch"] == "G0" else extract_features(image_path, selected)
        result = score_branch(selected, x, base, bx, self.fixed, self.head)
        return result, dict(timing, total_seconds=time.perf_counter()-started,
                            selected_candidate=self.decision["selected"], gt_used=False)
