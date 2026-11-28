"""Explicit user adoption of the measured G0 quality scorer, preserving failed gates."""

from pathlib import Path

from multimodal_ecommerce.dress_inference import instrument, read
from multimodal_ecommerce.dress_quality_runtime import QualityRuntime
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.segmentation_release import AdoptedPredictor, load_release


def accepted_metrics(metrics):
    """The user's revised acceptance: all three dress APs up, protected APs unchanged."""
    base, candidate = metrics["baseline"], metrics["candidate"]
    if any(candidate["per_class"]["3"][k] <= base["per_class"]["3"][k]
           for k in ("ap", "ap50", "ap75")):
        raise ValueError("All three dress AP metrics must improve")
    if any(abs(candidate["per_class"][c][k] - base["per_class"][c][k]) > 1e-12
           for c in ("1", "2") for k in ("ap", "ap50", "ap75")):
        raise ValueError("Protected upper/lower AP metrics changed")
    return True


def load_current_release(path):
    """Dispatch historical releases unchanged and verify the separately recorded v4 choice."""
    raw = read(path)
    if raw.get("schema_version") != 4:
        return load_release(Path(path))
    adoption = raw.get("adoption", {})
    if (raw.get("effective_mask_mode") != "hq_only" or not raw.get("accepted")
            or adoption.get("basis") != "explicit_user_acceptance"
            or adoption.get("automatic_gate_passed") is not False
            or adoption.get("confirmation_status") != "not_run_known_regression_only"
            or adoption.get("test_used") is not False):
        raise ValueError("Explicit v4 acceptance and honest original gate status required")
    for name, expected in raw["evidence"].items():
        if sha256_file(Path(name)) != expected:
            raise ValueError("Adopted quality evidence changed: " + name)
    record = read(raw["acceptance_record"])
    if (record.get("basis") != "explicit_user_acceptance"
            or record.get("selected") != "G0_quality"
            or record.get("parent_release") != raw["baseline_release"]
            or not record.get("geometry_unchanged_accepted")
            or record.get("original_automatic_gate_passed") is not False):
        raise ValueError("Acceptance record differs from this release")
    root = Path(raw["decision"]).parent
    decision = read(raw["decision"])
    if (decision["selected"] != record["selected"] or decision["branch"] != "G0"
            or decision["objective"] != "quality" or decision["export_seed"] != 42
            or raw["selected_candidate"] != "H1_AP50_DRESS_QUALITY_G0_quality"):
        raise ValueError("Wrong frozen quality candidate")
    formal = root / "evaluation/formal"
    receipt = read(formal / "run_receipt.json")
    if (receipt["status"] != "completed" or receipt["images"] != 5000
            or receipt["actual_calls"]["dino"] != 5000
            or receipt["historical_prediction_reused"] or receipt["inference_gt_used"]
            or receipt["candidate"] != "G0_quality"):
        raise ValueError("Complete fresh known-5000 execution required")
    if read(formal / "gate.json")["passed"] or decision["development_gate_passed"]:
        raise ValueError("This release must retain the actual failed automatic gates")
    for name in ("test_receipt.json", "resume_receipt.json", "runtime_check.json"):
        if read(root / name)["status"] != "passed":
            raise ValueError("Original engineering checks incomplete")
    done = read(root / "completed.json")
    if done["status"] != "completed" or done["unique_images"] != 6012 or done["test_used"]:
        raise ValueError("Incomplete original experiment")
    accepted_metrics(read(formal / "metrics.json"))
    checkpoint = decision["checkpoint"]
    if sha256_file(Path(checkpoint["path"])) != checkpoint["sha256"]:
        raise ValueError("Adopted checkpoint changed")
    parent = load_release(Path(raw["baseline_release"]))
    if parent["schema_version"] != 3:
        raise ValueError("Expected unchanged v3 parent")
    return raw


class CurrentPredictor:
    """Image-only public runtime; v4 switches the dress scoring target only."""

    def __init__(self, release):
        self.release = release
        if release.get("schema_version") == 4:
            self.predictor = QualityRuntime(release["baseline_release"], release["decision"])
            self.calls = instrument(self.predictor.predictor)
        else:
            self.predictor = AdoptedPredictor(release)
            self.calls = None

    def predict(self, image_path):
        if self.calls is not None:
            for k in self.calls:
                self.calls[k] = 0
        prediction, timing = self.predictor.predict(image_path)
        return prediction, dict(timing,
            selected_candidate=self.release["selected_candidate"],
            adoption_basis=self.release["adoption"]["basis"] if "adoption" in self.release else None,
            gt_used=False,
            **({"actual_calls": dict(self.calls)} if self.calls is not None else {}))
