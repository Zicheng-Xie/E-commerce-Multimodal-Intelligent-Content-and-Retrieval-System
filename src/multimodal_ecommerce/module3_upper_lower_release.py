"""Versioned adoption of the measured U2 scoring stage after the frozen C chain."""

from pathlib import Path

from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.module3_joint_release import load_joint_release
from multimodal_ecommerce.segmentation import sha256_file

CURRENT_MAINLINE = Path("configs/module3_selected_mainline.json")
KIND = "module3_upper_lower_quality"
STUDY = Path("artifacts/module3_upper_lower_v1")
ADOPTED = Path("artifacts/module3_upper_lower_adoption_v1")


def verified_study(study=STUDY):
    """Check frozen identities and the actual nine metrics in both regressions."""
    study = Path(study)
    protocol = read(study / "protocol.json")
    frozen = read(study / "frozen_candidate.json")
    config_path = Path("configs/module3_upper_lower_v1.json")
    if (
        sha256_file(config_path) != protocol["config_sha256"]
        or read(config_path) != protocol["config"]
        or frozen["protocol_id"] != digest(protocol)
        or frozen["variant"] != "U2"
        or frozen["seed"] != 42
        or frozen["alphas"] != {"1": 0.75, "2": 0.5}
        or frozen["automatic_adoption"] is not False
        or protocol["official_test_used"] is not False
    ):
        raise ValueError("The evaluated U2 protocol changed")
    parent_path = Path(protocol["config"]["baseline_release"])
    if sha256_file(parent_path) != protocol["current_release_sha256"]:
        raise ValueError("The protected C release changed")
    parent = load_joint_release(parent_path)
    files = {
        **protocol["sources"],
        **frozen["models"],
        str(parent_path): sha256_file(parent_path),
    }
    for filename, checksum in files.items():
        if sha256_file(Path(filename)) != checksum:
            raise ValueError("Evaluated source/model changed: " + filename)
    verification = read(study / "verification.json")
    flags = (
        "two_regressions_complete",
        "all_six_improve_each_regression",
        "seed7_calibration_development_all_six_improve",
        "protected_dress_exact",
        "real_checks_complete",
        "real_checks_passed",
    )
    if (
        any(verification.get(k) is not True for k in flags)
        or verification["selected"] != frozen
    ):
        raise ValueError("U2 verification is incomplete")
    repeat = read(study / "seed_repeat.json")
    runtime = read(study / "runtime_checks.json")
    if (
        repeat["all_six_improve"] is not True
        or runtime["images"] != 20
        or any(
            runtime[k] is not True
            for k in ("dress_exact", "all_non_score_fields_exact", "all_scores_match")
        )
    ):
        raise ValueError("Seed repeat or real image checks failed")
    results = read(study / "regression.json")
    metrics = {}
    for role, n in (("formal", 5000), ("confirmation", 1000)):
        result = results[role]
        identity = result["identity"]
        if (
            result["images"] != n
            or identity["variant"] != "U2"
            or identity["seed"] != 42
            or identity["protocol_id"] != frozen["protocol_id"]
            or identity["alphas"] != frozen["alphas"]
            or identity["models"] != frozen["models"]
            or not result["dress_exact"]
            or not result["geometry_count_classes_order_exact"]
        ):
            raise ValueError("Complete frozen U2 regression required")
        for cat in ("1", "2"):
            if any(result["delta"][cat][k] <= 0 for k in ("ap", "ap50", "ap75")):
                raise ValueError("An upper/lower metric did not improve")
        dress = result["curves"]["per_class"]["3"]
        if any(
            dress[k] != parent["metrics"][role]["dress"][k]
            for k in ("ap", "ap50", "ap75")
        ):
            raise ValueError("Protected dress metrics changed")
        metrics[role] = dict(
            images=n,
            mean_ap=result["curves"]["mean_ap"],
            ap50=result["curves"]["ap50"],
            per_class={
                cat: {
                    k: result["curves"]["per_class"][cat][k]
                    for k in ("ap", "ap50", "ap75", "ground_truth", "predictions")
                }
                for cat in ("1", "2", "3")
            },
            upper_lower_delta=result["delta"],
            dress_exact=True,
            previously_exposed=True,
        )
    for name in (
        "protocol.json",
        "frozen_candidate.json",
        "verification.json",
        "regression.json",
        "seed_repeat.json",
        "runtime_checks.json",
        "engineering_checks.json",
        "row_protection_audit.json",
        "historical_preservation.json",
        "float32_score_audit.json",
    ):
        path = study / name
        files[str(path)] = sha256_file(path)
    return dict(
        frozen=frozen, metrics=metrics, evidence=files, parent_release=str(parent_path)
    )


def release_entry(user_request, *, study=STUDY, artifact_root=ADOPTED):
    study, artifact_root = Path(study), Path(artifact_root)
    decision_path = artifact_root / "user_decision.json"
    decision = read(decision_path)
    measured = verified_study(study)
    if (
        not isinstance(user_request, str)
        or not user_request.strip()
        or decision["user_request"] != user_request
        or decision["selected_candidate"] != "U2"
        or decision["basis"] != "user_accepted_metric_based_adoption"
        or decision["frozen_candidate_sha256"]
        != sha256_file(study / "frozen_candidate.json")
    ):
        raise ValueError("Adoption decision differs from the frozen U2 candidate")
    files = dict(measured["evidence"])
    for path in (
        decision_path,
        Path(__file__),
        Path("scripts/module3_main.py"),
        Path("scripts/module3_upper_lower_predict.py"),
    ):
        files[str(path)] = sha256_file(path)
    return dict(
        schema_version=1,
        kind=KIND,
        selected_candidate="U2",
        study_root=str(study),
        artifact_root=str(artifact_root),
        previous_default=measured["parent_release"],
        seed=42,
        alphas=measured["frozen"]["alphas"],
        models=measured["frozen"]["models"],
        metrics=measured["metrics"],
        evidence=files,
        adoption=dict(
            basis=decision["basis"],
            user_request=user_request,
            automatic_adoption=False,
            experiment_gate_passed=True,
            official_test_used=False,
            regression_is_previously_exposed=True,
            scope="local_only",
        ),
    )


def load_release(path=CURRENT_MAINLINE):
    path = Path(path)
    value = read(path)
    if (
        value.get("kind") != KIND
        or value.get("selected_candidate") != "U2"
        or value.get("seed") != 42
        or value.get("alphas") != {"1": 0.75, "2": 0.5}
        or value.get("adoption", {}).get("automatic_adoption") is not False
    ):
        raise ValueError("Invalid adopted U2 marker")
    for name, checksum in value["evidence"].items():
        if sha256_file(Path(name)) != checksum:
            raise ValueError("Adopted U2 evidence changed: " + name)
    expected = release_entry(
        value["adoption"]["user_request"],
        study=Path(value["study_root"]),
        artifact_root=Path(value["artifact_root"]),
    )
    if value != expected:
        raise ValueError("Adopted U2 differs from its measured release")
    return value


class CurrentUpperLowerPredictor:
    """Delegate unchanged evaluated inference; adoption changes provenance only."""

    def __init__(self, path=CURRENT_MAINLINE):
        from module3_upper_lower_runtime import UpperLowerPredictor

        self.path = Path(path)
        self.release = load_release(self.path)
        self.sha256 = sha256_file(self.path)
        self.predictor = UpperLowerPredictor(self.release["study_root"])

    @property
    def last_supplemental(self):
        return self.predictor.last_supplemental

    def predict(self, image_path):
        if sha256_file(self.path) != self.sha256:
            raise ValueError("Mainline U2 marker changed during prediction")
        result, receipt = self.predictor.predict(image_path)
        if sha256_file(self.path) != self.sha256:
            raise ValueError("Mainline U2 marker changed during prediction")
        return result, dict(
            receipt,
            experimental_receipt=receipt,
            adoption=self.release["adoption"]["basis"],
            experiment_only=False,
            upper_lower=dict(receipt["upper_lower"], experiment_only=False),
            selection_sha256=self.sha256,
            selected_candidate="U2",
            release_path=str(self.path),
        )

    def close(self):
        self.predictor.close()
