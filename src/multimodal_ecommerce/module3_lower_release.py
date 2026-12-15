"""User-approved B1 release; immutable U2 remains the measured parent."""

from pathlib import Path

from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.module3_upper_lower_release import load_release as load_u2
from multimodal_ecommerce.segmentation import sha256_file

CURRENT_DEFAULT = Path("configs/module3_selected_lower_refinement.json")
KIND = "module3_lower_boundary_refinement"
STUDY = Path("artifacts/module3_lower_selective_refinement_v1")
ADOPTED = Path("artifacts/module3_lower_boundary_adoption_v1")


def release_entry(study=STUDY, adopted=ADOPTED):
    study, adopted = Path(study), Path(adopted)
    protocol = read(study / "protocol.json")
    execution = read(study / "execution.json")
    frozen = read(study / "frozen_candidate.json")
    decision = read(adopted / "user_decision.json")
    parent_path = Path(protocol["config"]["baseline_release"])
    parent = load_u2(parent_path)
    if (
        frozen["variant"] != "B1"
        or frozen["threshold"] is not None
        or frozen["execution_id"] != digest(execution)
        or sha256_file(parent_path) != protocol["baseline_release_sha256"]
        or decision["user_request"] != "并入开发主线"
        or decision["basis"] != "explicit_user_accepts_AP_gain_boundary_F1_tradeoff"
        or decision["frozen_candidate_sha256"]
        != sha256_file(study / "frozen_candidate.json")
        or decision["automatic_gate_passed"] is not False
        or decision["fresh_confirmation_completed"] is not False
    ):
        raise ValueError("Unapproved B1 adoption identity")
    files = {**protocol["files"], **execution["files"]}
    for name, checksum in files.items():
        if sha256_file(Path(name)) != checksum:
            raise ValueError("Measured B1 dependency changed: " + name)
    regressions = read(study / "regression.json")
    metrics = {}
    for role, n in (("formal", 5000), ("confirmation", 1000)):
        r = regressions[role]
        if (
            r["images"] != n
            or r["identity"]["variant"] != "B1"
            or r["identity"]["threshold"] is not None
            or r["identity"]["execution_id"] != digest(execution)
            or r["verdict"]["protected_curves_exact"] is not True
        ):
            raise ValueError("Incomplete or inconsistent B1 regression")
        for cat in ("1", "3"):
            if r["curves"]["per_class"][cat] != r["baseline_curves"]["per_class"][cat]:
                raise ValueError("Protected class curves changed")
        for cat in ("1", "2", "3"):
            for key in ("ap", "ap50", "ap75"):
                if (
                    r["baseline_curves"]["per_class"][cat][key]
                    != parent["metrics"][role]["per_class"][cat][key]
                ):
                    raise ValueError("Regression baseline differs from adopted U2")
        if any(r["verdict"]["bottom_delta"][k] <= 0 for k in ("ap", "ap50", "ap75")):
            raise ValueError("Expected three lower AP gains on each cohort")
        metrics[role] = dict(
            images=n,
            mean_ap=r["curves"]["mean_ap"],
            ap50=r["curves"]["ap50"],
            per_class={
                c: {
                    k: r["curves"]["per_class"][c][k]
                    for k in ("ap", "ap50", "ap75", "ground_truth", "predictions")
                }
                for c in ("1", "2", "3")
            },
            lower_delta=r["verdict"]["bottom_delta"],
            geometry=r["geometry"],
            original_gate_passed=r["verdict"]["passed"],
            previously_exposed=True,
        )
    for path in (
        study / "protocol.json",
        study / "execution.json",
        study / "frozen_candidate.json",
        study / "regression.json",
        study / "required_confirmation/decision.json",
        study / "required_confirmation/evaluation_repair.json",
        adopted / "user_decision.json",
        parent_path,
        Path(__file__),
        Path("scripts/module3_infer.py"),
        Path("scripts/module3_lower_boundary_adoption.py"),
        Path("scripts/module3_lower_selective_runtime.py"),
        Path("scripts/module3_lower_confirmation_evaluation.py"),
    ):
        files[str(path)] = sha256_file(path)
    return dict(
        schema_version=1,
        kind=KIND,
        selected_candidate="B1",
        study_root=str(study),
        artifact_root=str(adopted),
        previous_default=str(parent_path),
        previous_default_sha256=sha256_file(parent_path),
        metrics=metrics,
        evidence=files,
        adoption=dict(
            basis=decision["basis"],
            user_request=decision["user_request"],
            automatic_adoption=False,
            experiment_gate_passed=False,
            boundary_F1_regression_disclosed=True,
            new_confirmation_completed=False,
            official_test_used=False,
            scope="local_only",
        ),
    )


def load_release(path=CURRENT_DEFAULT):
    value = read(Path(path))
    if value.get("kind") != KIND or value.get("selected_candidate") != "B1":
        raise ValueError("Invalid default B1 marker")
    for name, checksum in value["evidence"].items():
        if sha256_file(Path(name)) != checksum:
            raise ValueError("Adopted B1 evidence changed: " + name)
    expected = release_entry(value["study_root"], value["artifact_root"])
    if value != expected:
        raise ValueError("B1 release differs from measured adoption")
    return value


class CurrentLowerPredictor:
    def __init__(self, path=CURRENT_DEFAULT):
        from module3_lower_selective_runtime import LowerSelectivePredictor

        self.path = Path(path)
        self.release = load_release(self.path)
        self.sha256 = sha256_file(self.path)
        self.predictor = LowerSelectivePredictor(self.release["study_root"])

    @property
    def last_supplemental(self):
        return self.predictor.last_supplemental

    def predict(self, image_path):
        if sha256_file(self.path) != self.sha256:
            raise ValueError("Default B1 selection changed")
        self.predictor._verify()
        result, receipt = self.predictor.predict(image_path)
        self.predictor._verify()
        if sha256_file(self.path) != self.sha256:
            raise ValueError("Default B1 selection changed")
        return result, dict(
            receipt,
            experimental_receipt=receipt,
            experiment_only=False,
            default_mainline_changed=True,
            selected_candidate="B1",
            selection_sha256=self.sha256,
            release_path=str(self.path),
            adoption=self.release["adoption"],
            prediction_GT_used=False,
        )

    def close(self):
        self.predictor.close()
