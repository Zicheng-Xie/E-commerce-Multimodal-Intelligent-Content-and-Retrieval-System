"""Explicit adoption of the frozen, evaluated C quality/LoRA pipeline."""

from pathlib import Path

from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.segmentation import sha256_file

CURRENT_JOINT = Path("configs/module3_selected_joint_quality.json")
JOINT_KIND = "module3_joint_quality"
STUDY = Path("artifacts/module3_dress_joint_quality_v1")
ADOPTED = Path("artifacts/module3_joint_quality_adoption_v1")
EXPERIMENT_CONFIG = Path("configs/module3_dress_joint_quality_v1.json")


def verified_study(study=STUDY, config=EXPERIMENT_CONFIG):
    from module3_joint_protocol import (
        validate_protocol,
        selection_checks,
        regression_acceptance,
    )
    from multimodal_ecommerce.grounded_segmentation import digest

    study, config = Path(study), Path(config)
    protocol = validate_protocol(study, config, verify_images=False)
    frozen = read(study / "frozen_candidate.json")
    execution = read(study / "execution_identity.json")
    if (
        frozen["candidate"] != "C"
        or frozen["seed"] != 42
        or frozen["threshold"] != 0.5
        or frozen["automatic_adoption"] is not False
        or frozen["protocol_id"] != digest(execution)
        or execution["protocol_sha256"] != digest(protocol)
        or protocol["official_test_used"] is not False
    ):
        raise ValueError("Adoption requires the original frozen C/42/0.50 experiment")
    for key in ("checkpoint", "lora_checkpoint"):
        if sha256_file(Path(frozen[key])) != frozen[key + "_sha256"]:
            raise ValueError("Evaluated C weights changed")
    files = [
        config,
        study / "protocol.json",
        study / "execution_identity.json",
        study / "benchmark.json",
        study / "frozen_candidate.json",
        study / "development_selection.json",
        study / "seed_repeat_verification.json",
        study / "regression_acceptance.json",
        Path(frozen["checkpoint"]),
        Path(frozen["lora_checkpoint"]),
        Path(protocol["config"]["current_release"]),
    ]
    measured, summaries = {}, {}
    for role, n in (("formal", 5000), ("confirmation", 1000)):
        path = study / "evaluation" / f"C_{role}_42.json"
        evaluated = read(path)
        replay = path.with_suffix(".replay.jsonl")
        if (
            evaluated["replay_sha256"] != sha256_file(replay)
            or evaluated["identity"]["checkpoint_sha256"] != frozen["checkpoint_sha256"]
            or evaluated["identity"]["protocol_id"] != frozen["protocol_id"]
            or evaluated["identity"]["seed"] != 42
            or evaluated["identity"]["thresholds"] != [0.5]
        ):
            raise ValueError("Regression identity or replay changed")
        result = evaluated["results"]["0.5"]
        if (
            result["images"] != n
            or not selection_checks(
                result, protocol["historical_envelopes"][role], strict=True
            )["eligible"]
        ):
            raise ValueError("Complete C regression checks did not pass")
        measured[role] = dict(result, selected_candidate="C")
        summaries[role] = dict(
            images=n,
            dress={
                k: result["curves"]["per_class"]["3"][k] for k in ("ap", "ap50", "ap75")
            },
            supplements=result["supplements"],
            upper_lower_exact=True,
            previously_exposed=True,
        )
        files += [path, replay]
    repeat = read(study / "seed_repeat_verification.json")
    if repeat.get("passed") is not True or repeat.get("complete") is not True:
        raise ValueError("The measured repeat must be kept, not overridden by adoption")
    verdict = regression_acceptance(measured, protocol["historical_envelopes"])
    if (
        not verdict["passed"]
        or not read(study / "regression_acceptance.json")["overall_upgrade_eligible"]
    ):
        raise ValueError("C regression acceptance is incomplete")
    return dict(
        study_root=str(study),
        experiment_config=str(config),
        frozen=frozen,
        metrics=summaries,
        evidence={str(p): sha256_file(p) for p in files},
    )


def release_entry(user_request, *, study=STUDY, artifact_root=ADOPTED):
    if not isinstance(user_request, str) or not user_request.strip():
        raise ValueError("Explicit user acceptance is required")
    artifact_root = Path(artifact_root)
    decision_path = artifact_root / "user_decision.json"
    decision = read(decision_path)
    verified = verified_study(study)
    if (
        decision["user_request"] != user_request
        or decision["basis"] != "explicit_user_acceptance"
        or decision["selected_candidate"] != "C"
        or decision["frozen_candidate_sha256"]
        != sha256_file(Path(study) / "frozen_candidate.json")
    ):
        raise ValueError("User decision differs from evaluated C")
    files = dict(verified["evidence"])
    files[str(decision_path)] = sha256_file(decision_path)
    for p in (Path(__file__), Path("scripts/module3_current.py")):
        files[str(p)] = sha256_file(p)
    return dict(
        schema_version=1,
        kind=JOINT_KIND,
        selected_candidate="C",
        study_root=str(study),
        experiment_config=verified["experiment_config"],
        artifact_root=str(artifact_root),
        previous_default="configs/module3_selected_semantic_tiers.json",
        checkpoint=verified["frozen"]["checkpoint"],
        lora_checkpoint=verified["frozen"]["lora_checkpoint"],
        seed=42,
        threshold=0.5,
        metrics=verified["metrics"],
        evidence=files,
        adoption=dict(
            basis="explicit_user_acceptance",
            user_request=user_request,
            experiment_gate_passed=True,
            automatic_adoption=False,
            supplement_precision_80_met=False,
            test_used=False,
            regression_is_previously_exposed=True,
        ),
    )


def load_joint_release(path=CURRENT_JOINT):
    value = read(path)
    if (
        value.get("kind") != JOINT_KIND
        or value.get("selected_candidate") != "C"
        or value.get("seed") != 42
        or value.get("threshold") != 0.5
        or value.get("adoption", {}).get("basis") != "explicit_user_acceptance"
        or value["adoption"].get("automatic_adoption") is not False
    ):
        raise ValueError("Invalid explicitly adopted C release")
    for filename, checksum in value["evidence"].items():
        if not Path(filename).is_file() or sha256_file(Path(filename)) != checksum:
            raise ValueError("Adopted C evidence changed: " + filename)
    expected = release_entry(
        value["adoption"]["user_request"],
        study=Path(value["study_root"]),
        artifact_root=Path(value["artifact_root"]),
    )
    if value != expected:
        raise ValueError("Adopted C marker differs from its frozen evidence")
    return value


class CurrentJointPredictor:
    """The image-only measured predictor with a separate adoption receipt."""

    def __init__(self, path=CURRENT_JOINT):
        from module3_joint_predict import JointQualityPredictor

        self.path = Path(path)
        self.release = load_joint_release(self.path)
        self.sha256 = sha256_file(self.path)
        self.predictor = JointQualityPredictor(
            self.release["study_root"], self.release["experiment_config"]
        )
        self.predictor.teacher_root = (
            Path(self.release["artifact_root"]) / "runtime_teacher"
        )

    @property
    def last_supplemental(self):
        return self.predictor.last_supplemental

    def predict(self, image_path):
        if sha256_file(self.path) != self.sha256:
            raise ValueError("Current C marker changed during inference")
        output, receipt = self.predictor.predict(image_path)
        if sha256_file(self.path) != self.sha256:
            raise ValueError("Current C marker changed during inference")
        return output, dict(
            receipt,
            adoption="explicit_user_acceptance",
            selection_sha256=self.sha256,
            selected_candidate="C",
            release_path=str(self.path),
        )

    def close(self):
        self.predictor.close()
