"""Bind the user-adopted expanded_2 policy to its unchanged experiment evidence."""

from pathlib import Path

from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.module3_hard_release import CURRENT_HARD, load_hard_release
from multimodal_ecommerce.semantic_tier_runtime import V3Predictor
from multimodal_ecommerce.semantic_tier_teacher import MODELS, OPTIONS, PROMPTS, SCHEMA
from multimodal_ecommerce.segmentation import sha256_file

CURRENT_SEMANTIC = Path("configs/module3_selected_semantic_tiers.json")
SEMANTIC_KIND = "module3_semantic_tiers"
STUDY_ROOT = Path("artifacts/module3_semantic_tiers_v3")
ARTIFACT_ROOT = Path("artifacts/module3_semantic_expanded_adoption_v1")
CANDIDATE = "expanded_2"
POLICY = dict(head="free", alpha=4.0, beta=5.0, threshold=0.0, allow_new=True, cap=2)
COHORTS = dict(calibration=1024, mining=3072, development=500)
HISTORICAL = dict(
    formal_5000="not_evaluated_for_expanded_2",
    confirmation_1000="not_evaluated_for_expanded_2",
)
SOURCE_FILES = (
    Path(__file__),
    Path("scripts/module3_selected.py"),
    *(
        Path("src/multimodal_ecommerce") / name
        for name in (
            "semantic_tier_encoder.py",
            "semantic_tier_teacher.py",
            "semantic_tier_adapter.py",
            "semantic_tier_policy.py",
            "semantic_tier_runtime.py",
        )
    ),
)


def _verify(files, evidence):
    if not isinstance(files, dict):
        raise ValueError("Semantic release requires explicit evidence hashes")
    for filename, checksum in files.items():
        path = Path(filename)
        if not path.is_file() or sha256_file(path) != checksum:
            raise ValueError("Semantic release evidence changed: " + str(path))
        evidence[str(path)] = checksum


def _fixed_policy(value):
    if (
        value != POLICY
        or value.get("allow_new") is not True
        or type(value.get("cap")) is not int
    ):
        raise ValueError("Semantic adoption requires the frozen expanded_2 policy")


def _metrics(curves):
    return {
        category: {name: result[name] for name in ("ap", "ap50", "ap75")}
        for category, result in curves["per_class"].items()
    }


def release_entry(user_request: str, *, study_root=None, artifact_root=None):
    """Generate an adopted marker without writing it or loading image models.

    Args:
        user_request: Exact user acceptance already recorded by the orchestrator.
        study_root: Immutable source experiment directory.
        artifact_root: Separate adoption directory containing user_decision.json.

    Returns:
        A complete marker suitable for CURRENT_SEMANTIC, including failed gates.
    """
    study = Path(study_root) if study_root is not None else STUDY_ROOT
    adopted = Path(artifact_root) if artifact_root is not None else ARTIFACT_ROOT
    if not isinstance(user_request, str) or not user_request.strip():
        raise ValueError("Semantic adoption requires an explicit user request")
    evidence = {}
    decision_path = adopted / "user_decision.json"
    decision = read(decision_path)
    if (
        decision.get("schema_version") != 1
        or decision.get("adoption_basis") != "explicit_user_acceptance"
        or decision.get("user_request") != user_request
        or decision.get("selected_candidate") != CANDIDATE
        or decision.get("automatic_gate_passed") is not False
        or Path(decision.get("previous_default", "")).resolve()
        != CURRENT_HARD.resolve()
        or decision.get("previous_default_sha256") != sha256_file(CURRENT_HARD)
        or decision.get("historical_evaluation") != HISTORICAL
    ):
        raise ValueError("Semantic adoption differs from the recorded user decision")
    _fixed_policy(decision.get("policy"))
    _verify(decision.get("frozen_experiment_sources_unchanged"), evidence)
    load_hard_release(CURRENT_HARD)

    protocol_path = study / "protocol.json"
    protocol = read(protocol_path)
    if Path(protocol["config"]["baseline_release"]).resolve() != CURRENT_HARD.resolve():
        raise ValueError("Semantic experiment used a different hard-verifier baseline")
    _verify(protocol["source_sha256"], evidence)
    _verify(protocol["input_sha256"], evidence)
    checkpoint = study / "models/free.npz"
    checkpoint_hash = sha256_file(checkpoint)
    training_path = study / "training.json"
    trained = read(training_path)["models"]["free"]
    if (
        Path(trained["checkpoint"]).resolve() != checkpoint.resolve()
        or trained["sha256"] != checkpoint_hash
        or trained["metadata"]["kind"] != "tip_adapter"
        or trained["metadata"]["logit_columns"] != ["dress", "other"]
    ):
        raise ValueError(
            "Semantic free adapter differs from its frozen training receipt"
        )

    paired, failed = {}, {}
    for role, count in COHORTS.items():
        path = study / f"{role}_expanded.json"
        result = read(path)
        identity = result["identity"]
        _fixed_policy(identity["arms"].get(CANDIDATE))
        candidate = result["candidates"][CANDIDATE]
        checks = candidate["checks"]
        if (
            result["role"] != role
            or result["images"] != count
            or candidate["images"] != count
            or identity["models"].get("free") != checkpoint_hash
            or candidate["passed"] is not False
            or any(type(value) is not bool for value in checks.values())
            or candidate["passed"] != all(checks.values())
        ):
            raise ValueError(
                "Expanded semantic evaluation does not match its frozen cohort"
            )
        _verify(identity["source_sha256"], evidence)
        _verify(identity["inputs"], evidence)
        replay = study / f"{role}_expanded.replay.jsonl"
        _verify({str(replay): result["replay_sha256"]}, evidence)
        recorded = decision["development_evidence"][role]
        failed[role] = [name for name, passed in checks.items() if not passed]
        if (
            recorded["images"] != count
            or recorded["dress_delta_pp"] != candidate["delta_pp"]
            or recorded["supplements"] != candidate["supplements"]
            or recorded["failed_checks"] != failed[role]
            or Path(recorded["evidence_path"]).resolve() != path.resolve()
            or recorded["evidence_sha256"] != sha256_file(path)
        ):
            raise ValueError(
                "Semantic acceptance metrics differ from expanded_2 evidence"
            )
        paired[role] = dict(
            images=count,
            baseline_per_class=_metrics(result["baseline"]["curves"]),
            selected_per_class=_metrics(candidate["curves"]),
            dress_delta_pp=candidate["delta_pp"],
            supplements=candidate["supplements"],
            checks=checks,
            automatic_gate_passed=candidate["passed"],
        )
        evidence[str(path)] = sha256_file(path)

    pilot_path = study / "teacher_pilot/decision.json"
    pilot = read(pilot_path)
    teacher_model = pilot["winner"]
    if pilot.get("status") != "completed" or teacher_model not in MODELS:
        raise ValueError(
            "Semantic adoption requires the completed local teacher comparison"
        )
    teacher = pilot["candidates"][teacher_model]["identity"]
    teacher_source = Path("src/multimodal_ecommerce/semantic_tier_teacher.py")
    if (
        teacher.get("model") != teacher_model
        or not teacher.get("digest")
        or teacher.get("prompts") != list(PROMPTS)
        or teacher.get("options") != OPTIONS
        or teacher.get("schema") != SCHEMA
        or teacher.get("source_sha256") != sha256_file(teacher_source)
        or "vision" not in teacher.get("capabilities", [])
    ):
        raise ValueError(
            "Semantic teacher identity differs from its frozen prompts or model"
        )
    _verify(
        {str(study / "teacher_pilot/protocol.json"): pilot["protocol_sha256"]},
        evidence,
    )
    _verify(
        {
            str(study / "teacher_pilot" / (name.replace(":", "_") + ".json")): checksum
            for name, checksum in pilot["evidence"].items()
        },
        evidence,
    )
    for path in (
        CURRENT_HARD,
        decision_path,
        protocol_path,
        training_path,
        checkpoint,
        pilot_path,
        study / "feature_protocol.json",
        *SOURCE_FILES,
    ):
        evidence[str(path)] = sha256_file(path)
    return dict(
        schema_version=1,
        kind=SEMANTIC_KIND,
        selected_candidate=CANDIDATE,
        study_root=str(study),
        artifact_root=str(adopted),
        baseline_release=str(CURRENT_HARD),
        policy=dict(POLICY),
        adapter_checkpoint=str(checkpoint),
        teacher_model=teacher_model,
        teacher_identity=teacher,
        teacher_cache_root=str(adopted / "runtime_teacher"),
        automatic_adoption=False,
        historical_evaluation=dict(HISTORICAL),
        adoption=dict(
            basis="explicit_user_acceptance",
            user_request=user_request,
            automatic_gate_passed=False,
            minimum_new_precision=0.8,
            failed_checks=failed,
            paired_results=paired,
        ),
        evidence=evidence,
    )


def load_semantic_release(path=CURRENT_SEMANTIC):
    """Reject modified markers, source evidence and the old existing-only selection."""
    saved = read(path)
    adoption = saved.get("adoption")
    if (
        saved.get("schema_version") != 1
        or saved.get("kind") != SEMANTIC_KIND
        or not isinstance(adoption, dict)
        or Path(saved.get("study_root", "")).resolve() != STUDY_ROOT.resolve()
        or Path(saved.get("artifact_root", "")).resolve() != ARTIFACT_ROOT.resolve()
    ):
        raise ValueError("Invalid adopted semantic release")
    _fixed_policy(saved.get("policy"))
    _verify(saved.get("evidence"), {})
    if saved != release_entry(adoption.get("user_request")):
        raise ValueError(
            "Adopted semantic release differs from its frozen expanded_2 evidence"
        )
    return saved


class CurrentSemanticPredictor:
    """Reuse the exact V3 prediction algorithm with explicit user adoption receipts."""

    def __init__(self, path=CURRENT_SEMANTIC):
        self.release = load_semantic_release(path)
        self.predictor = V3Predictor(path)

    @property
    def last_supplemental(self):
        return self.predictor.last_supplemental

    def predict(self, image_path):
        prediction, receipt = self.predictor.predict(image_path)
        receipt = dict(receipt)
        semantic = dict(receipt["semantic_tiers_v3"])
        semantic["adoption"] = "explicit_user_acceptance"
        receipt["semantic_tiers_v3"] = semantic
        return prediction, receipt

    def close(self):
        self.predictor.close()
