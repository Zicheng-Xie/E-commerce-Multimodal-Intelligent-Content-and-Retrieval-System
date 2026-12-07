"""Adopt expanded_2 explicitly without changing the frozen V3 prediction policy."""

from copy import deepcopy
import inspect
import sys

import numpy as np
from PIL import Image
import pytest

import module3_selected
from multimodal_ecommerce import module3_hard_release, module3_hard_runtime
from multimodal_ecommerce import module3_semantic_release as release
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import load_prediction
from multimodal_ecommerce.segmentation import sha256_file


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    study, adopted = tmp_path / "study", tmp_path / "adopted"
    study.mkdir()
    adopted.mkdir()
    baseline = tmp_path / "previous_hard.json"
    atomic_json(baseline, dict(kind=module3_hard_release.HARD_KIND))
    source = tmp_path / "frozen_source.py"
    source.write_text("VERSION = 1\n")
    monkeypatch.setattr(release, "CURRENT_HARD", baseline)
    monkeypatch.setattr(release, "STUDY_ROOT", study)
    monkeypatch.setattr(release, "ARTIFACT_ROOT", adopted)
    monkeypatch.setattr(release, "SOURCE_FILES", (source,))
    verified = []
    monkeypatch.setattr(release, "load_hard_release", verified.append)
    atomic_json(
        study / "protocol.json",
        dict(
            config={"baseline_release": str(baseline)},
            source_sha256={str(source): sha256_file(source)},
            input_sha256={str(baseline): sha256_file(baseline)},
        ),
    )
    checkpoint = study / "models/free.npz"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"fixed lightweight adapter")
    atomic_json(
        study / "training.json",
        dict(
            models={
                "free": dict(
                    checkpoint=str(checkpoint),
                    sha256=sha256_file(checkpoint),
                    metadata=dict(kind="tip_adapter", logit_columns=["dress", "other"]),
                )
            }
        ),
    )
    atomic_json(study / "feature_protocol.json", {"frozen": True})
    decision_rows = {}
    for role, count in release.COHORTS.items():
        replay = study / f"{role}_expanded.replay.jsonl"
        replay.write_text("{}\n")
        curves = {
            "per_class": {
                str(i): dict(ap=0.1 * i, ap50=0.2 * i, ap75=0.15 * i) for i in (1, 2, 3)
            }
        }
        checks = dict(
            protected_arrays_exact=True,
            dress_metrics_retained=True,
            new_precision=False,
        )
        candidate = dict(
            images=count,
            curves=curves,
            delta_pp=dict(ap=1.0, ap50=2.0, ap75=1.0),
            supplements=dict(predicted=10, correct=3, precision=0.3, new_precision=0.2),
            checks=checks,
            passed=False,
        )
        value = dict(
            role=role,
            images=count,
            identity=dict(
                arms={release.CANDIDATE: dict(release.POLICY)},
                models={"free": sha256_file(checkpoint)},
                source_sha256={str(source): sha256_file(source)},
                inputs={
                    str(study / "feature_protocol.json"): sha256_file(
                        study / "feature_protocol.json"
                    )
                },
            ),
            baseline={"curves": curves},
            candidates={release.CANDIDATE: candidate},
            replay_sha256=sha256_file(replay),
        )
        path = study / f"{role}_expanded.json"
        atomic_json(path, value)
        decision_rows[role] = dict(
            images=count,
            dress_delta_pp=candidate["delta_pp"],
            supplements=candidate["supplements"],
            failed_checks=["new_precision"],
            evidence_path=str(path),
            evidence_sha256=sha256_file(path),
        )
    pilot = study / "teacher_pilot"
    pilot.mkdir()
    model = release.MODELS[0]
    stats = pilot / (model.replace(":", "_") + ".json")
    atomic_json(stats, {"completed": True})
    atomic_json(pilot / "protocol.json", {"frozen": True})
    identity = dict(
        model=model,
        digest="installed-model-digest",
        prompts=list(release.PROMPTS),
        options=release.OPTIONS,
        schema=release.SCHEMA,
        source_sha256=sha256_file(
            release.Path("src/multimodal_ecommerce/semantic_tier_teacher.py")
        ),
        capabilities=["vision"],
    )
    atomic_json(
        pilot / "decision.json",
        dict(
            status="completed",
            winner=model,
            candidates={model: {"identity": identity}},
            protocol_sha256=sha256_file(pilot / "protocol.json"),
            evidence={model: sha256_file(stats)},
        ),
    )
    atomic_json(
        adopted / "user_decision.json",
        dict(
            schema_version=1,
            adoption_basis="explicit_user_acceptance",
            user_request="这个并入当前主线",
            selected_candidate=release.CANDIDATE,
            policy=dict(release.POLICY),
            automatic_gate_passed=False,
            previous_default=str(baseline),
            previous_default_sha256=sha256_file(baseline),
            historical_evaluation=release.HISTORICAL,
            frozen_experiment_sources_unchanged={str(source): sha256_file(source)},
            development_evidence=decision_rows,
        ),
    )
    # This is deliberately the incompatible old selection. The adopter must ignore it.
    atomic_json(
        study / "frozen_candidate.json",
        dict(
            selected_candidate="old_existing_only",
            policy=dict(release.POLICY, allow_new=False),
        ),
    )
    marker = tmp_path / "semantic_marker.json"
    return dict(
        study=study,
        adopted=adopted,
        baseline=baseline,
        source=source,
        checkpoint=checkpoint,
        marker=marker,
        verified=verified,
    )


def _write_marker(experiment):
    marker = release.release_entry("这个并入当前主线")
    atomic_json(experiment["marker"], marker)
    return marker


def test_marker_binds_expanded_policy_user_acceptance_and_failed_gates(experiment):
    saved = release.release_entry("这个并入当前主线")
    assert not experiment["marker"].exists()
    assert saved["kind"] == "module3_semantic_tiers"
    assert saved["selected_candidate"] == "expanded_2"
    assert saved["policy"] == release.POLICY and saved["policy"]["allow_new"] is True
    assert saved["teacher_cache_root"] == str(experiment["adopted"] / "runtime_teacher")
    assert saved["adoption"]["basis"] == "explicit_user_acceptance"
    assert saved["adoption"]["automatic_gate_passed"] is False
    assert all(
        not r["automatic_gate_passed"]
        for r in saved["adoption"]["paired_results"].values()
    )
    assert saved["historical_evaluation"] == release.HISTORICAL
    assert str(experiment["study"] / "frozen_candidate.json") not in saved["evidence"]
    assert all(
        "formal.json" not in key and "confirmation.json" not in key
        for key in saved["evidence"]
    )
    assert saved["evidence"][str(experiment["checkpoint"])] == sha256_file(
        experiment["checkpoint"]
    )
    assert experiment["verified"] == [experiment["baseline"]]


@pytest.mark.parametrize(
    "change",
    [
        "existing_only",
        "wrong_candidate",
        "teacher",
        "gate",
        "user_request",
        "cache_root",
        "history",
    ],
)
def test_loader_rejects_modified_marker_without_falling_back(experiment, change):
    saved = _write_marker(experiment)
    assert release.load_semantic_release(experiment["marker"]) == saved
    modified = deepcopy(saved)
    if change == "existing_only":
        modified["policy"]["allow_new"] = False
    elif change == "wrong_candidate":
        modified["selected_candidate"] = "expanded_4"
    elif change == "teacher":
        modified["teacher_identity"]["digest"] = "other digest"
    elif change == "gate":
        modified["adoption"]["automatic_gate_passed"] = True
    elif change == "user_request":
        modified["adoption"]["user_request"] = "invented acceptance"
    elif change == "cache_root":
        modified["teacher_cache_root"] = "old_experiment_cache"
    else:
        modified["historical_evaluation"]["formal_5000"] = "passed"
    atomic_json(experiment["marker"], modified)
    with pytest.raises(ValueError):
        release.load_semantic_release(experiment["marker"])


@pytest.mark.parametrize("which", ["source", "checkpoint", "evaluation", "decision"])
def test_loader_rejects_changed_evidence(experiment, which):
    _write_marker(experiment)
    paths = dict(
        source=experiment["source"],
        checkpoint=experiment["checkpoint"],
        evaluation=experiment["study"] / "development_expanded.json",
        decision=experiment["adopted"] / "user_decision.json",
    )
    paths[which].write_text("changed")
    with pytest.raises(ValueError, match="evidence changed"):
        release.load_semantic_release(experiment["marker"])


def test_generation_rejects_incompatible_original_arm_and_invented_user_request(
    experiment,
):
    with pytest.raises(ValueError, match="recorded user decision"):
        release.release_entry("not the user's instruction")
    path = experiment["study"] / "development_expanded.json"
    value = read(path)
    value["identity"]["arms"]["expanded_2"]["allow_new"] = False
    atomic_json(path, value)
    with pytest.raises(ValueError, match="expanded_2 policy"):
        release.release_entry("这个并入当前主线")


def _prediction():
    return dict(
        labels=np.array([1]),
        scores=np.array([0.6], np.float32),
        boxes=np.array([[0, 0, 4, 4]], np.float32),
        masks=np.ones((1, 4, 4), bool),
        source=np.array(["native"]),
        is_supplement=np.array([False]),
        linked_baseline_indices=np.array([-1]),
        source_indices=np.array([0]),
        region_indices=np.array([0]),
    )


def _mock_runtime(monkeypatch, marker):
    formal = _prediction()
    side = {k: v.copy() for k, v in formal.items()}
    side.update(
        labels=np.array([3]),
        is_supplement=np.array([True]),
        linked_baseline_indices=np.array([0]),
        source=np.array(["semantic_v3"]),
    )
    receipt = {
        "semantic_tiers_v3": dict(
            adoption="experiment_only", decisions=[dict(decision="supplemental")]
        ),
        "wall_seconds": 1.0,
    }
    calls = []

    class Parent:
        def __init__(self, path):
            assert path == marker
            self.last_supplemental = side

        def predict(self, image_path):
            calls.append(image_path)
            return formal, receipt

        def close(self):
            calls.append("close")

    monkeypatch.setattr(release, "V3Predictor", Parent)
    return formal, side, receipt, calls


def test_adopted_wrapper_changes_receipt_only_and_keeps_pixels_only_interface(
    experiment, monkeypatch
):
    _write_marker(experiment)
    formal, side, original_receipt, calls = _mock_runtime(
        monkeypatch, experiment["marker"]
    )
    predictor = release.CurrentSemanticPredictor(experiment["marker"])
    prediction, receipt = predictor.predict("only-an-image.png")
    assert prediction is formal and predictor.last_supplemental is side
    assert receipt["semantic_tiers_v3"]["adoption"] == "explicit_user_acceptance"
    assert original_receipt["semantic_tiers_v3"]["adoption"] == "experiment_only"
    assert (
        receipt["semantic_tiers_v3"]["decisions"]
        is original_receipt["semantic_tiers_v3"]["decisions"]
    )
    assert list(
        inspect.signature(release.CurrentSemanticPredictor.predict).parameters
    ) == ["self", "image_path"]
    predictor.close()
    assert calls == ["only-an-image.png", "close"]


def test_public_cli_prefers_semantic_and_preserves_sidecar_and_overwrite_guard(
    experiment, monkeypatch, tmp_path
):
    marker = _write_marker(experiment)
    formal, side, _, calls = _mock_runtime(monkeypatch, experiment["marker"])
    monkeypatch.setattr(release, "CURRENT_SEMANTIC", experiment["marker"])
    image = tmp_path / "image.png"
    Image.new("RGB", (4, 4)).save(image)
    monkeypatch.setattr(sys, "argv", ["selected", str(image)])
    module3_selected.main()
    output = experiment["adopted"] / "predictions"
    (path,) = output.glob("*.npz")
    receipt = read(path.with_suffix(".json"))
    supplemental = output / receipt["supplemental"]["path"]
    assert receipt["adoption"] == marker["adoption"]
    assert (
        receipt["timing"]["semantic_tiers_v3"]["adoption"] == "explicit_user_acceptance"
    )
    assert receipt["gt_used"] is False
    assert receipt["prediction_sha256"] == sha256_file(path)
    assert receipt["supplemental"]["prediction_sha256"] == sha256_file(supplemental)
    for key in formal:
        np.testing.assert_array_equal(load_prediction(path)[key], formal[key])
        np.testing.assert_array_equal(load_prediction(supplemental)[key], side[key])
    path.unlink()
    path.with_suffix(".json").unlink()
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        module3_selected.main()
    assert calls == [str(image), "close", "close"]


def test_public_cli_explicit_hard_config_still_bypasses_new_default(
    experiment, monkeypatch, tmp_path
):
    _write_marker(experiment)
    monkeypatch.setattr(release, "CURRENT_SEMANTIC", experiment["marker"])
    calls = []
    prediction = _prediction()

    class Previous:
        def __init__(self, path):
            assert path == experiment["baseline"]
            self.release = dict(
                selected_candidate="old_hard",
                adoption={"basis": "previous_user_acceptance"},
            )

        def predict(self, path):
            calls.append(path)
            return prediction, {}

        def close(self):
            calls.append("close")

    monkeypatch.setattr(module3_hard_runtime, "HardVerifierPredictor", Previous)
    monkeypatch.setattr(
        release,
        "CurrentSemanticPredictor",
        lambda _: pytest.fail("Explicit old config cannot use semantic runtime"),
    )
    image, output = tmp_path / "image.png", tmp_path / "old_outputs"
    Image.new("RGB", (4, 4)).save(image)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "selected",
            str(image),
            "--config",
            str(experiment["baseline"]),
            "--output",
            str(output),
        ],
    )
    module3_selected.main()
    assert calls == [str(image), "close"]
    assert len(list(output.glob("*.npz"))) == 1
    assert not (output / "supplemental").exists()


def test_invalid_semantic_default_fails_instead_of_using_old_config(
    experiment, monkeypatch, tmp_path
):
    value = _write_marker(experiment)
    value["policy"]["allow_new"] = False
    atomic_json(experiment["marker"], value)
    monkeypatch.setattr(release, "CURRENT_SEMANTIC", experiment["marker"])
    monkeypatch.setattr(
        module3_hard_runtime,
        "HardVerifierPredictor",
        lambda _: pytest.fail("Invalid default must not silently fall back"),
    )
    image = tmp_path / "image.png"
    Image.new("RGB", (4, 4)).save(image)
    monkeypatch.setattr(sys, "argv", ["selected", str(image)])
    with pytest.raises(ValueError, match="expanded_2 policy"):
        module3_selected.main()


@pytest.mark.parametrize("changed", ["config", "image"])
def test_semantic_cli_rejects_mid_inference_input_or_config_changes(
    experiment, monkeypatch, tmp_path, changed
):
    _write_marker(experiment)
    _, _, _, calls = _mock_runtime(monkeypatch, experiment["marker"])
    original_predict = release.V3Predictor.predict
    monkeypatch.setattr(release, "CURRENT_SEMANTIC", experiment["marker"])
    image = tmp_path / "image.png"
    Image.new("RGB", (4, 4)).save(image)

    def mutate(self, image_path):
        result = original_predict(self, image_path)
        if changed == "config":
            value = read(experiment["marker"])
            value["adoption"]["user_request"] = "changed during model execution"
            atomic_json(experiment["marker"], value)
        else:
            Image.new("RGB", (4, 4), (220, 20, 20)).save(image)
        return result

    monkeypatch.setattr(release.V3Predictor, "predict", mutate)
    monkeypatch.setattr(sys, "argv", ["selected", str(image)])
    with pytest.raises(ValueError, match="changed during inference"):
        module3_selected.main()
    assert not (experiment["adopted"] / "predictions").exists()
    assert calls == [str(image), "close"]
