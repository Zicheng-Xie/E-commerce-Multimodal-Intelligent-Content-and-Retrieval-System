"""Explicit image-only experimental entry and frozen-output recovery tests."""

from copy import deepcopy
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import module3_joint_predict as prediction
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.segmentation import sha256_file


def arrays():
    masks = np.zeros((2, 8, 10), bool)
    masks[0, :4, :3] = True
    masks[1, :, 6:] = True
    return dict(
        labels=np.array([1, 3]),
        scores=np.array([0.8, 0.6], np.float32),
        boxes=np.tile(np.array([0.0, 0.0, 10.0, 8.0], np.float32), (2, 1)),
        masks=masks,
        is_supplement=np.zeros(2, bool),
        source=np.array(["native", "native_dress"]),
        source_indices=np.arange(2),
        linked_baseline_indices=np.array([-1, -1]),
        region_indices=np.arange(2),
    )


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    root = tmp_path / "joint"
    root.mkdir()
    image = tmp_path / "pixels.jpg"
    image.write_bytes(
        b"actual image boundary bytes, pixels are stubbed in this unit test"
    )
    config_path = root / "config.json"
    for filename in ("current.json", "hard.json", "adapter.npz", "quality.pt"):
        (root / filename).write_bytes((filename + " immutable bytes").encode())
    config = dict(
        arms=["A", "B", "C"],
        admission_thresholds=[0.5, 0.7, 0.85],
        current_release=str(root / "current.json"),
        baseline_release=str(root / "hard.json"),
    )
    atomic_json(config_path, config)
    protocol = dict(
        config=config, input_sha256={str(config_path): sha256_file(config_path)}
    )
    atomic_json(root / "protocol.json", protocol)
    atomic_json(root / "benchmark.json", {"selected_device": "cpu"})
    atomic_json(root / "development_selection.json", {"candidate": "A", "passed": True})
    execution = dict(
        protocol_sha256=digest(protocol),
        benchmark_sha256=sha256_file(root / "benchmark.json"),
        sam_device="cpu",
        semantic_device="cpu",
        quality_device="cpu",
    )
    atomic_json(root / "execution_identity.json", execution)
    selected = dict(
        candidate="A",
        threshold=0.7,
        seed=42,
        protocol_id=digest(execution),
        selection_sha256=sha256_file(root / "development_selection.json"),
        checkpoint=str(root / "quality.pt"),
        checkpoint_sha256=sha256_file(root / "quality.pt"),
        lora_checkpoint=None,
        automatic_adoption=False,
    )
    atomic_json(root / "frozen_candidate.json", selected)
    release = dict(
        adapter_checkpoint=str(root / "adapter.npz"),
        baseline_release=str(root / "hard.json"),
        teacher_model="qwen3.5:9b-q8_0",
        teacher_identity={"frozen_teacher": True},
    )
    monkeypatch.setattr(prediction, "validate_protocol", lambda *a, **k: protocol)
    monkeypatch.setattr(prediction, "_release", lambda *a: release)
    monkeypatch.setattr(
        prediction, "TipCacheAdapter", SimpleNamespace(load=lambda p: "adapter")
    )
    monkeypatch.setattr(prediction, "load_quality", lambda p: "quality")
    return SimpleNamespace(
        root=root,
        config_path=config_path,
        image=image,
        config=config,
        protocol=protocol,
        execution=execution,
        selected=selected,
        release=release,
    )


def model(frozen):
    return prediction.JointQualityPredictor(frozen.root, frozen.config_path)


def attach_stages(instance, monkeypatch, *, fail=None):
    calls = []
    current = arrays()
    captured = dict(
        ids=np.array([0]),
        geometry=np.zeros((1, 36), np.float32),
        cached_fg=np.zeros((1, 1536), np.float32),
        raw_supplement_scores=np.array([0.4], np.float32),
    )

    def parent(image_path):
        assert isinstance(image_path, Path)
        calls.append("parent")
        return current, {"baseline_calls": {"dino": 1, "sam_encode": 1}}, captured

    def semantic(image_path, actual, evidence):
        assert actual is current and evidence is captured
        calls.append("semantic")
        return np.zeros((1, 2304), np.float32), {0: 0.1}, {"actual_fg_regions": 1}

    def capture(image_path, actual, evidence, semantics, margins):
        calls.append("capture")
        return dict(
            ids=np.array([0, 1]),
            branches=np.array(["G0", "G0"]),
            masks=current["masks"].copy(),
            boxes=current["boxes"].copy(),
            raw_supplement_scores={0: 0.4},
            x=np.zeros((2, 2596), np.float32),
        ), {"calls": {"dino": 0, "sam_encode": 0}}

    def judge(image_path, actual, ids, margins):
        calls.append("teacher")
        if fail:
            raise RuntimeError(fail)
        return {0: "dress"}, {"actual_new_teacher_prompts": 2}

    monkeypatch.setattr(instance, "_parent_prediction", parent)
    monkeypatch.setattr(instance, "_semantic", semantic)
    monkeypatch.setattr(instance, "_capture", capture)
    monkeypatch.setattr(instance, "_judge", judge)
    monkeypatch.setattr(
        prediction,
        "predict_quality",
        lambda ckpt, x: np.array([[0.9, 0.95, 0.8], [0.8, 0.9, 0.7]]),
    )
    return calls, current


def test_requires_frozen_candidate_before_any_model_load(tmp_path):
    with pytest.raises(ValueError, match="unique frozen"):
        prediction.JointQualityPredictor(tmp_path, tmp_path / "config.json")


def test_constructor_binds_protocol_execution_and_checkpoints(frozen):
    instance = model(frozen)
    assert instance.identity["adoption"] == "experiment_only"
    assert instance.arm == "A" and instance.threshold == 0.7
    assert instance.last_supplemental is None
    assert instance.teacher_root == frozen.root / "runtime_teacher"
    assert instance.identity["frozen_candidate_sha256"] == sha256_file(
        frozen.root / "frozen_candidate.json"
    )
    instance.close()


@pytest.mark.parametrize(
    "which,field,value",
    [
        ("frozen_candidate.json", "seed", 7),
        ("frozen_candidate.json", "candidate", "unselected"),
        ("frozen_candidate.json", "threshold", 0.6),
        ("frozen_candidate.json", "protocol_id", "different"),
        ("frozen_candidate.json", "checkpoint_sha256", "different"),
        ("frozen_candidate.json", "selection_sha256", "different"),
        ("frozen_candidate.json", "automatic_adoption", True),
        ("frozen_candidate.json", "lora_checkpoint", "unexpected.pt"),
        ("execution_identity.json", "protocol_sha256", "different"),
    ],
)
def test_changed_frozen_contract_rejected(frozen, which, field, value):
    path = frozen.root / which
    v = read(path)
    v[field] = value
    atomic_json(path, v)
    with pytest.raises(ValueError):
        model(frozen)


def test_cuda_execution_cannot_be_hidden_in_valid_execution_identity(frozen):
    execution = deepcopy(frozen.execution)
    execution["sam_device"] = "cuda"
    atomic_json(frozen.root / "execution_identity.json", execution)
    selected = read(frozen.root / "frozen_candidate.json")
    selected["protocol_id"] = digest(execution)
    atomic_json(frozen.root / "frozen_candidate.json", selected)
    with pytest.raises(ValueError, match="CPU/MPS"):
        model(frozen)


def test_c_branch_requires_hash_for_adapted_weights(frozen):
    path = frozen.root / "adapted.pt"
    path.write_bytes(b"adapter weights")
    selected = read(frozen.root / "frozen_candidate.json")
    selected.update(candidate="C", lora_checkpoint=str(path))
    atomic_json(frozen.root / "frozen_candidate.json", selected)
    with pytest.raises(ValueError, match="LoRA checkpoint hash"):
        model(frozen)
    selected["lora_checkpoint_sha256"] = sha256_file(path)
    atomic_json(frozen.root / "frozen_candidate.json", selected)
    instance = model(frozen)
    assert instance.arm == "C"
    path.write_bytes(b"different weights")
    with pytest.raises(ValueError, match="evidence changed"):
        instance._verify_files()


def test_pixel_only_stages_are_sequential_and_upper_lower_predictions_protected(
    frozen, monkeypatch
):
    instance = model(frozen)
    calls, current = attach_stages(instance, monkeypatch)
    before = {key: value.copy() for key, value in current.items()}
    formal, receipt = instance.predict(frozen.image)
    assert calls == ["parent", "semantic", "capture", "teacher"]
    assert len(formal["labels"]) == 3
    assert formal["labels"][-1] == 3 and formal["linked_baseline_indices"][-1] == 0
    assert formal["scores"][0] == before["scores"][0]
    np.testing.assert_array_equal(formal["masks"][0], before["masks"][0])
    np.testing.assert_array_equal(formal["boxes"][:2], before["boxes"])
    assert len(instance.last_supplemental["labels"]) == 0
    assert receipt["prediction_gt_used"] is False
    assert receipt["adoption"] == "experiment_only"
    assert receipt["actual_model_calls"]["teacher_prompts"] == 2
    assert (
        receipt["model_ownership"]
        == "parent_then_semantic_then_joint_capture_then_teacher"
    )
    for key in current:
        np.testing.assert_array_equal(current[key], before[key])


def test_runtime_failure_does_not_return_a_successful_fallback(frozen, monkeypatch):
    instance = model(frozen)
    attach_stages(instance, monkeypatch)
    instance.predict(frozen.image)
    assert instance.last_supplemental is not None
    attach_stages(instance, monkeypatch, fail="actual model error")
    with pytest.raises(RuntimeError, match="actual model error"):
        instance.predict(frozen.image)
    assert instance.last_supplemental is None


def test_changed_source_during_prediction_is_rejected(frozen, monkeypatch):
    instance = model(frozen)
    attach_stages(instance, monkeypatch)
    original = instance._capture

    def corrupt(*args):
        value = original(*args)
        (frozen.root / "quality.pt").write_bytes(b"modified mid inference")
        return value

    monkeypatch.setattr(instance, "_capture", corrupt)
    with pytest.raises(ValueError, match="evidence changed"):
        instance.predict(frozen.image)
    assert instance.last_supplemental is None


def test_changed_image_during_prediction_is_rejected(frozen, monkeypatch):
    instance = model(frozen)
    attach_stages(instance, monkeypatch)
    original = instance._judge

    def corrupt(*args):
        value = original(*args)
        frozen.image.write_bytes(b"changed pixels")
        return value

    monkeypatch.setattr(instance, "_judge", corrupt)
    with pytest.raises(ValueError, match="Image bytes changed"):
        instance.predict(frozen.image)


def test_closed_predictor_refuses_calls(frozen):
    instance = model(frozen)
    instance.close()
    with pytest.raises(RuntimeError, match="closed"):
        instance.predict(frozen.image)


def test_predict_interface_has_no_gt_cohort_or_policy_switch(frozen):
    assert tuple(
        inspect.signature(prediction.JointQualityPredictor.predict).parameters
    ) == ("self", "image_path")
    instance = model(frozen)
    with pytest.raises(TypeError):
        instance.predict(frozen.image, gt_labels=[3])


def test_no_positive_new_region_does_not_construct_teacher(frozen, monkeypatch):
    instance = model(frozen)

    def forbidden(*a, **k):
        raise AssertionError("No teacher model should be loaded")

    monkeypatch.setattr(prediction, "Teacher", forbidden)
    labels, receipt = instance._judge(frozen.image, arrays(), np.array([0]), {0: 0.0})
    assert labels == {}
    assert receipt["requested"] == [] and receipt["actual_new_teacher_prompts"] == 0


def test_teacher_uses_original_region_and_counts_new_vs_cached_prompts(
    frozen, monkeypatch
):
    instance = model(frozen)
    instance.teacher_root.mkdir()
    old_prompt = instance.teacher_root / "prompt_0.json"
    old_prompt.write_text("cached", encoding="utf-8")
    observed = []

    class FakeTeacher:
        identity = frozen.release["teacher_identity"]

        def __init__(self, model, root):
            assert root == instance.teacher_root

        def judge(self, image_path, mask, box):
            observed.append((image_path, mask.copy(), box.copy()))
            new = instance.teacher_root / "prompt_1.json"
            new.write_text("fresh", encoding="utf-8")
            return dict(
                label="dress",
                prompts=[
                    dict(receipt_path=str(p), receipt_sha256=sha256_file(p))
                    for p in (old_prompt, new)
                ],
            )

        def close(self):
            observed.append("closed")

    monkeypatch.setattr(prediction, "Teacher", FakeTeacher)
    current = arrays()
    labels, receipt = instance._judge(frozen.image, current, np.array([0]), {0: 0.1})
    assert labels == {0: "dress"}
    assert (
        receipt["actual_new_teacher_prompts"] == 1
        and receipt["cached_prompt_receipts"] == 1
    )
    assert receipt["refined_masks_rejudged"] is False
    np.testing.assert_array_equal(observed[0][1], current["masks"][0])
    assert observed[-1] == "closed"


def test_teacher_identity_failure_still_closes_model(frozen, monkeypatch):
    instance = model(frozen)
    closed = []

    class WrongTeacher:
        identity = {"different": True}

        def __init__(self, *args, **kwargs):
            pass

        def close(self):
            closed.append(True)

    monkeypatch.setattr(prediction, "Teacher", WrongTeacher)
    with pytest.raises(ValueError, match="Actual visual teacher"):
        instance._judge(frozen.image, arrays(), np.array([0]), {0: 0.1})
    assert closed == [True]


def test_directory_resume_reuses_only_complete_hash_matching_outputs(
    frozen, monkeypatch
):
    calls = []

    real = prediction.JointQualityPredictor

    # make must use the saved real class rather than recurse through the patched name.
    def instantiate(root, config):
        instance = real(root, config)
        stage_calls, _ = attach_stages(instance, monkeypatch)
        calls.append(stage_calls)
        return instance

    monkeypatch.setattr(prediction, "JointQualityPredictor", instantiate)
    out = frozen.root / "single-image"
    first = prediction.predict_to_directory(
        frozen.root, frozen.config_path, frozen.image, out
    )
    hashes = {
        p.name: sha256_file(p)
        for p in out.iterdir()
        if p.is_file() and p.name != "pipeline.lock"
    }
    second = prediction.predict_to_directory(
        frozen.root, frozen.config_path, frozen.image, out
    )
    assert first == second
    assert calls == [["parent", "semantic", "capture", "teacher"], []]
    assert {
        p.name: sha256_file(p)
        for p in out.iterdir()
        if p.is_file() and p.name != "pipeline.lock"
    } == hashes
    (out / "formal.npz").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="payload changed"):
        prediction.predict_to_directory(
            frozen.root, frozen.config_path, frozen.image, out
        )


def test_changed_image_cannot_reuse_old_output_directory(frozen, monkeypatch):
    real = prediction.JointQualityPredictor

    def instantiate(root, config):
        instance = real(root, config)
        attach_stages(instance, monkeypatch)
        return instance

    monkeypatch.setattr(prediction, "JointQualityPredictor", instantiate)
    out = frozen.root / "single-image"
    prediction.predict_to_directory(frozen.root, frozen.config_path, frozen.image, out)
    frozen.image.write_bytes(b"different image")
    with pytest.raises(ValueError, match="identity changed"):
        prediction.predict_to_directory(
            frozen.root, frozen.config_path, frozen.image, out
        )
