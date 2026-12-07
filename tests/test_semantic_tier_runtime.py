"""Verify V3 sequential ownership, provenance and semantic fallback without models."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from multimodal_ecommerce import semantic_tier_runtime as runtime
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import load_prediction
from multimodal_ecommerce.semantic_tier_teacher import TeacherError
from multimodal_ecommerce.segmentation import sha256_file

POLICY = dict(
    head="semantic", alpha=1.0, beta=1.0, threshold=0.03, cap=4, allow_new=True
)


def _prediction():
    masks = np.zeros((6, 12, 12), bool)
    masks[0, :4, :4] = masks[4, :4, :4] = True
    masks[1, 4:8, :4] = masks[5, 4:8, :4] = True
    masks[2, :5, 7:11] = True
    masks[3, 7:11, 7:11] = True
    return dict(
        labels=np.array([1, 2, 1, 3, 3, 3]),
        masks=masks,
        boxes=np.array(
            [
                [0, 0, 4, 4],
                [0, 4, 4, 8],
                [7, 0, 11, 5],
                [7, 7, 11, 11],
                [0, 0, 4, 4],
                [0, 4, 4, 8],
            ],
            np.float32,
        ),
        scores=np.array([0.3, 0.4, 0.5, 0.9, 0.7, 0.6], np.float32),
        is_supplement=np.array([False] * 4 + [True] * 2),
        source=np.array(["native"] * 4 + ["dual_clip_agreement", "hard_verifier"]),
        source_indices=np.array([0, 1, 2, 3, 0, 1]),
        linked_baseline_indices=np.array([-1] * 4 + [0, 1]),
        region_indices=np.array([0, 1, 2, 3, 0, 1]),
    )


def _setup(
    tmp_path, monkeypatch, *, teacher_error=False, semantic_error=False, policy=None
):
    events = []
    image = tmp_path / "image.png"
    Image.new("RGB", (12, 12)).save(image)
    baseline = tmp_path / "baseline.json"
    atomic_json(baseline, dict(existing="frozen"))
    config = tmp_path / "config.json"
    value = dict(
        baseline_release=str(baseline),
        policy=policy or POLICY,
        teacher_model=runtime.MODELS[0],
        teacher_cache_root=str(tmp_path / "teacher"),
        evidence={str(baseline): sha256_file(baseline)},
    )
    atomic_json(config, value)
    monkeypatch.setattr(runtime, "CURRENT_HARD", baseline)
    monkeypatch.setattr(runtime, "load_hard_release", lambda _: {"frozen": True})
    monkeypatch.setattr(
        runtime, "supplement_scores", lambda *_: np.array([0.7, 0.6, 0.55], np.float32)
    )
    original = _prediction()

    class Parent:
        def __init__(self, _path):
            events.append("parent_init")
            self.predictor = SimpleNamespace(
                infer=SimpleNamespace(combine=lambda *_: None, dress=None)
            )

        def predict(self, path):
            assert Path(path) == image
            events.append("parent_predict")
            self.predictor.infer.combine(
                {},
                {},
                np.zeros((4, 36)),
                np.arange(3),
                np.zeros((3, 1024)),
                np.zeros((3, 1536)),
            )
            return deepcopy(original), {"baseline_calls": {"dino": 1, "sam": 1}}

        def close(self):
            events.append("parent_close")

    class Encoder:
        def __init__(self):
            assert "parent_close" in events
            events.append("encoder_init")
            self.identity = {"frozen": True}

        def encode(self, path, masks, boxes, cached_fg):
            assert Path(path) == image and len(masks) == 3
            assert cached_fg.shape == (3, 1536)
            events.append("encoder_encode")
            if semantic_error:
                raise RuntimeError("native encoding failed")
            return dict(
                features=np.ones((3, 2304), np.float32),
                scores=np.array(
                    [
                        [0.4, 0.3, 0.2, 0.1, 0.1, 0.1],
                        [0.4, 0.4, 0.1, 0.1, 0.1, 0.1],
                        [0.1, 0.1, 0.5, 0.2, 0.2, 0.2],
                    ],
                    np.float32,
                ),
                margin=np.array([-0.2, -0.3, 0.3], np.float32),
                cache_parity={"checked": 3},
                cached_fg_reused=False,
                roi_boxes=boxes.copy(),
            )

        def text_bank(self):
            return {"text_sha256": "frozen-bank"}

        def close(self):
            events.append("encoder_close")

    class Judge:
        def __init__(self, model, root):
            assert "encoder_close" in events
            events.append("teacher_init")
            self.identity = {"digest": "frozen-teacher"}

        def judge(self, path, mask, box):
            events.append("teacher_judge")
            if teacher_error:
                raise TeacherError("local teacher failed")
            label = "non_dress" if box[0] == 0 else "dress"
            return dict(label=label, source={"image_only": True}, responses=[{}, {}])

        def close(self):
            events.append("teacher_close")

    monkeypatch.setattr(runtime, "HardVerifierPredictor", Parent)
    monkeypatch.setattr(runtime, "SemanticEncoder", Encoder)
    monkeypatch.setattr(runtime, "Teacher", Judge)
    return image, config, original, events


def test_runtime_releases_models_in_order_and_protects_original_predictions(
    tmp_path, monkeypatch
):
    image, config, old, events = _setup(tmp_path, monkeypatch)
    predictor = runtime.V3Predictor(config)
    assert events == []
    formal, receipt = predictor.predict(image)
    assert events == [
        "parent_init",
        "parent_predict",
        "parent_close",
        "encoder_init",
        "encoder_encode",
        "encoder_close",
        "teacher_init",
        "teacher_judge",
        "teacher_judge",
        "teacher_close",
    ]
    for name, values in old.items():
        np.testing.assert_array_equal(formal[name][:5], values[:5])
    assert formal["linked_baseline_indices"][-1] == 2
    assert formal["scores"][-1] == np.float32(0.55)
    np.testing.assert_array_equal(formal["masks"][-1], old["masks"][2])
    side = predictor.last_supplemental
    np.testing.assert_array_equal(side["masks"], old["masks"][[5]])
    audit = receipt["semantic_tiers_v3"]
    assert audit["teacher"]["requested"] == [1, 2]
    assert audit["teacher"]["unrequested"] == [0]
    assert audit["gt_used"] is False
    predictor.close()
    with pytest.raises(RuntimeError, match="closed"):
        predictor.predict(image)


def test_teacher_failure_keeps_current_hard_row_and_defers_new_candidate(
    tmp_path, monkeypatch
):
    image, config, old, _ = _setup(tmp_path, monkeypatch, teacher_error=True)
    predictor = runtime.V3Predictor(config)
    formal, receipt = predictor.predict(image)
    for name, values in old.items():
        np.testing.assert_array_equal(formal[name], values)
    assert predictor.last_supplemental["linked_baseline_indices"].tolist() == [2]
    assert len(receipt["semantic_tiers_v3"]["teacher"]["failures"]) == 2
    hard = next(
        e for e in receipt["semantic_tiers_v3"]["decisions"] if e["kind"] == "existing"
    )
    assert hard["reason"] == "evidence_failed_retain_current"


def test_semantic_only_keeps_exact_encoder_margin_at_strict_threshold(
    tmp_path, monkeypatch
):
    image, config, _, _ = _setup(tmp_path, monkeypatch)
    native_margin = np.float32(0.029999999329447746)
    original = runtime.SemanticEncoder.encode

    def boundary(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        result["scores"][2] = [0.0200112518, 0.01, 0.0500112511, 0, 0, 0]
        result["margin"][2] = native_margin
        return result

    monkeypatch.setattr(runtime.SemanticEncoder, "encode", boundary)
    predictor = runtime.V3Predictor(config)
    _, receipt = predictor.predict(image)
    review = receipt["semantic_tiers_v3"]
    event = next(e for e in review["decisions"] if e["native_index"] == 2)
    assert event["margin"] == float(native_margin)
    assert event["decision"] == "supplemental"
    assert review["teacher"]["requested"] == [1]


def test_encoder_failure_records_fallback_and_does_not_load_teacher(
    tmp_path, monkeypatch
):
    image, config, old, events = _setup(tmp_path, monkeypatch, semantic_error=True)
    predictor = runtime.V3Predictor(config)
    formal, receipt = predictor.predict(image)
    for name, values in old.items():
        np.testing.assert_array_equal(formal[name], values)
    assert "teacher_init" not in events
    assert "encoder_close" in events
    assert (
        receipt["semantic_tiers_v3"]["teacher"]["status"]
        == "semantic_failed_no_teacher_call"
    )


def test_allow_new_false_only_reviews_existing_hard_additions(tmp_path, monkeypatch):
    policy = dict(POLICY, allow_new=False, cap=2)
    image, config, old, _ = _setup(tmp_path, monkeypatch, policy=policy)
    predictor = runtime.V3Predictor(config)
    formal, receipt = predictor.predict(image)
    assert receipt["semantic_tiers_v3"]["teacher"]["requested"] == [1]
    assert len(formal["labels"]) == len(old["labels"]) - 1
    assert predictor.last_supplemental["linked_baseline_indices"].tolist() == [1]


def test_evidence_and_config_change_are_rejected_before_model_loading(
    tmp_path, monkeypatch
):
    image, config, _, events = _setup(tmp_path, monkeypatch)
    predictor = runtime.V3Predictor(config)
    modified = read(config)
    modified["policy"]["threshold"] = 0.06
    atomic_json(config, modified)
    with pytest.raises(ValueError, match="configuration changed"):
        predictor.predict(image)
    assert events == []
    Path(modified["baseline_release"]).write_text("changed")
    with pytest.raises(ValueError, match="evidence changed"):
        runtime.V3Predictor(config)


@pytest.mark.parametrize(
    "change",
    [
        {"head": "other"},
        {"cap": 3},
        {"threshold": None},
        {"alpha": "1"},
        {"beta": 0},
        {"allow_new": 1},
    ],
)
def test_invalid_policy_fails_before_loading_models(tmp_path, monkeypatch, change):
    _, config, _, events = _setup(tmp_path, monkeypatch, policy=dict(POLICY, **change))
    with pytest.raises(ValueError):
        runtime.V3Predictor(config)
    assert not events


def test_explicit_cli_writes_formal_and_supplemental_with_receipts(
    tmp_path, monkeypatch
):
    import module3_semantic_v3_predict as cli
    import sys

    image, config, _, _ = _setup(tmp_path, monkeypatch)
    output = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        ["v3", "--config", str(config), "--output", str(output), str(image)],
    )
    cli.main()
    (formal,) = output.glob("*.npz")
    receipt = read(formal.with_suffix(".json"))
    side = output / receipt["supplemental"]["path"]
    assert side.parent == output / "supplemental"
    assert receipt["gt_used"] is False
    assert receipt["prediction_sha256"] == sha256_file(formal)
    assert receipt["supplemental"]["prediction_sha256"] == sha256_file(side)
    assert len(load_prediction(side)["labels"]) == 1
    with pytest.raises(ValueError, match="overwrite"):
        cli.main()
