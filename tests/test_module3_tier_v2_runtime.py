"""Verify conditional crop scoring and the optional image-only runtime."""

import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from multimodal_ecommerce import module3_tier_v2_runtime as runtime
from multimodal_ecommerce.dress_inference import atomic_json


def _prediction():
    masks = np.zeros((4, 8, 8), dtype=bool)
    masks[0, :, :3] = masks[2, :, :3] = True
    masks[1, :, 5:] = masks[3, :, 5:] = True
    return dict(
        labels=np.array([1, 2, 3, 3]),
        scores=np.array([0.8, 0.6, 0.3, 0.4], dtype=np.float32),
        boxes=np.array([[0, 0, 3, 8], [5, 0, 8, 8]] * 2, dtype=np.float32),
        masks=masks,
        source=np.array(["native", "native", "hard_verifier", "hard_verifier"]),
        is_supplement=np.array([False, False, True, True]),
        linked_baseline_indices=np.array([-1, -1, 0, 1]),
        region_indices=np.array([0, 1, 0, 1]),
    )


class _Encoder:
    def __init__(self, width, values):
        self.width, self.values = width, values
        self.calls = []

    def encode_view(self, image, masks, boxes, view):
        self.calls.append((view, masks.copy(), boxes.copy()))
        assert image.size == (8, 8)
        return np.full((len(boxes), self.width), self.values[view], np.float32)

    def view_identity(self, view):
        return {"view": view, "frozen": True}


def test_scorer_rebuilds_all_head_inputs_without_changing_geometry(tmp_path):
    image = tmp_path / "image.png"
    Image.new("RGB", (8, 8)).save(image)
    current = _prediction()
    before = {k: v.copy() for k, v in current.items()}
    geometry = np.arange(72, dtype=np.float32).reshape(2, 36)
    ids = np.array([1, 0], dtype=np.int64)
    first = _Encoder(4, dict(v0=0.1, v1=0.2, v2=0.3))
    second = _Encoder(6, dict(v0=0.4, v1=0.5, v2=0.6))
    hard_inputs = []

    def fused(values):
        np.testing.assert_array_equal(values[:, :36], geometry[ids])
        assert values.shape == (2, 40)
        return values[:, 36]

    def hard(values):
        assert values.shape == (2, 56)
        np.testing.assert_array_equal(values[:, :36], geometry[ids])
        hard_inputs.append(values.copy())
        return values[:, 36] + 0.1 * values[:, 40]

    scorer = runtime.TierV2Scorer(
        {},
        SimpleNamespace(predict_proba=fused),
        SimpleNamespace(predict_proba=lambda values: values[:, 0]),
        SimpleNamespace(predict_proba=hard),
    )
    scorer.encoders = dict(openclip=first, fgclip2=second)
    values = scorer.score_views(image, current, ids, geometry, include_v0=True)
    np.testing.assert_allclose(values, [[0.14, 0.25, 0.36]] * 2, atol=1e-7)
    np.testing.assert_array_equal(hard_inputs[0][:, -8:], hard_inputs[2][:, -8:])
    assert [value[0] for value in first.calls] == ["v0", "v1", "v2"]
    np.testing.assert_array_equal(first.calls[0][1], current["masks"][ids])
    for key in current:
        np.testing.assert_array_equal(current[key], before[key])
    assert scorer.last_record["visual_view_calls"] == 6
    assert scorer.last_record["visual_crop_inputs"] == 24
    assert (
        scorer.last_record["detector_calls"]
        == scorer.last_record["segmenter_calls"]
        == 0
    )
    scorer.close()
    assert scorer.encoders is None


def test_scorer_empty_and_bad_indices_do_not_load_models(tmp_path, monkeypatch):
    scorer = runtime.TierV2Scorer({}, None, None, None)
    monkeypatch.setattr(
        scorer, "_load_encoders", lambda: pytest.fail("Unexpected load")
    )
    current = _prediction()
    geometry = np.zeros((2, 36), np.float32)
    assert scorer.score_views(
        tmp_path / "unused.png", current, np.empty(0, np.int64), geometry
    ).shape == (0, 2)
    for indices in (np.array([0, 0]), np.array([-1]), np.array([2]), np.array([0.5])):
        with pytest.raises(ValueError, match="align"):
            scorer.score_views(tmp_path / "unused.png", current, indices, geometry)


def _runtime_fixture(tmp_path, monkeypatch, *, fail=False):
    config = tmp_path / "experiment.json"
    atomic_json(
        config,
        dict(
            baseline_release=str(runtime.CURRENT_HARD),
            policy=dict(penalty=0.0, cutoff=0.50),
            experimental=True,
        ),
    )
    prediction = _prediction()
    calls = []
    geometry = np.zeros((2, 36), np.float32)
    ids = np.array([0, 1])

    def old_combine(*args):
        return prediction

    head = SimpleNamespace(threshold=0.5, predict_proba=lambda _: np.array([0.7, 0.2]))

    class Parent:
        def __init__(self, path):
            assert Path(path) == runtime.CURRENT_HARD
            self.verifier = object()
            self.predictor = SimpleNamespace(
                infer=SimpleNamespace(
                    combine=old_combine,
                    guard=SimpleNamespace(config={}),
                    fusion_model=head,
                    fg_model=head,
                    encoders={},
                )
            )

        def predict(self, path):
            calls.append(("parent", path))
            self.predictor.infer.combine(
                prediction,
                prediction,
                geometry,
                ids,
                np.zeros((2, 4)),
                np.zeros((2, 6)),
            )
            return prediction, dict(
                hard_verifier=dict(
                    decisions=[
                        dict(native_index=0, action="added", probability=0.90),
                        dict(native_index=1, action="added", probability=0.65),
                    ]
                )
            )

        def close(self):
            calls.append(("parent_close", None))

    class Scorer:
        def __init__(self, *args):
            self.last_record = dict(visual_view_calls=4)

        def attach_encoders(self, encoders):
            calls.append(("borrow", encoders))

        def score_views(self, path, current, indices, original_geometry):
            calls.append(("review", indices.tolist()))
            assert path == "image-only.png"
            assert current is prediction
            np.testing.assert_array_equal(original_geometry, geometry)
            if fail:
                raise OSError("temporary crop failure")
            return np.array([[0.10, 0.20]])

        def close(self):
            calls.append(("scorer_close", None))

    monkeypatch.setattr(runtime, "HardVerifierPredictor", Parent)
    monkeypatch.setattr(runtime, "TierV2Scorer", Scorer)
    return runtime.TierV2Predictor(config), prediction, calls, old_combine


def test_runtime_reviews_only_unsupported_or_middle_candidates(tmp_path, monkeypatch):
    predictor, before, calls, original_callback = _runtime_fixture(
        tmp_path, monkeypatch
    )
    formal, record = predictor.predict("image-only.png")
    assert ("review", [1]) in calls
    for key, values in before.items():
        np.testing.assert_array_equal(formal[key], values[:3])
        np.testing.assert_array_equal(predictor.last_supplemental[key], values[3:])
    audit = record["supplement_tiers_v2"]["decisions"]
    assert [event["reason"] for event in audit] == [
        "high_confidence_supported",
        "review_below_cutoff",
    ]
    assert record["supplement_tiers_v2"]["gt_used"] is False
    assert list(inspect.signature(runtime.TierV2Predictor.predict).parameters) == [
        "self",
        "image_path",
    ]
    predictor.close()
    predictor.close()
    assert predictor.infer.combine is original_callback
    assert calls.count(("parent_close", None)) == 1
    assert predictor.last_supplemental is None
    with pytest.raises(RuntimeError, match="closed"):
        predictor.predict("image-only.png")


def test_runtime_keeps_current_decision_when_conditional_review_fails(
    tmp_path, monkeypatch
):
    predictor, before, calls, _ = _runtime_fixture(tmp_path, monkeypatch, fail=True)
    formal, record = predictor.predict("image-only.png")
    for key, values in before.items():
        np.testing.assert_array_equal(formal[key], values)
    assert len(predictor.last_supplemental["labels"]) == 0
    event = record["supplement_tiers_v2"]["decisions"][1]
    assert event["reason"] == "review_failed"
    assert "temporary crop failure" in event["review_error"]
    predictor.close()
