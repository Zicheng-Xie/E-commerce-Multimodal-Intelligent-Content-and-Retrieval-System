"""The gain decision follows U2 and only edits category 2 mask pixels."""

import threading

import numpy as np
import pytest

import module3_lower_selective_runtime as runtime


def test_runtime_is_image_only_and_keeps_protected_outputs(monkeypatch, tmp_path):
    p = dict(
        labels=np.array([1, 2, 3]),
        scores=np.array([0.5, 0.7, 0.9], np.float32),
        boxes=np.array([[0, 0, 10, 10]] * 3, np.float32),
        masks=np.ones((3, 10, 10), bool),
    )

    class FeatureHolder:
        last_features = dict(ids=np.array([0, 1]), x=np.zeros((2, 2596), np.float32))

    class Base:
        predictor = FeatureHolder()
        last_supplemental = {"unchanged": True}

        def predict(self, path):
            assert path == "image.png"
            return p, {}

        def close(self):
            pass

    class Native:
        def __init__(self, c):
            pass

        def predict(self, path, lower):
            assert lower["labels"].tolist() == [2]
            out = dict(lower, masks=lower["masks"].copy())
            out["masks"][:, 0] = False
            return out, {"prediction_GT_used": False}

        def close(self):
            pass

    model = runtime.LowerSelectivePredictor.__new__(runtime.LowerSelectivePredictor)
    model.root = tmp_path
    model.protocol = {"config": {"native_refiner_config": "fixture"}}
    model.execution = {}
    model.frozen = {"variant": "B2", "threshold": 0.7}
    model.checkpoint = tmp_path / "weights.pt"
    model.base = Base()
    model._lock = threading.Lock()
    monkeypatch.setattr(model, "_verify", lambda: None)
    monkeypatch.setattr(runtime, "read", lambda path: {})
    monkeypatch.setattr(runtime, "NativeUpperLowerRefiner", Native)
    monkeypatch.setattr(
        runtime, "predict", lambda checkpoint, x: np.array([0.9], np.float32)
    )
    out, receipt = model.predict("image.png")
    np.testing.assert_array_equal(out["masks"][[0, 2]], p["masks"][[0, 2]])
    assert not out["masks"][1, 0].any()
    for k in ("labels", "scores", "boxes"):
        assert out[k] is p[k]
    assert model.last_supplemental is model.base.last_supplemental
    assert (
        receipt["decisions"]["accept"] == [True]
        and receipt["prediction_GT_used"] is False
    )
    with pytest.raises(TypeError):
        model.predict("image.png", GT=[1])
