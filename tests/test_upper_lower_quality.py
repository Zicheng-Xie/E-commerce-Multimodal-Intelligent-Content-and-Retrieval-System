"""Contracts for class targets, hard weighting, exact resume and protected dress."""

from pathlib import Path
import json
import threading

import numpy as np
import pytest
import torch

from multimodal_ecommerce.upper_lower_quality import (
    fit,
    predict,
    rescore,
    targets,
)


class Guard:
    def atomic_torch(self, path, value):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(value, path)

    def atomic_json(self, path, value):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(value))


def sample():
    r = np.random.default_rng(4)
    x = r.normal(size=(17, 6)).astype(np.float32)
    y, h = targets(np.linspace(0, 1, 17)[:, None], [1], 1)
    cx = r.normal(3, 1, size=(7, 6)).astype(np.float32)
    cy, _ = targets(np.linspace(0, 1, 7)[:, None], [1], 1)
    settings = dict(
        threads=1,
        epochs=4,
        batch_size=4,
        hidden_dim=4,
        learning_rate=0.01,
        weight_decay=0.0001,
    )
    return x, y, h, cx, cy, settings


def test_class_targets_and_wrong_class_hard_negatives():
    v = [
        [0.99, 0.3, 0],
        [0.1, 0.5, 0],
        [0.2, 0.75, 0],
        [0.9, 0, 0],
        [0, 0, 0.8],
        [0, 0, 0],
    ]
    y, h = targets(v, [1, 2, 3], 2)
    np.testing.assert_allclose(
        y, [[0.3, 0, 0], [0.5, 1, 0], [0.75, 1, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
    )
    assert h.tolist() == [True, False, False, True, True, False]
    assert targets(np.empty((2, 0)), [], 1)[0].shape == (2, 3)
    with pytest.raises(ValueError):
        targets(v, [1, 2, 3], 3)


def test_resume_is_parameter_exact_and_normalization_is_train_only(tmp_path):
    x, y, h, cx, cy, settings = sample()
    g = Guard()
    a, b = tmp_path / "continuous.pt", tmp_path / "resumed.pt"
    fit(x, y, h, cx, cy, a, settings, 42, 2.0, {"scope": "train"}, g)
    assert (
        fit(
            x,
            y,
            h,
            cx,
            cy,
            b,
            settings,
            42,
            2.0,
            {"scope": "train"},
            g,
            stop_after_updates=7,
        )["status"]
        == "interrupted"
    )
    fit(x, y, h, cx, cy, b, settings, 42, 2.0, {"scope": "train"}, g)
    pa, pb = [torch.load(p, weights_only=False) for p in (a, b)]
    for k in pa["model"]:
        assert torch.equal(pa["model"][k], pb["model"][k])
    np.testing.assert_allclose(pa["mean"].numpy(), x.mean(0), atol=1e-7)
    np.testing.assert_array_equal(predict(a, cx), predict(b, cx))
    assert np.all(predict(a, cx)[:, 2] <= predict(a, cx)[:, 1])
    with pytest.raises(ValueError):
        fit(x + 1, y, h, cx, cy, b, settings, 42, 2.0, {"scope": "train"}, g)
    # Crash after completed checkpoint but before receipt must still recover.
    b.with_suffix(".json").unlink()
    assert (
        fit(x, y, h, cx, cy, b, settings, 42, 2.0, {"scope": "train"}, g)["status"]
        == "complete"
    )


def test_hard_negative_weight_changes_actual_training(tmp_path):
    x, y, h, cx, cy, settings = sample()
    g = Guard()
    a, b = tmp_path / "plain.pt", tmp_path / "weighted.pt"
    fit(x, y, h, cx, cy, a, settings, 42, 1.0, {}, g)
    fit(x, y, h, cx, cy, b, settings, 42, 2.0, {}, g)
    assert not np.array_equal(predict(a, x), predict(b, x))


def test_rescoring_preserves_geometry_classes_order_and_dress_bytes():
    p = dict(
        labels=np.array([1, 3, 2, 3]),
        scores=np.array([0.8, 0.2, 0.7, 0.6], np.float32),
        masks=np.ones((4, 2, 2), bool),
        boxes=np.arange(16).reshape(4, 4),
        is_supplement=np.array([False, False, False, True]),
    )
    q = rescore(p, np.array([0, 2]), np.array([0.4, 0.3]), {"1": 0.5, "2": 0.25})
    assert q["scores"][0] == pytest.approx(0.6)
    assert q["scores"][2] == pytest.approx(0.6)
    np.testing.assert_array_equal(q["scores"][[1, 3]], p["scores"][[1, 3]])
    for k in p:
        if k != "scores":
            assert q[k] is p[k]
    np.testing.assert_array_equal(
        p["scores"], np.array([0.8, 0.2, 0.7, 0.6], np.float32)
    )
    for ids in (np.array([0, 0]), np.array([1]), np.array([-1]), np.array([4])):
        with pytest.raises(ValueError):
            rescore(p, ids, np.ones(len(ids)), {"1": 0.5, "2": 0.5})


def test_selection_protects_worst_metric_and_ties_are_predeclared():
    from module3_upper_lower import choose_alpha, choose_family

    def row(a, b, c):
        return dict(
            delta={"1": dict(ap=a, ap50=b, ap75=c), "2": dict(ap=a, ap50=b, ap75=c)}
        )

    assert (
        choose_alpha({0.25: row(0.01, 0.01, 0.01), 0.5: row(0.05, -0.01, 0.05)}, 1)
        == 0.25
    )
    assert (
        choose_alpha({0.25: row(0.01, 0.01, 0.01), 0.5: row(0.01, 0.01, 0.01)}, 1)
        == 0.25
    )
    assert (
        choose_family(
            {
                "U2": dict(
                    calibration=row(0.01, 0.01, 0.01), development=row(0.01, 0.01, 0.01)
                ),
                "U1": dict(
                    calibration=row(0.01, 0.01, 0.01), development=row(0.01, 0.01, 0.01)
                ),
            }
        )
        == "U1"
    )


def test_failed_repeat_cannot_skip_either_regression(monkeypatch, tmp_path):
    import module3_upper_lower as run

    calls = []
    monkeypatch.setattr(run, "progress", lambda *a, **k: None)
    monkeypatch.setattr(
        run,
        "collect",
        lambda root, config, protocol, role, guard: calls.append(("collect", role)),
    )

    def evaluate(root, config, protocol, guard, role, *args):
        calls.append(("eval", role))
        return {"all_six_improve": False}

    monkeypatch.setattr(run, "evaluate", evaluate)
    result = run.fixed_regressions(
        tmp_path,
        {"required_regressions": ["formal", "confirmation"]},
        {},
        Guard(),
        {"variant": "U2", "seed": 42, "alphas": {"1": 0.25, "2": 0.5}},
    )
    assert list(result) == ["formal", "confirmation"]
    assert calls == [
        ("collect", "formal"),
        ("eval", "formal"),
        ("collect", "confirmation"),
        ("eval", "confirmation"),
    ]


def test_runtime_observes_pixels_then_changes_only_upper_lower(monkeypatch, tmp_path):
    import module3_upper_lower_runtime as runtime

    class Core:
        def _capture(self, *args):
            return (
                dict(
                    ids=np.array([0, 1, 2]),
                    branches=np.array(["G0"] * 3),
                    x=np.ones((3, 2596), np.float32),
                ),
                {},
            )

    class Base:
        predictor = Core()
        last_supplemental = {"untouched": True}

        def predict(self, image_path):
            assert image_path == "pixels.jpg"
            self.predictor._capture(image_path)
            return dict(
                labels=np.array([1, 3, 2]),
                scores=np.array([0.6, 0.7, 0.8], np.float32),
                masks=np.ones((3, 2, 2), bool),
                boxes=np.zeros((3, 4)),
            ), dict(actual_model_calls={})

    p = runtime.UpperLowerPredictor.__new__(runtime.UpperLowerPredictor)
    p.root = tmp_path
    p.base = Base()
    p._lock = threading.Lock()
    p.protocol = {}
    p.frozen = {"variant": "U1", "alphas": {"1": 0.25, "2": 0.5}}
    monkeypatch.setattr(p, "_verify", lambda: None)
    monkeypatch.setattr(
        runtime, "predict", lambda path, x: np.tile([0.4, 0.5, 0.25], (len(x), 1))
    )
    original = p.base.predictor._capture
    out, receipt = p.predict("pixels.jpg")
    assert out["scores"][1] == p.last_baseline["scores"][1]
    assert p.last_supplemental is p.base.last_supplemental
    assert p.base.predictor._capture == original
    assert receipt["upper_lower"]["prediction_gt_used"] is False
