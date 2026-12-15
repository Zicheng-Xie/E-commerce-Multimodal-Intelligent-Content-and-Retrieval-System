"""Gain fitting uses train normalization and the evaluation keeps its guards."""

import numpy as np
import pytest
import torch

from multimodal_ecommerce.lower_gain_selector import fit, predict
from multimodal_ecommerce.dress_inference import read


class Guard:
    def atomic_torch(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(value, path)

    def atomic_json(self, path, value):
        import json

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))


def test_linear_selector_is_train_standardized_and_resumes_exactly(tmp_path):
    r = np.random.default_rng(42)
    x = r.normal(size=(40, 4)).astype(np.float32)
    y = x[:, 0] > 0.2
    harm = x[:, 0] < -0.3
    config = dict(l2=0.01, max_iterations=50, harm_weight=3.0)
    p = tmp_path / "selector.pt"
    g = Guard()
    first = fit(x, y, harm, config, 42, p, {"data": "train_only"}, g)
    saved = torch.load(p, map_location="cpu", weights_only=False)
    np.testing.assert_allclose(saved["mean"].numpy(), x.mean(0), atol=1e-7)
    assert predict(p, x[y]).mean() > predict(p, x[~y]).mean()
    assert predict(p, np.empty((0, 4), np.float32)).shape == (0,)
    assert fit(x, y, harm, config, 42, p, {"data": "train_only"}, g) == first
    with pytest.raises(ValueError):
        fit(x + 1, y, harm, config, 42, p, {"data": "train_only"}, g)
    assert read(p.with_suffix(".json"))["normalization"] == "train_only"


def test_training_refuses_single_class_and_nonfinite_features(tmp_path):
    x = np.ones((3, 4), np.float32)
    y = np.zeros(3, bool)
    harm = y.copy()
    with pytest.raises(ValueError):
        fit(x, y, harm, {}, 42, tmp_path / "m.pt", {}, Guard())
    y[0] = True
    x[1, 1] = np.nan
    with pytest.raises(ValueError):
        fit(x, y, harm, {}, 42, tmp_path / "m.pt", {}, Guard())


def test_calibration_cannot_accept_all_fallback_or_harmful_modifications():
    from module3_lower_selective_pipeline import calibrated_eligible

    cfg = dict(calibration_minimum_changes=5, calibration_maximum_harm_fraction=0.1)
    assert calibrated_eligible(
        dict(verdict={"passed": True}, counts={"modified": 5}, harm_fraction=0), cfg
    )
    assert not calibrated_eligible(
        dict(verdict={"passed": True}, counts={"modified": 4}, harm_fraction=0), cfg
    )
    assert not calibrated_eligible(
        dict(verdict={"passed": True}, counts={"modified": 5}, harm_fraction=0.2), cfg
    )
    assert not calibrated_eligible(
        dict(verdict={"passed": False}, counts={"modified": 5}, harm_fraction=0), cfg
    )
