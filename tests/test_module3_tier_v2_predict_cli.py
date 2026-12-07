"""Verify the optional image CLI writes explicit, isolated experimental bundles."""

import sys

import numpy as np
from PIL import Image
import pytest

import module3_supplement_tiers_v2_predict as cli
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import load_prediction
from multimodal_ecommerce.segmentation import sha256_file


def _setup(tmp_path, monkeypatch):
    config = tmp_path / "diagnostic.json"
    atomic_json(config, {"policy": {"penalty": 0.25, "cutoff": 0.5}})
    image = tmp_path / "image.png"
    Image.new("RGB", (8, 8)).save(image)
    output = tmp_path / "outputs"
    whole = dict(
        labels=np.array([1, 2, 3]),
        scores=np.array([0.8, 0.7, 0.4], np.float32),
        boxes=np.tile([0, 0, 8, 8], (3, 1)).astype(np.float32),
        masks=np.ones((3, 8, 8), bool),
        source=np.array(["native", "native", "hard_verifier"]),
        is_supplement=np.array([False, False, True]),
        linked_baseline_indices=np.array([-1, -1, 0]),
    )
    formal = {key: value[:2] for key, value in whole.items()}
    side = {key: value[2:] for key, value in whole.items()}
    calls = []

    class Predictor:
        def __init__(self, path):
            calls.append(("load", path))
            self.release = {"selected_candidate": "pen25_cut50"}
            self.policy = {"penalty": 0.25, "cutoff": 0.5}
            self.last_supplemental = side

        def predict(self, path):
            calls.append(("predict", path))
            return formal, {"supplement_tiers_v2": {"gt_used": False}}

        def close(self):
            calls.append(("close", None))

    monkeypatch.setattr(cli, "TierV2Predictor", Predictor)
    argv = ["predict", "--config", str(config), "--output", str(output), str(image)]
    monkeypatch.setattr(sys, "argv", argv)
    return config, image, output, formal, side, calls


def test_explicit_image_cli_saves_formal_and_separate_supplemental(
    tmp_path, monkeypatch
):
    config, image, output, formal, side, calls = _setup(tmp_path, monkeypatch)
    cli.main()
    assert calls == [("load", config), ("predict", str(image)), ("close", None)]
    (path,) = output.glob("*.npz")
    receipt = read(path.with_suffix(".json"))
    supplemental_path = output / receipt["supplemental"]["path"]
    assert supplemental_path.parent == output / "supplemental"
    assert receipt["adoption"] == "experiment_only"
    assert receipt["gt_used"] is False
    assert receipt["selection_sha256"] == sha256_file(config)
    assert receipt["image_sha256"] == sha256_file(image)
    for actual, expected in [
        (load_prediction(path), formal),
        (load_prediction(supplemental_path), side),
    ]:
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key])
    assert receipt["prediction_sha256"] == sha256_file(path)
    assert receipt["supplemental"]["prediction_sha256"] == sha256_file(
        supplemental_path
    )
    with pytest.raises(ValueError, match="overwrite"):
        cli.main()
    assert len(calls) == 3


def test_duplicate_images_and_missing_config_fail_before_loading(tmp_path, monkeypatch):
    config, image, output, formal, side, calls = _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(
        sys, "argv", ["predict", "--config", str(config), str(image), str(image)]
    )
    with pytest.raises(ValueError, match="Duplicate"):
        cli.main()
    assert calls == []
    assert not output.exists()
    monkeypatch.setattr(sys, "argv", ["predict", str(image)])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert calls == []
