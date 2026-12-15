"""B1 adoption preserves the measured geometry and discloses the failed old gate."""

import inspect
import sys

import numpy as np
import pytest
from PIL import Image

import module3_infer
import module3_lower_selective_runtime
from multimodal_ecommerce import module3_lower_release as release
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import load_prediction
from multimodal_ecommerce.segmentation import sha256_file


@pytest.fixture
def adopted(tmp_path, monkeypatch):
    evidence = tmp_path / "frozen.txt"
    evidence.write_text("immutable measured B1")
    marker = tmp_path / "selected.json"
    value = dict(
        kind=release.KIND,
        selected_candidate="B1",
        study_root="study",
        artifact_root=str(tmp_path),
        evidence={str(evidence): sha256_file(evidence)},
        adoption=dict(
            experiment_gate_passed=False,
            automatic_adoption=False,
            basis="explicit_user_accepts_AP_gain_boundary_F1_tradeoff",
        ),
    )
    atomic_json(marker, value)
    monkeypatch.setattr(release, "release_entry", lambda *a: value)
    return marker, value, evidence


def test_release_rejects_metric_and_dependency_tampering(adopted):
    marker, value, evidence = adopted
    assert release.load_release(marker)["adoption"]["experiment_gate_passed"] is False
    atomic_json(marker, dict(value, metrics={"fabricated": True}))
    with pytest.raises(ValueError, match="differs"):
        release.load_release(marker)
    atomic_json(marker, value)
    evidence.write_text("changed")
    with pytest.raises(ValueError, match="evidence changed"):
        release.load_release(marker)


def test_user_adoption_does_not_relabel_failed_gates(adopted, monkeypatch):
    marker, value, _ = adopted
    out = {"labels": np.array([1, 2, 3]), "scores": np.array([0.1, 0.2, 0.3])}
    side = {"original": True}
    checks = []

    class Measured:
        last_supplemental = side

        def __init__(self, root):
            assert root == "study"

        def _verify(self):
            checks.append(True)

        def predict(self, path):
            return out, dict(experiment_only=True, prediction_GT_used=False)

        def close(self):
            pass

    monkeypatch.setattr(
        module3_lower_selective_runtime, "LowerSelectivePredictor", Measured
    )
    model = release.CurrentLowerPredictor(marker)
    actual, receipt = model.predict("image.jpg")
    assert actual is out and model.last_supplemental is side
    assert len(checks) == 2
    assert receipt["selected_candidate"] == "B1" and receipt["experiment_only"] is False
    assert receipt["experimental_receipt"]["experiment_only"] is True
    assert receipt["adoption"]["experiment_gate_passed"] is False
    assert list(inspect.signature(model.predict).parameters) == ["image_path"]
    with pytest.raises(TypeError):
        model.predict("image.jpg", GT=[])
    atomic_json(marker, dict(value, selected_candidate="B2"))
    with pytest.raises(ValueError, match="selection changed"):
        model.predict("image.jpg")


def test_default_cli_outputs_and_refuses_overwrite(adopted, monkeypatch, tmp_path):
    marker, value, _ = adopted
    image = tmp_path / "image.png"
    Image.new("RGB", (4, 4)).save(image)
    pred = dict(
        labels=np.array([2]),
        scores=np.array([0.9]),
        boxes=np.array([[0, 0, 4, 4]]),
        masks=np.ones((1, 4, 4), bool),
    )
    side = {k: v[:0] for k, v in pred.items()}

    class Current:
        def __init__(self, path):
            assert path == marker
            self.release = value
            self.sha256 = sha256_file(path)
            self.last_supplemental = side

        def predict(self, path):
            return pred, dict(prediction_GT_used=False)

        def close(self):
            pass

    monkeypatch.setattr(module3_infer, "CURRENT_DEFAULT", marker)
    monkeypatch.setattr(module3_infer, "CurrentLowerPredictor", Current)
    output = tmp_path / "output"
    monkeypatch.setattr(
        sys, "argv", ["module3_infer", str(image), "--output", str(output)]
    )
    module3_infer.main()
    dest = output / (sha256_file(image) + ".npz")
    np.testing.assert_array_equal(load_prediction(dest)["masks"], pred["masks"])
    receipt = read(dest.with_suffix(".json"))
    assert receipt["selected_candidate"] == "B1" and receipt["gt_used"] is False
    with pytest.raises(ValueError, match="overwrite"):
        module3_infer.main()
