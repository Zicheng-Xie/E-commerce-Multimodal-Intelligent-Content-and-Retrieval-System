"""Promotion preserves the measured predictor, protected fields and provenance."""

import inspect
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

import module3_main
import module3_upper_lower_runtime
from multimodal_ecommerce import module3_upper_lower_release as release
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import load_prediction
from multimodal_ecommerce.segmentation import sha256_file


@pytest.fixture
def adopted(tmp_path, monkeypatch):
    study, artifact = tmp_path / "study", tmp_path / "adopted"
    study.mkdir()
    artifact.mkdir()
    checkpoint = study / "model.pt"
    checkpoint.write_bytes(b"measured U2")
    atomic_json(study / "frozen_candidate.json", dict(variant="U2", seed=42))
    request = "既然指标都提升了，是否考虑可以并入开发主线了呢?"
    atomic_json(
        artifact / "user_decision.json",
        dict(
            user_request=request,
            selected_candidate="U2",
            basis="user_accepted_metric_based_adoption",
            frozen_candidate_sha256=sha256_file(study / "frozen_candidate.json"),
        ),
    )
    verified = dict(
        frozen=dict(
            alphas={"1": 0.75, "2": 0.5},
            models={str(checkpoint): sha256_file(checkpoint)},
        ),
        parent_release="configs/module3_selected_joint_quality.json",
        metrics={"formal": {"images": 5000}},
        evidence={str(checkpoint): sha256_file(checkpoint)},
    )
    monkeypatch.setattr(release, "verified_study", lambda *a: verified)
    value = release.release_entry(request, study=study, artifact_root=artifact)
    marker = tmp_path / "selected.json"
    atomic_json(marker, value)
    return SimpleNamespace(
        marker=marker,
        value=value,
        checkpoint=checkpoint,
        study=study,
        artifact=artifact,
    )


def test_release_binds_weights_and_cannot_rewrite_metrics(adopted):
    assert release.load_release(adopted.marker)["selected_candidate"] == "U2"
    atomic_json(adopted.marker, dict(adopted.value, metrics={"formal": {"images": 1}}))
    with pytest.raises(ValueError, match="differs"):
        release.load_release(adopted.marker)
    atomic_json(adopted.marker, adopted.value)
    adopted.checkpoint.write_bytes(b"other checkpoint")
    with pytest.raises(ValueError, match="evidence changed"):
        release.load_release(adopted.marker)


@pytest.mark.parametrize(
    "field,value",
    [("seed", 7), ("selected_candidate", "U1"), ("alphas", {"1": 0.5, "2": 0.5})],
)
def test_release_refuses_unmeasured_configuration(adopted, field, value):
    atomic_json(adopted.marker, dict(adopted.value, **{field: value}))
    with pytest.raises(ValueError):
        release.load_release(adopted.marker)


def test_predictor_changes_provenance_only(adopted, monkeypatch):
    pred = dict(
        labels=np.array([1, 2, 3]), scores=np.array([0.5, 0.7, 0.8], np.float32)
    )
    side = {"same": True}
    closed = []

    class Measured:
        last_supplemental = side

        def __init__(self, root):
            assert root == str(adopted.study)

        def predict(self, image_path):
            assert image_path == "image.png"
            return pred, dict(
                upper_lower={"experiment_only": True}, adoption="parent C"
            )

        def close(self):
            closed.append(True)

    monkeypatch.setattr(module3_upper_lower_runtime, "UpperLowerPredictor", Measured)
    model = release.CurrentUpperLowerPredictor(adopted.marker)
    out, receipt = model.predict("image.png")
    assert out is pred and model.last_supplemental is side
    assert receipt["selected_candidate"] == "U2" and receipt["experiment_only"] is False
    assert receipt["upper_lower"]["experiment_only"] is False
    assert receipt["experimental_receipt"]["upper_lower"]["experiment_only"] is True
    assert tuple(inspect.signature(model.predict).parameters) == ("image_path",)
    with pytest.raises(TypeError):
        model.predict("image.png", gt=[3])
    atomic_json(adopted.marker, dict(adopted.value, seed=7))
    with pytest.raises(ValueError, match="marker changed"):
        model.predict("image.png")
    model.close()
    assert closed == [True]


def test_default_cli_U2_lossless_outputs_and_no_overwrite(
    adopted, monkeypatch, tmp_path
):
    image = tmp_path / "input.png"
    Image.new("RGB", (4, 4)).save(image)
    pred = dict(
        labels=np.array([1, 2, 3]),
        scores=np.array([0.5, 0.7, 0.8], np.float32),
        boxes=np.array([[0, 0, 4, 4]] * 3, np.float32),
        masks=np.ones((3, 4, 4), bool),
    )
    side = {k: v[:0] for k, v in pred.items()}
    closed = []

    class Current:
        def __init__(self, path):
            assert path == adopted.marker
            self.release = adopted.value
            self.sha256 = sha256_file(path)
            self.last_supplemental = side

        def predict(self, path):
            return pred, {"prediction_gt_used": False}

        def close(self):
            closed.append(True)

    monkeypatch.setattr(module3_main, "CURRENT_MAINLINE", adopted.marker)
    monkeypatch.setattr(module3_main, "CurrentUpperLowerPredictor", Current)
    out = tmp_path / "predictions"
    monkeypatch.setattr(sys, "argv", ["main", str(image), "--output", str(out)])
    module3_main.main()
    path = out / (sha256_file(image) + ".npz")
    result = load_prediction(path)
    for k, v in pred.items():
        np.testing.assert_array_equal(result[k], v)
    assert read(path.with_suffix(".json"))["selected_candidate"] == "U2"
    assert load_prediction(out / (sha256_file(image) + ".supplemental.npz"))[
        "masks"
    ].shape == (0, 4, 4)
    with pytest.raises(ValueError, match="overwrite"):
        module3_main.main()
    assert len(closed) == 2


def test_explicit_C_config_reaches_unchanged_historical_cli(monkeypatch, tmp_path):
    import module3_current

    marker = tmp_path / "C.json"
    atomic_json(marker, {"kind": "module3_joint_quality"})
    argv = ["main", "image.png", "--config", str(marker)]
    called = []
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(module3_current, "main", lambda: called.append(sys.argv.copy()))
    module3_main.main()
    assert called == [argv]
