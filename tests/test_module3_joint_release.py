import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

import module3_current
import module3_joint_predict
from multimodal_ecommerce import module3_joint_release as release
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import load_prediction
from multimodal_ecommerce.segmentation import sha256_file


@pytest.fixture
def adopted(tmp_path, monkeypatch):
    study, artifact = tmp_path / "study", tmp_path / "adopted"
    study.mkdir()
    artifact.mkdir()
    weights = study / "quality.pt"
    weights.write_bytes(b"measured frozen C quality")
    lora = study / "lora.pt"
    lora.write_bytes(b"measured frozen seed 42 LoRA")
    frozen = dict(checkpoint=str(weights), lora_checkpoint=str(lora))
    atomic_json(study / "frozen_candidate.json", frozen)
    atomic_json(
        artifact / "user_decision.json",
        dict(
            user_request="并入开发主线",
            basis="explicit_user_acceptance",
            selected_candidate="C",
            frozen_candidate_sha256=sha256_file(study / "frozen_candidate.json"),
        ),
    )
    verified = dict(
        experiment_config=str(study / "config.json"),
        frozen=frozen,
        metrics={"formal": {"images": 5000}},
        evidence={str(p): sha256_file(p) for p in [weights, lora]},
    )
    monkeypatch.setattr(release, "verified_study", lambda *a: verified)
    value = release.release_entry("并入开发主线", study=study, artifact_root=artifact)
    marker = tmp_path / "selected.json"
    atomic_json(marker, value)
    return SimpleNamespace(
        marker=marker,
        value=value,
        weights=weights,
        lora=lora,
        artifact=artifact,
        study=study,
    )


def test_release_binds_both_weights_and_exact_user_decision(adopted):
    assert release.load_joint_release(adopted.marker)["selected_candidate"] == "C"
    adopted.lora.write_bytes(b"different LoRA")
    with pytest.raises(ValueError, match="evidence changed"):
        release.load_joint_release(adopted.marker)


@pytest.mark.parametrize(
    "field,value", [("threshold", 0.7), ("seed", 7), ("selected_candidate", "B")]
)
def test_release_cannot_switch_threshold_seed_or_arm(adopted, field, value):
    changed = dict(adopted.value, **{field: value})
    atomic_json(adopted.marker, changed)
    with pytest.raises(ValueError):
        release.load_joint_release(adopted.marker)


def test_adoption_cannot_rewrite_reported_metrics(adopted):
    changed = dict(adopted.value, metrics={"formal": {"images": 5001}})
    atomic_json(adopted.marker, changed)
    with pytest.raises(ValueError, match="differs"):
        release.load_joint_release(adopted.marker)


def test_adopted_predictor_preserves_output_and_requires_only_image(
    adopted, monkeypatch
):
    output = {"labels": np.array([3]), "scores": np.array([0.8])}
    called = []

    class Measured:
        last_supplemental = "same supplemental output"

        def __init__(self, root, config):
            called.append((root, config))

        def predict(self, path):
            return output, {"adoption": "experiment_only", "prediction_gt_used": False}

        def close(self):
            called.append("closed")

    monkeypatch.setattr(module3_joint_predict, "JointQualityPredictor", Measured)
    model = release.CurrentJointPredictor(adopted.marker)
    result, receipt = model.predict("image.jpg")
    assert result is output and receipt["adoption"] == "explicit_user_acceptance"
    assert model.last_supplemental == "same supplemental output"
    assert tuple(inspect.signature(model.predict).parameters) == ("image_path",)
    with pytest.raises(TypeError):
        model.predict("image.jpg", gt_labels=[3])
    atomic_json(adopted.marker, dict(adopted.value, seed=7))
    with pytest.raises(ValueError, match="marker changed"):
        model.predict("image.jpg")
    model.close()
    assert called[-1] == "closed"


def test_default_cli_selects_C_saves_two_outputs_and_closes(
    adopted, monkeypatch, tmp_path
):
    from test_module3_joint_predict import arrays

    image = tmp_path / "image.png"
    prediction = arrays()
    h, w = prediction["masks"].shape[1:]
    Image.new("RGB", (w, h)).save(image)
    closed = []

    class Model:
        def __init__(self, path):
            assert path == adopted.marker
            self.release = adopted.value
            self.sha256 = sha256_file(path)
            self.last_supplemental = {k: v[:0] for k, v in prediction.items()}

        def predict(self, path):
            return prediction, {"prediction_gt_used": False}

        def close(self):
            closed.append(True)

    monkeypatch.setattr(module3_current, "CURRENT_JOINT", adopted.marker)
    monkeypatch.setattr(module3_current, "CurrentJointPredictor", Model)
    output = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["current", str(image), "--output", str(output)])
    module3_current.main()
    path = output / (sha256_file(image) + ".npz")
    np.testing.assert_array_equal(load_prediction(path)["scores"], prediction["scores"])
    receipt = read(path.with_suffix(".json"))
    assert receipt["selected_candidate"] == "C" and receipt["gt_used"] is False
    assert (output / receipt["supplemental"]["path"]).is_file()
    assert closed == [True]
    with pytest.raises(ValueError, match="overwrite"):
        module3_current.main()
    assert closed == [True, True]


def test_current_cli_preserves_explicit_legacy_selection(tmp_path, monkeypatch):
    import module3_selected

    config = tmp_path / "old.json"
    atomic_json(config, {"kind": "legacy"})
    called = []
    monkeypatch.setattr(
        module3_selected, "main", lambda: called.append(sys.argv.copy())
    )
    args = ["current", "a.jpg", "--config", str(config)]
    monkeypatch.setattr(sys, "argv", args)
    module3_current.main()
    assert called[0] == ["current", "a.jpg", "--config", str(config)]
    assert sys.argv == args
