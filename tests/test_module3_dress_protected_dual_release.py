from types import SimpleNamespace

import numpy as np
import pytest

from multimodal_ecommerce import dress_protected_dual_release as release
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_protected_output import append_dress_supplements
from multimodal_ecommerce.grounded_segmentation import load_prediction
from multimodal_ecommerce.segmentation import sha256_file


def test_unfinished_release_fails_before_model_load(tmp_path, monkeypatch):
    def forbidden(*_):
        raise AssertionError("The real model was constructed before confirmation")

    monkeypatch.setattr(release, "_DualInference", forbidden)
    with pytest.raises(ValueError, match="completed formal"):
        release.ConfirmedDualPredictor(tmp_path, tmp_path / "config.json")
    atomic_json(tmp_path / "result.json", dict(status="confirmation_gate_failed"))
    with pytest.raises(ValueError, match="confirmed release candidate"):
        release.ConfirmedDualPredictor(tmp_path, tmp_path / "config.json")


def test_confirmation_checked_and_runtime_context_is_image_only(tmp_path, monkeypatch):
    root, config_path = tmp_path, tmp_path / "config.json"
    cfg = {
        "fusion_config": str(root / "fusion_config.json"),
        "fusion_study": str(root / "fusion"), "fg_study": str(root / "fg"),
        "baseline_release": "configs/module3_selected_v4.json",
        "reserved_manifest": "must_not_be_passed",
        **{key: key for key in release.RELEASE_CONFIG_KEYS},
    }
    atomic_json(config_path, cfg)
    atomic_json(root / "fusion_config.json", dict(reference_study=str(root / "reference")))
    for directory in (root, root / "fusion", root / "fg", root / "reference"):
        directory.mkdir(exist_ok=True)
        atomic_json(directory / "protocol.json", {})
    atomic_json(root / "result.json", dict(status="confirmed_release_candidate",
                candidate=release.WINNER, default="v4", test_used=False,
                formal_images=5000, confirmation_images=1000))
    decision = dict(winner=release.WINNER, selected=dict(kind="local", verifier="dual"))
    atomic_json(root / "decision.json", decision)
    atomic_json(root / "stage_protocols" / "formal.json", dict(split="formal"))
    stub_study = SimpleNamespace(
        root=root, config=cfg, base_config={"threads": 2}, upstream={"models": {}},
        rows={"confirmation": [{"objects": "forbidden"}]}, freeze=lambda: "protocol",
    )
    monkeypatch.setattr(release, "DualStudy", lambda *_: stub_study)
    stage = dict(split="confirmation", variant=decision["selected"], visual_batch_size=16,
                 heldout_labels="forbidden")

    def stage_gate(study, identity, chosen, split, *, prepare):
        assert study is stub_study and identity == "protocol" and chosen == decision
        assert split == "confirmation" and not prepare
        return stage, "confirmation", {}

    monkeypatch.setattr(release, "_stage_protocol", stage_gate)
    passes = False
    monkeypatch.setattr(release, "_finalized", lambda *_: dict(passed=passes))
    monkeypatch.setattr(release, "_verify_dual_evidence", lambda _, stage, identity: {
        stage["split"]: identity,
    })
    calls = []

    class Model:
        def __init__(self, context, stages):
            assert not hasattr(context, "rows") and "reserved_manifest" not in context.config
            assert set(stages) == {"variant", "visual_batch_size"}
            calls.append("created")

        def __call__(self, path):
            calls.append(path)
            return {}, {"linked_baseline_indices": np.asarray([0])}, {}

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(release, "_DualInference", Model)
    with pytest.raises(ValueError, match="passing independent confirmation"):
        release.ConfirmedDualPredictor(root, config_path)
    assert calls == []
    passes = True
    image = root / "image.jpg"
    image.write_bytes(b"stand-in for an image")
    with release.ConfirmedDualPredictor(root, config_path) as predictor:
        output, receipt = predictor.predict(image)
    assert calls == ["created", image, "closed"]
    assert output["linked_baseline_indices"].tolist() == [0]
    assert receipt["image_sha256"] == sha256_file(image) and receipt["inference_gt_used"] is False


def test_verified_npz_keeps_region_ids_and_rejects_overwrite(tmp_path):
    base = dict(labels=np.asarray([1]), masks=np.ones((1, 3, 3), dtype=bool),
                boxes=np.asarray([[0, 0, 3, 3]], np.float32), scores=np.asarray([.5], np.float32))
    output = append_dress_supplements(base, dict(base, labels=np.asarray([3])))
    destination = tmp_path / "predictions.npz"
    receipt = dict(image_sha256="image", release_identity="sealed")
    result = release.save_confirmed_prediction(destination, output, receipt)
    assert result == read(destination.with_suffix(".json"))
    assert result["serialized_verified"] and result["prediction_sha256"] == sha256_file(destination)
    assert load_prediction(destination)["region_indices"].tolist() == [0, 0]
    with pytest.raises(FileExistsError):
        release.save_confirmed_prediction(destination, output, receipt)
