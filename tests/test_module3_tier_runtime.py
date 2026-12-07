"""Check frozen release validation and separation in the public image entrypoint."""

import sys

import numpy as np
import pytest
from PIL import Image

import module3_selected
from multimodal_ecommerce import module3_tier_release, module3_tier_runtime
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_segmentation import dump, load_prediction
from multimodal_ecommerce.segmentation import sha256_file

POLICY = dict(high_confidence=0.8, min_area_fraction=0.0, max_independent_iou=0.9)


def _mock_parent(monkeypatch, config, baseline):
    masks = np.zeros((4, 8, 8), dtype=bool)
    masks[0, :, :2] = masks[2, :, :2] = True
    masks[1, :, 6:] = masks[3, :, 6:] = True
    prediction = dict(
        labels=np.array([1, 2, 3, 3]),
        boxes=np.array([[0, 0, 2, 8], [6, 0, 8, 8]] * 2, np.float32),
        scores=np.array([0.4, 0.7, 0.3, 0.9], np.float32),
        masks=masks,
        source=np.array(["native", "native", "hard_verifier", "hard_verifier"]),
        is_supplement=np.array([False, False, True, True]),
        linked_baseline_indices=np.array([-1, -1, 0, 1]),
        region_indices=np.array([4, 6, 4, 6]),
    )
    calls = []

    class Parent:
        def __init__(self, path):
            assert path == baseline

        def predict(self, path):
            calls.append(path)
            return prediction, dict(
                hard_verifier=dict(
                    decisions=[
                        dict(native_index=0, action="added", probability=0.85),
                        dict(native_index=1, action="added", probability=0.60),
                    ]
                )
            )

        def close(self):
            calls.append("close")

    monkeypatch.setattr(module3_tier_runtime, "load_tier_release", read)
    monkeypatch.setattr(module3_tier_runtime, "HardVerifierPredictor", Parent)
    dump(
        config,
        dict(
            kind=module3_tier_release.TIERS_KIND,
            baseline_release=str(baseline),
            selected_candidate="tier_policy",
            policy=POLICY,
            adoption={},
        ),
    )
    return prediction, calls


def test_release_rejects_a_changed_baseline_or_evaluation(tmp_path, monkeypatch):
    baseline = tmp_path / "baseline.json"
    evaluation = tmp_path / "metrics.json"
    decision = tmp_path / "decision.json"
    config = tmp_path / "release.json"
    dump(baseline, {"baseline": "verified"})
    dump(evaluation, {"images": 5000})
    dump(decision, dict(selected_policy=POLICY, diagnostic="tier_policy"))
    release = dict(
        schema_version=1,
        kind=module3_tier_release.TIERS_KIND,
        selected_candidate="tier_policy",
        adoption={},
        baseline_release=str(baseline),
        policy=POLICY,
        selection_evidence=str(decision),
        evidence={
            str(path): sha256_file(path) for path in (baseline, evaluation, decision)
        },
    )
    dump(config, release)
    monkeypatch.setattr(module3_tier_release, "CURRENT_HARD", baseline)
    verified = []
    monkeypatch.setattr(module3_tier_release, "load_hard_release", verified.append)

    assert module3_tier_release.load_tier_release(config) == release
    assert verified == [baseline]
    for replacement in (
        dict(policy=dict(POLICY, high_confidence=0.9)),
        dict(selected_candidate="different_policy"),
    ):
        dump(config, dict(release, **replacement))
        with pytest.raises(ValueError, match="frozen selection"):
            module3_tier_release.load_tier_release(config)
    dump(config, release)
    dump(evaluation, {"images": 1})
    with pytest.raises(ValueError, match="evidence changed"):
        module3_tier_release.load_tier_release(config)


def test_image_cli_defaults_to_frozen_tiers_and_keeps_a_separate_sidecar(
    tmp_path, monkeypatch
):
    from multimodal_ecommerce import module3_semantic_release

    monkeypatch.setattr(
        module3_semantic_release, "CURRENT_SEMANTIC", tmp_path / "absent-semantic.json"
    )
    baseline = tmp_path / "baseline.json"
    config = tmp_path / "tiers.json"
    image = tmp_path / "image.png"
    output = tmp_path / "outputs"
    Image.new("RGB", (8, 8)).save(image)
    prediction, calls = _mock_parent(monkeypatch, config, baseline)
    monkeypatch.setattr(module3_tier_release, "CURRENT_TIERS", config)
    monkeypatch.setattr(
        sys, "argv", ["module3_selected", str(image), "--output", str(output)]
    )

    module3_selected.main()

    assert calls == [str(image), "close"]
    (formal_path,) = output.glob("*.npz")
    receipt = read(formal_path.with_suffix(".json"))
    sidecar = output / receipt["supplemental"]["path"]
    assert sidecar.parent == output / "supplemental"
    assert receipt["gt_used"] is False
    assert receipt["prediction_sha256"] == sha256_file(formal_path)
    assert receipt["supplemental"]["prediction_sha256"] == sha256_file(sidecar)
    formal = load_prediction(formal_path)
    supplemental = load_prediction(sidecar)
    assert [
        item["decision"] for item in receipt["timing"]["supplement_tiers"]["decisions"]
    ] == ["formal", "supplemental"]
    for name, values in prediction.items():
        np.testing.assert_array_equal(formal[name], values[:3])
        np.testing.assert_array_equal(supplemental[name], values[3:])

    formal_path.unlink()
    formal_path.with_suffix(".json").unlink()
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        module3_selected.main()
    assert calls == [str(image), "close", "close"]
