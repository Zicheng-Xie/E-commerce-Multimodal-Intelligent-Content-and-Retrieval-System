from pathlib import Path
from types import SimpleNamespace

import pytest

from multimodal_ecommerce.dress_guard_fresh import (
    _completed, _paths, _stage, _verified_selection,
)
from multimodal_ecommerce.dress_inference import atomic_json
from multimodal_ecommerce.dress_protected_dual_runtime import VISION_WEIGHTS
from multimodal_ecommerce.segmentation import sha256_file


def setup_decision(tmp_path):
    gates = tmp_path / "evaluation" / "development" / "gates.json"
    gates.parent.mkdir(parents=True)
    atomic_json(gates, {"contain": {"passed": True, "rank": [0, .6, .7, .5, .9]}})
    selection = dict(identity="parent_sha", winner="contain", selected={"contain": True},
                     evidence={str(gates): sha256_file(gates)})
    atomic_json(tmp_path / "decision.json", selection)
    return gates, selection


def test_fresh_decision_must_bind_the_top_passing_development_recipe(tmp_path):
    gates, selection = setup_decision(tmp_path)
    study = SimpleNamespace(freeze=lambda: "parent_sha")
    assert _verified_selection(study, tmp_path, selection)
    atomic_json(gates, {})
    with pytest.raises(ValueError, match="Development evidence changed"):
        _verified_selection(study, tmp_path, selection)
    selection["evidence"][str(gates)] = sha256_file(gates)
    atomic_json(tmp_path / "decision.json", selection)
    with pytest.raises(ValueError, match="No eligible development winner"):
        _verified_selection(study, tmp_path, selection)


def test_confirmation_requires_passed_and_sealed_formal_stage(tmp_path, monkeypatch):
    from multimodal_ecommerce import dress_guard_fresh as fresh

    _, selection = setup_decision(tmp_path)
    manifests = {name: tmp_path / f"manifest_{name}.jsonl"
                 for name in ("formal", "confirmation")}
    for path in manifests.values():
        path.write_text("[]\n")
    study = SimpleNamespace(
        rows={k: [{"image_id": k, "split": "validation"}] for k in manifests},
        manifests=manifests, params={}, config={"workers": 1},
        freeze=lambda: "parent_sha",
    )
    monkeypatch.setattr(fresh, "FRESH_COUNTS", {k: 1 for k in manifests})
    monkeypatch.setattr(fresh, "_reference_metrics", lambda study: (Path("prior.json"), "prior"))
    _stage(study, tmp_path, selection, "formal", prepare=True)
    with pytest.raises(ValueError, match="complete passing formal run"):
        _stage(study, tmp_path, selection, "confirmation", prepare=True)
    assert not (tmp_path / "stage_protocols" / "confirmation.json").exists()
    with pytest.raises(ValueError, match="Only the formal and reserved"):
        _stage(study, tmp_path, selection, "test", prepare=True)


def test_resumption_checks_model_calls_and_prediction_byte_hashes(tmp_path):
    study = SimpleNamespace(base_config={"box_batch_size": 4}, config={"max_supplements": 2})
    stage = dict(split="formal", winner="contain", recipe={"contain": True}, visual_batch_size=16)
    row = dict(image_id="validation/000001", image_sha256="image", annotation_sha256="gt")
    paths, receipt = _paths(tmp_path, "formal", row)
    receipt.parent.mkdir(parents=True)
    assert _completed(study, tmp_path, stage, "stage", row) is None
    for path in paths.values():
        path.write_bytes(b"frozen example prediction")
    value = dict(
        **row, stage_identity="stage", split="formal", winner="contain",
        historical_prediction_reused=False, inference_gt_used=False,
        candidate_supplements=0, candidate_dresses=0, instances=0, visual_candidates=0,
        baseline_calls={"dino": 1, "sam_encode": 0, "sam_decode": 0},
        visual_calls={name: dict(batches=0, crops=0, checkpoint_sha256=sha, features_sha256=None)
                      for name, sha in VISION_WEIGHTS.items()},
        conditional_calls=None, lora_calls=0,
        predictions={name: sha256_file(p) for name, p in paths.items()},
    )
    atomic_json(receipt, value)
    assert _completed(study, tmp_path, stage, "stage", row) == value
    value["baseline_calls"]["dino"] = 0
    atomic_json(receipt, value)
    with pytest.raises(ValueError, match="Missing real detector or native"):
        _completed(study, tmp_path, stage, "stage", row)
    value["baseline_calls"]["dino"] = 1
    atomic_json(receipt, value)
    paths["candidate"].write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Incomplete or changed fresh prediction"):
        _completed(study, tmp_path, stage, "stage", row)
