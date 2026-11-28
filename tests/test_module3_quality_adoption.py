"""Explicit acceptance must preserve experimental failures and the frozen candidate."""

import copy
from pathlib import Path

import pytest

from multimodal_ecommerce.quality_adoption_release import accepted_metrics, load_current_release


def metrics():
    base = dict(per_class={str(c):dict(ap=.4, ap50=.6, ap75=.5) for c in (1,2,3)})
    candidate = copy.deepcopy(base)
    for k in ("ap","ap50","ap75"):
        candidate["per_class"]["3"][k] += .0001
    return dict(baseline=base,candidate=candidate)


def test_explicit_acceptance_allows_small_gains_but_not_a_metric_loss():
    m = metrics()
    assert accepted_metrics(m)
    m["candidate"]["per_class"]["3"]["ap50"] = .5999
    with pytest.raises(ValueError):
        accepted_metrics(m)


def test_protected_class_metrics_must_not_change():
    m = metrics()
    m["candidate"]["per_class"]["1"]["ap75"] -= .0001
    with pytest.raises(ValueError):
        accepted_metrics(m)


def test_release_keeps_failed_gates_and_uses_fixed_quality_head():
    from multimodal_ecommerce.dress_inference import read
    r = load_current_release(Path("configs/module3_selected_v4.json"))
    assert r["adoption"]["basis"] == "explicit_user_acceptance"
    d = read(r["decision"])
    assert d["selected"] == "G0_quality"
    assert d["development_gate_passed"] is False
    assert d["seed7_direction_agrees"] is False
    assert read(Path(r["decision"]).parent/"evaluation/formal/gate.json")["passed"] is False


def test_original_configs_still_load():
    for version in (1,2,3):
        assert load_current_release(Path(f"configs/module3_selected_v{version}.json"))["schema_version"] == version


def test_does_not_silently_relabel_user_acceptance_as_a_gate_pass(tmp_path):
    from multimodal_ecommerce.dress_inference import read
    from multimodal_ecommerce.grounded_segmentation import dump
    r = read("configs/module3_selected_v4.json")
    r["adoption"]["automatic_gate_passed"] = True
    dump(tmp_path/"bad.json",r)
    with pytest.raises(ValueError):
        load_current_release(tmp_path/"bad.json")


def test_public_wrapper_is_image_only_and_preserves_legacy_dispatch(monkeypatch):
    import multimodal_ecommerce.quality_adoption_release as module
    class Predictor:
        def __init__(self,release): pass
        def predict(self,path): return {"path":path}, {}
    monkeypatch.setattr(module,"AdoptedPredictor",Predictor)
    prediction,receipt=module.CurrentPredictor(dict(schema_version=3,selected_candidate="legacy")).predict("image.jpg")
    assert prediction == {"path":"image.jpg"}
    assert receipt["gt_used"] is False
