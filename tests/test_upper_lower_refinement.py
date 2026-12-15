"""Protected masks, original-box HQ invocation and the frozen geometry gate."""

import inspect

import numpy as np
from PIL import Image
import pytest

from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.upper_lower_refinement import (
    NativeUpperLowerRefiner,
    apply_masks,
    pilot_acceptance,
)


def prediction():
    return dict(
        labels=np.array([1, 2, 3, 3]),
        scores=np.array([0.4, 0.7, 0.8, 0.6], np.float32),
        boxes=np.array([[0, 0, 8, 6]] * 4, np.float32),
        masks=np.ones((4, 6, 8), bool),
        is_supplement=np.array([False, False, False, True]),
    )


def test_mask_update_cannot_touch_scores_boxes_or_dress_and_empty_abstains():
    source = prediction()
    masks = np.zeros((2, 6, 8), bool)
    masks[0, 1:5, 2:6] = True
    result, abstentions = apply_masks(source, np.array([0, 1]), masks)
    assert abstentions == [1]
    np.testing.assert_array_equal(result["masks"][1:], source["masks"][1:])
    np.testing.assert_array_equal(source["masks"], True)
    for key in source:
        if key != "masks":
            assert source[key] is result[key]
    for ids in (
        np.array([2]),
        np.array([3]),
        np.array([0, 0]),
        np.array([-1]),
        np.array([8]),
    ):
        with pytest.raises(ValueError):
            apply_masks(source, ids, np.ones((len(ids), 6, 8), bool))


def test_real_refinement_boundary_only_accepts_image_and_prediction(
    tmp_path, monkeypatch
):
    from test_dress_joint_refinement import PromptPredictor

    config = read("configs/module3_upper_lower_refinement_v1.json")
    config["device"] = "cpu"
    model = NativeUpperLowerRefiner(config)
    predictor = PromptPredictor()
    predictor.reset_image = lambda: None
    monkeypatch.setattr(model, "native", lambda: predictor)
    image = tmp_path / "image.png"
    Image.new("RGB", (8, 6)).save(image)
    source = prediction()
    result, receipt = model.predict(image, source)
    assert receipt["actual_calls"] == {"sam_encode": 1, "sam_decode": 2}
    assert len(predictor.calls) == 2 and not receipt["adapter_loaded"]
    assert tuple(inspect.signature(model.predict).parameters) == (
        "image_path",
        "prediction",
    )
    for call in predictor.calls:
        np.testing.assert_array_equal(call["box"], source["boxes"][0])
    np.testing.assert_array_equal(result["masks"][2:], source["masks"][2:])
    with pytest.raises(TypeError):
        model.predict(image, source, gt=[3])


def test_empty_upper_lower_prediction_skips_model_loading(tmp_path, monkeypatch):
    config = read("configs/module3_upper_lower_refinement_v1.json")
    config["device"] = "cpu"
    model = NativeUpperLowerRefiner(config)

    def fail():
        raise AssertionError("No encoder should load")

    monkeypatch.setattr(model, "native", fail)
    p = prediction()
    p = {k: v[2:] for k, v in p.items()}
    image = tmp_path / "image.png"
    Image.new("RGB", (8, 6)).save(image)
    result, receipt = model.predict(image, p)
    assert receipt["actual_calls"] == {"sam_encode": 0, "sam_decode": 0}
    np.testing.assert_array_equal(p["masks"], result["masks"])


def test_pilot_gate_requires_geometry_not_just_a_higher_AP():
    a = dict(best_mask_iou=0.65, dice=0.75, boundary_f1=0.8)
    b = dict(best_mask_iou=0.66, dice=0.76, boundary_f1=0.81)
    s = dict(R0={"1": a, "2": a}, R1={"1": a, "2": b}, protected_exact=True)
    assert pilot_acceptance(s)["passed"]
    s["R1"]["2"] = dict(b, boundary_f1=0.79)
    assert not pilot_acceptance(s)["passed"]
    s["R1"]["2"] = b
    s["R1"]["1"] = dict(a, best_mask_iou=0.64)
    assert not pilot_acceptance(s)["passed"]
