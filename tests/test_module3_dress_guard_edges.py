from types import SimpleNamespace

import numpy as np
import pytest
import torch

from multimodal_ecommerce import dress_guard_edges as edges
from multimodal_ecommerce.dress_inference import atomic_json


def test_adapter_refines_only_final_dress_and_keeps_invalid_mask(monkeypatch):
    masks = np.ones((5, 8, 6), dtype=bool)
    prediction = dict(labels=np.array([1, 3, 2, 3, 3]), masks=masks,
                      boxes=np.arange(20).reshape(5, 4), scores=np.arange(5))
    called_boxes = []

    def decoded(_predictor, _decoder, _image_cache, boxes):
        called_boxes.extend(boxes.tolist())
        logits = torch.full((3, 8, 6), -1.0)
        logits[0, :2, :2] = 1
        logits[1, 0, 0] = float("nan")
        return logits

    monkeypatch.setattr(edges, "decode", decoded)
    predictor = SimpleNamespace(model=SimpleNamespace(mask_threshold=0))
    actual = edges.refine_masks(predictor, None, None, prediction)
    assert called_boxes == prediction["boxes"][[1, 3, 4]].tolist()
    assert actual["masks"][1].sum() == 4
    assert np.array_equal(actual["masks"][[0, 2, 3, 4]], masks[[0, 2, 3, 4]])
    assert np.all(masks)
    assert all(actual[key] is prediction[key] for key in ("labels", "scores", "boxes"))


def test_hem_f1_uses_full_contours_and_ignores_cropped_upper_boundary():
    target = np.zeros((32, 20), dtype=bool)
    target[3:26, 4:16] = True
    prediction = target.copy()
    prediction[:9] = False
    assert edges.hem_boundary_f1(prediction, target, 12, 2) == 1
    prediction[22:] = False
    assert edges.hem_boundary_f1(prediction, target, 12, 2) < .9


def test_failed_pilot_cannot_load(tmp_path):
    atomic_json(tmp_path / "result.json", dict(status="pilot_gate_failed"))
    with pytest.raises(ValueError, match="did not pass"):
        edges.load_refiner(tmp_path, None)
