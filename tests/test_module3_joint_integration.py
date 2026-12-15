"""Checks the new model/metric boundary rather than repeating head internals."""

import numpy as np
import pytest

from module3_joint_data import metadata_for_boxes
from module3_joint_evaluation import compact_output, protected_arrays


def test_refined_mask_uses_its_own_overlap_in_metrics():
    current = dict(
        labels=np.array([1, 3]),
        scores=np.array([0.8, 0.6]),
        masks=np.array([[[1, 0]], [[0, 1]]], bool),
        boxes=np.array([[0, 0, 1, 1], [1, 0, 2, 1]], float),
    )
    formal = dict(
        current,
        labels=np.array([1, 3, 3]),
        scores=np.array([0.8, 0.7, 0.5]),
        masks=np.array([[[1, 0]], [[0, 1]], [[1, 1]]], bool),
        boxes=np.array([[0, 0, 1, 1], [1, 0, 2, 1], [0, 0, 1, 1]], float),
        linked_baseline_indices=np.array([-1, -1, 0]),
    )
    record = dict(
        image_id="image",
        gt_labels=[3],
        baseline=dict(labels=[1, 3], mask_ious=[[0.3], [0.9]]),
    )
    pool = dict(
        ids=np.array([0, 0]),
        masks=np.array([[[1, 0]], [[1, 1]]], bool),
        mask_ious=np.array([[0.3], [0.85]]),
    )
    result = compact_output(record, current, formal, pool)
    assert result["mask_ious"] == [[0.3], [0.9], [0.85]]
    assert protected_arrays(current, formal)
    formal["scores"][0] = 0.9
    assert not protected_arrays(current, formal)


def test_metrics_refuse_an_unrecorded_new_mask():
    current = dict(
        labels=np.array([1]),
        masks=np.array([[[1, 0]]], bool),
        boxes=np.array([[0, 0, 1, 1]], float),
    )
    formal = dict(
        labels=np.array([1, 3]),
        masks=np.array([[[1, 0]], [[0, 1]]], bool),
        scores=np.array([0.8, 0.5]),
        linked_baseline_indices=np.array([-1, 0]),
        boxes=np.array([[0, 0, 1, 1], [0, 0, 1, 1]], float),
    )
    record = dict(
        image_id="i", gt_labels=[3], baseline=dict(labels=[1], mask_ious=[[0.4]])
    )
    pool = dict(
        ids=np.array([0]), masks=np.array([[[1, 0]]], bool), mask_ious=np.array([[0.4]])
    )
    with pytest.raises(ValueError, match="own evaluated overlap"):
        compact_output(record, current, formal, pool)


def test_missing_detector_metadata_is_not_filled_with_fake_values(monkeypatch):
    import module3_joint_data as data

    monkeypatch.setattr(
        data, "aggregate", lambda *a: (None, None, None, np.ones((1, 10), np.float32))
    )
    raw = dict(
        logits=np.zeros((1, 10)),
        boxes=np.array([[0, 0, 3, 3]], np.float32),
        width=10,
        height=10,
    )
    detector = type("Detector", (), dict(slots=[]))()
    with pytest.raises(ValueError, match="associated"):
        metadata_for_boxes(raw, np.array([[5, 5, 9, 9]], np.float32), detector)
    scores, phrases, links = metadata_for_boxes(
        raw, np.array([[0, 0, 3, 3]], np.float32), detector
    )
    assert scores.tolist() == [1.0] and phrases.shape == (1, 10) and links == [0]


def test_shared_g0_with_no_repair_avoids_all_model_calls(tmp_path):
    from PIL import Image
    from module3_joint_data import JointCapture

    image = tmp_path / "image.png"
    Image.new("RGB", (2, 2)).save(image)
    current = dict(
        labels=np.array([1, 3]),
        scores=np.array([0.8, 0.7]),
        is_supplement=np.array([False, False]),
        linked_baseline_indices=np.array([-1, -1]),
        masks=np.array([[[1, 0], [1, 0]], [[0, 1], [0, 1]]], bool),
        boxes=np.array([[0, 0, 1, 2], [1, 0, 2, 2]], np.float32),
    )
    capture = JointCapture(
        {"max_repair_candidates": 4, "refiner": {"iterations": [1, 2]}}, "cpu"
    )
    capture.native = lambda: pytest.fail("No mask needs a real encoder call")
    x, receipt = capture.capture(
        image,
        current,
        np.array([0, 1]),
        np.zeros((2, 2304), np.float32),
        np.zeros((2, 36), np.float32),
        {0: -0.1, 1: 10},
        refine_masks=True,
    )
    assert receipt["calls"] == dict(dino=0, sam_encode=0, sam_decode=0, fg_regions=0)
    assert x["x"].shape == (2, 2596)
    np.testing.assert_array_equal(x["masks"], current["masks"])
