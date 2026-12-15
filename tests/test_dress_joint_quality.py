"""Mask quality supervision and deterministic, train-only quality fitting."""

from pathlib import Path

import numpy as np
import pytest
import torch

from multimodal_ecommerce.dress_joint_quality import (
    build_inputs,
    fit_quality,
    load_quality,
    make_targets,
    mask_thumbnail,
    predict_quality,
)


def data():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(17, 5)).astype(np.float32)
    q = np.array(
        [
            0,
            0.05,
            0.1,
            0.2,
            0.49,
            0.5,
            0.6,
            0.74,
            0.75,
            0.8,
            0.95,
            1,
            0.2,
            0.6,
            0.9,
            0,
            0.3,
        ]
    )
    y = make_targets(q[:, None], [3])
    cx = rng.normal(4, 1, size=(9, 5)).astype(np.float32)
    cy = make_targets(np.linspace(0, 1, 9)[:, None], [3])
    return x, y, cx, cy


def settings():
    return dict(epochs=5, batch_size=4, threads=1)


def assert_nested_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_nested_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            assert_nested_equal(a, b)
    else:
        assert left == right


def test_targets_supervise_partial_dress_and_use_dress_not_best_other_class():
    overlaps = np.array([[0.99, 0.3], [0.4, 0.5], [0.8, 0.75], [0, 0]])
    result = make_targets(overlaps, [1, 3])
    np.testing.assert_array_equal(
        result,
        np.array([[0.3, 0, 0], [0.5, 1, 0], [0.75, 1, 1], [0, 0, 0]], np.float32),
    )
    assert not np.any(result == -1)


def test_targets_no_dress_no_gt_and_empty_proposals():
    np.testing.assert_array_equal(
        make_targets([[0.9], [0.1]], [1]), np.zeros((2, 3), np.float32)
    )
    np.testing.assert_array_equal(
        make_targets(np.empty((2, 0)), []), np.zeros((2, 3), np.float32)
    )
    assert make_targets(np.empty((0, 1)), [3]).shape == (0, 3)


@pytest.mark.parametrize(
    "overlaps,labels",
    [([[float("nan")]], [3]), ([[1.1]], [3]), ([[0.1]], [4]), ([[0.1, 0.2]], [3])],
)
def test_invalid_iou_metadata_is_rejected(overlaps, labels):
    with pytest.raises(ValueError):
        make_targets(overlaps, labels)


def test_thumbnail_is_occupancy_not_boolean_nearest_neighbor():
    masks = np.zeros((2, 32, 32), bool)
    masks[0, ::2, ::2] = True
    masks[1] = True
    result = mask_thumbnail(masks)
    np.testing.assert_array_equal(result[0], np.full(256, 0.25, np.float32))
    np.testing.assert_array_equal(result[1], np.ones(256, np.float32))
    assert mask_thumbnail(np.empty((0, 4, 4), bool)).shape == (0, 256)


def test_join_requires_aligned_real_semantic_and_geometry_features():
    masks = np.ones((2, 10, 10), bool)
    semantic = np.full((2, 2304), 2, np.float32)
    geometry = np.full((2, 36), 3, np.float32)
    result = build_inputs(semantic, geometry, masks)
    assert result.shape == (2, 2596)
    np.testing.assert_array_equal(result[:, :2304], semantic)
    np.testing.assert_array_equal(result[:, 2304:2340], geometry)
    np.testing.assert_array_equal(result[:, 2340:], np.ones((2, 256), np.float32))
    with pytest.raises(ValueError, match="aligned"):
        build_inputs(semantic[:, :100], geometry, masks)
    with pytest.raises(ValueError, match="finite"):
        build_inputs(semantic * np.nan, geometry, masks)
    with pytest.raises(ValueError, match="binary"):
        build_inputs(semantic, geometry, masks.astype(float) * 0.5)


def test_training_scales_on_train_only_and_outputs_ordered_probabilities(tmp_path):
    x, y, cx, cy = data()
    receipt = fit_quality(
        x,
        y,
        cx,
        cy,
        settings(),
        tmp_path / "best.pt",
        42,
        {"train": "a", "calibration": "b"},
    )
    checkpoint = load_quality(receipt["best_checkpoint"])
    np.testing.assert_array_equal(
        checkpoint["mean"].numpy(), x.mean(0, dtype=np.float64).astype(np.float32)
    )
    assert not np.allclose(checkpoint["mean"].numpy(), np.concatenate((x, cx)).mean(0))
    assert receipt["partial_dress_train_examples"] == 5
    assert receipt["completed_epochs"] == 5 and receipt["updates"] == 25
    assert (
        receipt["best_epoch"]
        == min(receipt["history"], key=lambda r: r["calibration_loss"])["epoch"]
    )
    output = predict_quality(receipt["best_checkpoint"], cx)
    assert output.shape == (9, 3) and output.dtype == np.float32
    assert np.isfinite(output).all() and ((output >= 0) & (output <= 1)).all()
    assert (output[:, 2] <= output[:, 1]).all()
    assert predict_quality(checkpoint, np.empty((0, 5))).shape == (0, 3)
    with pytest.raises(ValueError, match="dimension"):
        predict_quality(checkpoint, np.empty((0, 4)))


def test_mid_epoch_resume_matches_continuous_weights_optimizer_and_rng(tmp_path):
    values = data()
    identity = {"manifest": "immutable", "protocol": "abc"}
    continuous = fit_quality(
        *values, settings(), tmp_path / "continuous.pt", 7, identity
    )
    interrupted = fit_quality(
        *values, settings(), tmp_path / "resumed.pt", 7, identity, stop_after_updates=7
    )
    assert interrupted["status"] == "interrupted" and interrupted["updates"] == 7
    resumed = fit_quality(
        *values, settings(), tmp_path / "resumed.pt", 7, identity, resume=True
    )
    assert resumed["history"] == continuous["history"]
    assert resumed["best_epoch"] == continuous["best_epoch"]
    a, b = load_quality(continuous["last_checkpoint"]), load_quality(
        resumed["last_checkpoint"]
    )
    for key in (
        "model",
        "optimizer",
        "torch_rng_state",
        "generator_state",
        "python_rng_state",
        "numpy_rng_state",
        "best_model",
    ):
        assert_nested_equal(a[key], b[key])
    np.testing.assert_array_equal(
        predict_quality(continuous["best_checkpoint"], values[2]),
        predict_quality(resumed["best_checkpoint"], values[2]),
    )


def test_protocol_data_or_configuration_change_rejects_resume(tmp_path):
    values = data()
    fit_quality(
        *values, settings(), tmp_path / "best.pt", 42, "original", stop_after_updates=2
    )
    with pytest.raises(ValueError, match="protocol changed"):
        fit_quality(
            *values, settings(), tmp_path / "best.pt", 42, "changed", resume=True
        )
    with pytest.raises(ValueError, match="protocol changed"):
        fit_quality(
            *values,
            {**settings(), "epochs": 6},
            tmp_path / "best.pt",
            42,
            "original",
            resume=True,
        )
    changed = (values[0].copy(), *values[1:])
    changed[0][0, 0] += 0.1
    with pytest.raises(ValueError, match="protocol changed"):
        fit_quality(
            *changed, settings(), tmp_path / "best.pt", 42, "original", resume=True
        )
    with pytest.raises(FileExistsError, match="resume"):
        fit_quality(*values, settings(), tmp_path / "best.pt", 42, "original")


def test_complete_resume_reuses_bytes_and_prediction_input_has_no_gt(tmp_path):
    import inspect

    values = data()
    receipt = fit_quality(*values, settings(), tmp_path / "best.pt", 42, "frozen")
    paths = [
        Path(receipt["best_checkpoint"]),
        Path(receipt["last_checkpoint"]),
        tmp_path / "best.json",
    ]
    before = {p: p.read_bytes() for p in paths}
    assert (
        fit_quality(
            *values, settings(), tmp_path / "best.pt", 42, "frozen", resume=True
        )
        == receipt
    )
    assert before == {p: p.read_bytes() for p in paths}
    assert tuple(inspect.signature(predict_quality).parameters) == ("checkpoint", "x")


@pytest.mark.parametrize(
    "config",
    [
        {"device": "auto"},
        {"epochs": 0},
        {"batch_size": False},
        {"learning_rate": 0},
        {"hidden_dims": 32},
    ],
)
def test_invalid_training_configuration_is_rejected(tmp_path, config):
    with pytest.raises(ValueError):
        fit_quality(*data(), config, tmp_path / "best.pt", 42, "frozen")
