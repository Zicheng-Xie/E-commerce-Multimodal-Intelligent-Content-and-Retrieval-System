"""Focused AP50 supervision, no validation fitting, stable features and seed gates."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from multimodal_ecommerce.ap50_experiment import _features, choose_heads
from multimodal_ecommerce.ap50_head import (
    FEATURE_NAMES,
    FocusedPredictor,
    ap50_targets,
    extract_features,
    fit_head,
    head_probabilities,
    rescore,
)
from multimodal_ecommerce.ap50_run import select_train


def _prediction(labels=(1, 2, 3)):
    n = len(labels)
    return dict(
        labels=np.array(labels),
        scores=np.full(n, 0.4, np.float32),
        boxes=np.tile([0, 0, 8, 6], (n, 1)).astype(np.float32),
        masks=np.ones((n, 6, 8), bool),
        sam_quality=np.full(n, 1.1, np.float32),
        alias_scores=np.full((n, 10), 0.4, np.float32),
    )


def test_features_are_pixel_only_finite_and_keep_raw_quality(tmp_path: Path) -> None:
    """Feature extraction handles empty masks and uncalibrated native scores.

    Args:
        tmp_path: Temporary input pixels.
    """
    p = tmp_path / "image.png"
    Image.new("RGB", (8, 6), (50, 100, 150)).save(p)
    prediction = _prediction()
    features = extract_features(str(p), prediction)
    assert features.shape == (3, len(FEATURE_NAMES)) and np.isfinite(features).all()
    assert features[0, 1] == np.float32(1.1)
    prediction["masks"][:] = False
    assert np.isfinite(extract_features(str(p), prediction)).all()
    empty = extract_features(str(p), _prediction(()))
    assert empty.shape == (0, len(FEATURE_NAMES))
    assert list(inspect.signature(FocusedPredictor.predict).parameters) == [
        "self",
        "image_path",
    ]


def test_ap50_labels_require_matching_class_and_half_iou() -> None:
    """Correct class and the inclusive IoU boundary determine train targets."""
    labels = np.array([1, 2, 1, 3])
    gt = np.array([1, 3])
    overlaps = np.array([[0.5, 0], [1, 0], [0.49, 0], [0, 0.9]])
    assert np.array_equal(ap50_targets(labels, gt, overlaps), [1, 0, 0, 1])
    with pytest.raises(ValueError):
        ap50_targets(labels, gt, overlaps[:2])


def test_small_head_learns_and_seed_repeats() -> None:
    """Head learning changes quality ordering and repeats with the same seed."""
    x = np.zeros((40, len(FEATURE_NAMES)), np.float32)
    y = np.repeat([0, 1], 20).astype(np.float32)
    x[:, 0] = y
    settings = dict(
        threads=2,
        seed=42,
        architecture="linear",
        epochs=30,
        batch_size=20,
        learning_rate=dict(linear=0.05),
        weight_decay=0.0001,
    )
    a = fit_head(x, y, settings)
    b = fit_head(x, y, settings)
    assert a["losses"][-1] < a["losses"][0]
    assert np.array_equal(head_probabilities(x, a), head_probabilities(x, b))
    p = head_probabilities(x, a)
    assert p[20:].mean() > p[:20].mean()
    assert a["mean"][0].item() == 0.5


def test_rescore_is_class_local_and_dress_is_bitwise_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Learning upper scores leaves lower, dress and geometry untouched.

    Args:
        monkeypatch: Supplies known head probabilities without fitting a network.
    """
    import multimodal_ecommerce.ap50_head as module

    monkeypatch.setattr(
        module,
        "head_probabilities",
        lambda x, checkpoint: np.full(len(x), 0.8, np.float32),
    )
    baseline = _prediction()
    result = rescore(
        baseline, np.zeros((3, len(FEATURE_NAMES)), np.float32), {"1": {}}, 0.5
    )
    assert result["scores"][0] == pytest.approx(0.6)
    assert np.array_equal(result["scores"][1:], baseline["scores"][1:])
    assert np.array_equal(baseline["scores"], np.full(3, 0.4, np.float32))
    assert result["masks"] is baseline["masks"] and result["boxes"] is baseline["boxes"]
    with pytest.raises(ValueError):
        rescore(baseline, np.zeros((3, len(FEATURE_NAMES)), np.float32), {"3": {}}, 0.5)


def test_training_selection_excludes_all_validation_pixels(tmp_path: Path) -> None:
    """Official train selection is deterministic and never borrows validation.

    Args:
        tmp_path: Temporary source manifest.
    """
    path = tmp_path / "train.jsonl"
    rows = [
        dict(
            image_id=f"train/{i}",
            split="train",
            image_sha256=str(i),
            eligible=True,
            objects=[dict(category_id=1)],
        )
        for i in range(8)
    ]
    rows[2]["image_sha256"] = "1"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    cfg = dict(train_images=3, train_namespace="test:")
    selected = select_train(path, {"1"}, cfg)
    assert len(selected) == 3 and all(r["image_sha256"] != "1" for r in selected)
    assert selected == select_train(path, {"1"}, cfg)
    rows[0]["split"] = "test"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError):
        select_train(path, set(), cfg)


def test_one_seed_gain_cannot_pass_replication() -> None:
    """A high mean cannot hide a failing seed; categories choose independently."""
    baseline = dict(per_class={"1": dict(ap50=0.5), "2": dict(ap50=0.7)})
    settings: dict = dict(seeds=[42, 7], architectures=["linear", "mlp16"])
    evaluations = {}
    for arch in settings["architectures"]:
        for seed in settings["seeds"]:
            for c in ("1", "2"):
                value = 0.51 if c == "1" else 0.69
                if arch == "mlp16" and c == "1":
                    value = 0.8 if seed == 42 else 0.49
                evaluations[f"{arch}_{seed}_{c}"] = dict(
                    per_class={c: dict(ap50=value)}
                )
    choice = choose_heads(baseline, evaluations, settings)
    assert choice["selected_architectures"] == {"1": "linear"}
    assert choice["status"] == "upper_candidate" and not choice["automatic_adoption"]


def test_validation_feature_targets_rejected(tmp_path: Path) -> None:
    """A validation target array must never be treated as head training input.

    Args:
        tmp_path: Isolated cache with an intentionally leaked target array.
    """
    (tmp_path / "subsets").mkdir()
    (tmp_path / "features/validation").mkdir(parents=True)
    (tmp_path / "subsets/validation.jsonl").write_text(
        json.dumps(dict(image_id="validation/1")) + "\n"
    )
    np.savez(
        tmp_path / "features/validation/validation_1.npz",
        features=np.zeros((1, len(FEATURE_NAMES)), np.float32),
        predicted_labels=np.array([1]),
        targets=np.array([1]),
    )
    with pytest.raises(ValueError):
        _features(tmp_path, "validation")
