"""Meaningful regression checks for dress routing, supervision and fresh forwards."""

import inspect

import numpy as np
import pytest

from multimodal_ecommerce.dress_inference import instrument, validate_manifests
from multimodal_ecommerce.dress_repair import (
    apply_adaptation,
    classification_targets,
    diagnose_dresses,
    route_labels,
    upgrade_gate,
)


def test_classification_labels_and_ignored_ambiguity():
    x = np.array(
        [
            [0.6, 0.2, 0.1],
            [0.1, 0.2, 0.7],
            [0.01, 0.02, 0.03],
            [0.3, 0.2, 0.1],
            [0.6, 0.55, 0.1],
            [0.5, 0.1, 0.1],
        ]
    )
    assert classification_targets([1, 2, 3], x).tolist() == [1, 3, 0, -1, -1, 1]
    assert classification_targets([], np.zeros((2, 0))).tolist() == [0, 0]


def test_classification_rejects_invalid_overlaps():
    with pytest.raises(ValueError):
        classification_targets([1], [[float("nan")]])
    with pytest.raises(ValueError):
        classification_targets([4], [[0.5]])


def test_routing_only_dress_transitions_and_never_background_delete():
    labels = np.array([1, 2, 3, 1, 3, 2])
    p = np.array(
        [
            [0.01, 0.04, 0.05, 0.9],
            [0.01, 0.03, 0.06, 0.9],
            [0.01, 0.91, 0.04, 0.04],
            [0.01, 0.03, 0.93, 0.03],
            [0.96, 0.01, 0.01, 0.02],
            [0.01, 0.05, 0.04, 0.9],
        ]
    )
    new, changes = route_labels(labels, p, 0.9)
    assert new.tolist() == [3, 3, 1, 1, 3, 3]
    assert len(changes) == 4
    assert len(new) == len(labels)


def test_routing_threshold_and_margin():
    p = np.array([[0.0, 0.1, 0.0, 0.9], [0.0, 0.3, 0.0, 0.7]])
    new, _ = route_labels(np.array([1, 1]), p, 0.9)
    assert new.tolist() == [3, 1]
    empty, changes = route_labels([], np.zeros((0, 4)), 0.8)
    assert len(empty) == 0 and changes == []


def _metrics():
    return dict(
        mean_ap=0.4,
        per_class={str(c): dict(ap=0.4, ap50=0.6, ap75=0.4) for c in [1, 2, 3]},
    )


def test_upgrade_exact_boundary_and_class_protection():
    from copy import deepcopy

    cfg = dict(
        minimum_dress_ap_gain=0.01,
        minimum_dress_ap50_gain=0.01,
        maximum_upper_lower_ap_ap75_drop=0.005,
    )
    b = _metrics()
    c = deepcopy(b)
    c["mean_ap"] += 0.003
    c["per_class"]["3"].update(ap=0.41, ap50=0.61)
    assert upgrade_gate(b, c, cfg)["passed"]
    c["per_class"]["1"]["ap50"] -= 0.00001
    assert not upgrade_gate(b, c, cfg)["passed"]


def test_mask_pair_is_diagnostic_not_automatic_merge():
    gt = np.ones((1, 10, 10), bool)
    masks = np.zeros((2, 10, 10), bool)
    masks[0, :5] = True
    masks[1, 5:] = True
    pred = dict(
        labels=np.array([1, 2]),
        masks=masks,
        boxes=np.array([[0, 0, 10, 5], [0, 5, 10, 10]]),
    )
    row = dict(image_id="v/1", objects=[dict(category_id=10)])
    result = diagnose_dresses(
        row, pred, np.array([[0.5], [0.5]]), np.array([[0.5], [0.5]]), [3], gt
    )
    assert result["counts"]["split_geometric_candidate"] == 1
    assert result["targets"][0]["visual_confirmation"] == "not_reviewed"
    assert len(pred["masks"]) == 2


def test_applied_scores_start_from_native_and_preserve_masks(monkeypatch):
    import multimodal_ecommerce.dress_repair as module

    monkeypatch.setattr(
        module, "head_probabilities", lambda x, h: np.full(len(x), h, dtype=np.float32)
    )
    monkeypatch.setattr(
        "multimodal_ecommerce.ap50_head.head_probabilities",
        lambda x, h: np.full(len(x), h, dtype=np.float32),
    )
    raw = dict(
        labels=np.array([1, 2, 3]),
        scores=np.array([0.4, 0.4, 0.4], np.float32),
        boxes=np.zeros((3, 4)),
        masks=np.ones((3, 2, 2), bool),
    )
    out, changes = apply_adaptation(
        raw, np.zeros((3, 36), np.float32), {"1": 0.8, "2": 0.6}, 0.9
    )
    np.testing.assert_allclose(out["scores"], [0.6, 0.5, 0.65])
    assert out["masks"] is raw["masks"] and not changes
    with pytest.raises(ValueError):
        apply_adaptation(out, np.zeros((3, 36), np.float32), {"1": 0.8, "2": 0.6})
    assert "gt" not in inspect.signature(apply_adaptation).parameters


def test_manifest_test_and_overlap_rejected():
    def row(i, split):
        return dict(image_id=i, image_sha256=i, split=split)

    groups = dict(
        train=[row("a", "train")],
        development=[row("b", "validation")],
        formal=[row("c", "validation")],
    )
    counts = dict(train=1, development=1, formal=1)
    validate_manifests(groups, counts, [])
    with pytest.raises(ValueError):
        validate_manifests(groups, counts, [row("b", "validation")])
    groups["formal"][0]["split"] = "test"
    with pytest.raises(ValueError):
        validate_manifests(groups, counts, [])


def test_forward_receipts_count_actual_calls():
    from types import SimpleNamespace

    class Model:
        def requires_grad_(self, x):
            return self

        def forward(self, x):
            return x

    engine = SimpleNamespace(
        dino=Model(),
        sam=Model(),
        sam_predictor=SimpleNamespace(
            set_image=lambda x: x, predict_torch=lambda **kw: kw
        ),
    )
    counter = instrument(SimpleNamespace(engine=engine))
    assert counter == dict(dino=0, sam_encode=0, sam_decode=0)
    engine.dino.forward(1)
    engine.sam_predictor.set_image(2)
    engine.sam_predictor.predict_torch(boxes=3)
    assert counter == dict(dino=1, sam_encode=1, sam_decode=1)


def test_classifier_learns_and_repeats_with_same_seed():
    import torch
    from multimodal_ecommerce.dress_repair import (
        classifier_probabilities,
        fit_classifier,
    )

    rng = np.random.default_rng(9)
    y = np.repeat(np.arange(4), 24)
    x = rng.normal(0, 0.1, (len(y), 36)).astype(np.float32)
    x[np.arange(len(y)), y] += 4
    cfg = dict(
        threads=2,
        seed=42,
        minimum_positive_and_negative=20,
        learning_rate={"mlp16": 0.01},
        weight_decay=0.0001,
        epochs=30,
        batch_size=128,
    )
    a = fit_classifier(x, y, cfg)
    b = fit_classifier(x, y, cfg)
    probabilities = classifier_probabilities(x, a)
    assert (probabilities.argmax(1) == y).mean() > 0.95
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    assert a["losses"][-1] < a["losses"][0]
    assert "optimizer" in a and "generator_state" in a


def test_v3_rejects_release_without_passed_gates():
    from multimodal_ecommerce.dress_runtime import verify_v3

    with pytest.raises(ValueError, match="passed gates"):
        verify_v3(dict(schema_version=3, effective_mask_mode="hq_only"), lambda p: {})


def test_resume_checks_real_receipts_and_changed_files(tmp_path):
    from multimodal_ecommerce.dress_inference import completed, paths
    from multimodal_ecommerce.grounded_segmentation import dump, save_prediction
    from multimodal_ecommerce.segmentation import sha256_file

    row = dict(
        image_id="validation/1", image_sha256="image", annotation_sha256="annotation"
    )
    stem = paths(tmp_path, "development", row)
    stem.parent.mkdir(parents=True)
    raw = dict(
        labels=np.array([3]),
        boxes=np.array([[0, 0, 2, 2]], np.float32),
        scores=np.array([0.8]),
        masks=np.ones((1, 2, 2), bool),
    )
    save_prediction(stem.with_suffix(".npz"), raw, (2, 2))
    np.savez(stem.with_suffix(".features.npz"), features=np.zeros((1, 36)))
    receipt = dict(
        identity="protocol",
        image_sha256="image",
        annotation_sha256="annotation",
        prediction_sha256=sha256_file(stem.with_suffix(".npz")),
        features_sha256=sha256_file(stem.with_suffix(".features.npz")),
        calls=dict(dino=1, sam_encode=1, sam_decode=1),
        instances=1,
    )
    dump(stem.with_suffix(".json"), receipt)
    assert completed(tmp_path, "development", row, "protocol", True) == receipt
    with pytest.raises(ValueError, match="identity"):
        completed(tmp_path, "development", row, "new-prompt-protocol")
    receipt["calls"]["dino"] = 0
    dump(stem.with_suffix(".json"), receipt)
    with pytest.raises(ValueError, match="forwards"):
        completed(tmp_path, "development", row, "protocol")


def test_new_class_scores_are_computed_once_from_detector(monkeypatch):
    import multimodal_ecommerce.dress_repair as module

    monkeypatch.setattr(
        module, "head_probabilities", lambda x, h: np.full(len(x), h, dtype=np.float32)
    )
    monkeypatch.setattr(
        "multimodal_ecommerce.ap50_head.head_probabilities",
        lambda x, h: np.full(len(x), h, dtype=np.float32),
    )
    monkeypatch.setattr(
        module,
        "classifier_probabilities",
        lambda x, h: np.array([[0.01, 0.02, 0.02, 0.95]]),
    )
    raw = dict(
        labels=np.array([1]),
        scores=np.array([0.4], np.float32),
        masks=np.ones((1, 2, 2), bool),
        boxes=np.array([[0, 0, 2, 2]]),
    )
    result, changes = apply_adaptation(
        raw,
        np.zeros((1, 36), np.float32),
        {"1": 0.8, "2": 0.6},
        dress_head=0.9,
        classifier={},
        threshold=0.9,
    )
    assert result["labels"].tolist() == [3]
    np.testing.assert_allclose(result["scores"], [0.65])
    assert result["original_labels"].tolist() == [1] and len(changes) == 1
