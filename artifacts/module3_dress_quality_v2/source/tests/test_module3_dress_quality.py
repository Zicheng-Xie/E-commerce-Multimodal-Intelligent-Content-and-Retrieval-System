"""Dress quality boundaries, protected classes, prompt geometry and recovery."""

import copy
import inspect
from pathlib import Path

import numpy as np
import pytest

from multimodal_ecommerce.dress_quality import (
    BranchPredictor, gate, geometry_summary, prompt_boxes, quality_targets, score_branch)


def test_prompt_expands_only_dress_and_clips():
    boxes = np.array([[0, 0, 10, 10], [2, 2, 8, 8], [9, 9, 10, 10]], np.float32)
    old = boxes.copy()
    out = prompt_boxes(boxes, [1, 3, 3], 1.1, (10, 10))
    assert np.array_equal(boxes, old)
    assert np.array_equal(out[0], boxes[0])
    assert np.allclose(out[1], [1.7, 1.7, 8.3, 8.3])
    assert np.allclose(out[2], [8.95, 8.95, 10, 10])
    assert np.array_equal(prompt_boxes(boxes, [1, 3, 3], 1., (10, 10)), boxes)
    assert prompt_boxes(np.zeros((0, 4)), [], 1.05, (1, 1)).shape == (0, 4)
    with pytest.raises(ValueError):
        prompt_boxes(boxes, [1], 1.1, (10, 10))


def test_quality_targets_thresholds_wrong_class_and_empty():
    values = np.array([[.49, .99], [.5, 0], [.75, 0], [.95, 0], [1, 0]])
    assert np.allclose(quality_targets([3]*5, [3, 1], values, "quality"), [0, .1, .6, 1, 1])
    assert quality_targets([3]*5, [3, 1], values, "binary").tolist() == [0, 1, 1, 1, 1]
    assert quality_targets([3], [], np.zeros((1, 0)), "quality").tolist() == [0]
    assert quality_targets([], [3], np.zeros((0, 1)), "quality").shape == (0,)
    with pytest.raises(ValueError):
        quality_targets([3], [3], [[float("nan")]], "quality")


def test_geometry_independent_of_scores_and_zero_for_missing():
    row = dict(gt_labels=[3, 3], labels=[3, 1], scores=[.2, .9], mask_ious=[[.8, 0], [1, 0]])
    result = geometry_summary([row])["3"]
    assert result["mean_best_iou"] == .4
    assert result["coverage50"] == .5
    assert geometry_summary([dict(row, scores=[.9, .2])])["3"] == result


def synthetic_metrics():
    return dict(mean_ap=.4, per_class={str(c): dict(ap=.4, ap50=.6, ap75=.5) for c in (1, 2, 3)})


def test_gate_requires_all_metrics_geometry_and_protection():
    base = synthetic_metrics()
    candidate = copy.deepcopy(base)
    for key in ("ap", "ap50", "ap75"):
        candidate["per_class"]["3"][key] += .01
    candidate["mean_ap"] += .01/3
    bg = {"3": dict(mean_best_iou=.6, mean_best_dice=.7, coverage50=.8)}
    cg = {"3": dict(mean_best_iou=.61, mean_best_dice=.71, coverage50=.8)}
    assert gate(base, candidate, bg, cg)["passed"]
    assert not gate(base, candidate, bg, bg)["passed"]
    candidate["per_class"]["1"]["ap50"] -= .00001
    assert not gate(base, candidate, bg, cg)["passed"]


def test_scoring_does_not_change_protected_instances(monkeypatch):
    import multimodal_ecommerce.dress_quality as module
    raw = dict(labels=np.array([1, 2, 3]), boxes=np.zeros((3, 4)),
               masks=np.zeros((3, 2, 2), bool), scores=np.array([.3, .4, .5], np.float32))
    changed = dict(raw, masks=raw["masks"].copy())
    changed["masks"][2] = True
    monkeypatch.setattr(module, "apply_adaptation", lambda p, x, h: (dict(p, scores=np.array([.8, .7, .5])), []))
    monkeypatch.setattr(module, "head_probabilities", lambda x, h: np.array([.9]))
    result = score_branch(changed, np.zeros((3, 36)), raw, np.zeros((3, 36)), {}, {})
    assert np.allclose(result["scores"], [.8, .7, .7])
    assert result["masks"][2].all()
    assert np.array_equal(result["boxes"], raw["boxes"])


def test_predictor_signature_excludes_gt():
    assert list(inspect.signature(BranchPredictor.predict).parameters) == ["self", "image_path", "branches"]


def test_recovery_checks_branches_hashes_and_real_calls(tmp_path):
    from multimodal_ecommerce.dress_inference import atomic_json
    from multimodal_ecommerce.dress_quality_inference import completed, stem
    from multimodal_ecommerce.segmentation import sha256_file
    row = dict(image_id="x", image_sha256="img", annotation_sha256="gt")
    path = tmp_path / "array"
    path.write_text("data")
    r = dict(identity="p", branches=["G0", "G5"], image_sha256="img", annotation_sha256="gt",
             files={str(path): sha256_file(path)}, instances=2, dress_instances=1,
             calls=dict(dino=1, sam_encode=1, sam_decode=2))
    atomic_json(stem(tmp_path, "train", row).with_suffix(".json"), r)
    assert completed(tmp_path, "train", row, "p", ["G0", "G5"])
    with pytest.raises(ValueError):
        completed(tmp_path, "train", row, "p", ["G0", "G10"])
    r["calls"]["dino"] = 0
    atomic_json(stem(tmp_path, "train", row).with_suffix(".json"), r)
    with pytest.raises(ValueError):
        completed(tmp_path, "train", row, "p", ["G0", "G5"])


def test_soft_target_training_is_reproducible():
    from multimodal_ecommerce.ap50_head import fit_head, head_probabilities
    x = np.random.default_rng(42).normal(size=(12, 36)).astype(np.float32)
    y = np.linspace(0, 1, 12, dtype=np.float32)
    cfg = dict(threads=2, seed=42, architecture="linear", epochs=2, batch_size=4,
               learning_rate=dict(linear=.01), weight_decay=.0001)
    a, b = fit_head(x, y, cfg), fit_head(x, y, cfg)
    assert np.array_equal(head_probabilities(x, a), head_probabilities(x, b))
    assert np.array_equal(a["mean"].numpy(), x.mean(0))


def test_three_class_gt_replay_and_negative_predictions():
    from multimodal_ecommerce.regression_metrics import evaluate_curves
    row = dict(image_id="x", gt_labels=[1, 2, 3], labels=[1, 2, 3],
               scores=[.9, .8, .7], mask_ious=np.eye(3).tolist())
    gt = evaluate_curves([row], "mask_ious")
    assert all(v["ap"] == v["ap50"] == v["ap75"] == 1 for v in gt["per_class"].values())
    assert evaluate_curves([dict(row, labels=[2, 3, 1])], "mask_ious")["mean_ap"] == 0
    empty = dict(row, labels=[], scores=[], mask_ious=[])
    assert evaluate_curves([empty], "mask_ious")["mean_ap"] == 0


def test_selection_ties_prefer_smaller_expansion():
    from multimodal_ecommerce.dress_quality_study import sort_key
    m = synthetic_metrics()
    assert sort_key("G5_quality", m) < sort_key("G10_quality", m)


def test_manifests_reject_test_reserved_and_overlap():
    from multimodal_ecommerce.dress_inference import validate_manifests
    a = dict(image_id="a", image_sha256="a", split="train")
    b = dict(image_id="b", image_sha256="b", split="validation")
    groups = dict(train=[a], development=[b])
    validate_manifests(groups, dict(train=1, development=1), [])
    with pytest.raises(ValueError):
        validate_manifests(groups, dict(train=1, development=1), [b])
    with pytest.raises(ValueError):
        validate_manifests(dict(train=[a], development=[dict(b, split="test")]), dict(train=1, development=1), [])


def test_protocol_change_rejects_old_cache(tmp_path):
    from multimodal_ecommerce.dress_quality_inference import verify
    from multimodal_ecommerce.dress_inference import atomic_json
    from multimodal_ecommerce.segmentation import sha256_file
    f = tmp_path / "source.py"
    f.write_text("version1")
    atomic_json(tmp_path / "inference_protocol.json", dict(files={str(f): sha256_file(f)}, config=dict(manifests={})))
    verify(tmp_path)
    f.write_text("version2")
    with pytest.raises(ValueError):
        verify(tmp_path)
