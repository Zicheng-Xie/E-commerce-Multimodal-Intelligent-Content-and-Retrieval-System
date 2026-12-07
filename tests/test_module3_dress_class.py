import inspect

import numpy as np
import pytest

from multimodal_ecommerce.dress_binary import apply_binary, binary_targets
from multimodal_ecommerce.dress_class_evaluation import attribution, selection_gate
from multimodal_ecommerce.dress_class_inference import (
    DressPromptPredictor, completed, image_stem, validate_task,
)
from multimodal_ecommerce.dress_inference import atomic_json
from multimodal_ecommerce.segmentation import sha256_file


def test_binary_train_only_uses_eligible_predictions_with_clear_matches():
    overlaps = [[0.71, 0.2], [0.05, 0.8], [0.71, 0.69], [0.3, 0.1], [0.98, 0.0]]
    labels = binary_targets([1, 2, 2, 1, 3], [3, 1], overlaps)
    assert labels.tolist() == [1, 0, -1, -1, -1]


def test_binary_preserves_geometry_and_untouched_scores(monkeypatch):
    monkeypatch.setattr("multimodal_ecommerce.dress_binary.head_probabilities",
                        lambda x, c: np.full(len(x), .8, np.float32))
    pred = dict(labels=np.array([1, 2, 3]), scores=np.array([.6, .7, .4]),
                original_detection_scores=np.array([.5, .5, .4]),
                boxes=np.zeros((3, 4)), masks=np.ones((3, 4, 5), bool))
    out, changed = apply_binary(pred, np.zeros((3, 36)), np.array([.85, .849, .99], np.float32), .85, {})
    assert changed.tolist() == [True, False, False]
    assert out["labels"].tolist() == [3, 2, 3]
    assert pred["labels"].tolist() == [1, 2, 3]
    assert out["scores"].tolist() == pytest.approx([.65, .7, .4])
    assert out["boxes"] is pred["boxes"] and out["masks"] is pred["masks"]


def test_attribution_tracks_whole_wrong_recovery_and_true_upper_false_change():
    image = {"image_id": "validation/one"}
    masks = np.ones((2, 5, 5), bool)
    before = dict(labels=np.array([1, 1]), masks=masks)
    after = dict(labels=np.array([3, 3]), masks=masks, scores=np.array([.8, .7]))
    e = dict(target=0, leaf_category_id=10, extent_proxy="shorter_in_image")
    old_diag = dict(targets=[dict(e, reasons=["whole_wrong_without_correct"])])
    new_diag = dict(targets=[dict(e, reasons=["correct_candidate_present"])])
    compact = dict(gt_labels=[3, 1], mask_ious=[[.8, .2], [.1, .85]])
    changes = attribution(image, before, after, old_diag, new_diag, compact)
    assert [r["reason"] for r in changes["restored"]] == ["whole_wrong_class_recovered"]
    assert [r["outcome"] for r in changes["edits"]] == ["correct_dress", "incorrect_or_ambiguous_dress"]


def test_gate_checks_protected_classes_and_actionable_corrections():
    def result(other50, ap, ap50):
        return dict(per_class={
            "1": dict(ap=.3, ap50=other50, ap75=.4),
            "2": dict(ap=.3, ap50=.5, ap75=.4),
            "3": dict(ap=ap, ap50=ap50, ap75=.4)})
    old = result(.5, .4, .5)
    good = result(.5, .405, .505)
    d0 = dict(counts=dict(whole_wrong_without_correct=9))
    d1 = dict(counts=dict(whole_wrong_without_correct=7, whole_wrong_class_recovered=2,
                          incorrect_or_ambiguous_dress=1))
    cfg = dict(min_dress_gain=.005, max_protected_ap_drop=.005)
    assert selection_gate(old, good, d0, d1, cfg)["passed"]
    assert not selection_gate(old, result(.4999, .405, .505), d0, d1, cfg)["passed"]
    d1["counts"]["incorrect_or_ambiguous_dress"] = 2
    assert not selection_gate(old, good, d0, d1, cfg)["passed"]


def test_verified_receipt_rejects_other_prompt_wrong_calls_and_tampering(tmp_path):
    row = dict(image_id="validation/123", image_sha256="img", annotation_sha256="gt")
    p = image_stem(tmp_path, "development", "one_piece", row)
    p.parent.mkdir(parents=True)
    for suffix in (".npz", ".features.npz"):
        p.with_suffix(suffix).write_bytes(b"sample")
    receipt = dict(row, arm="one_piece", split="development", identity="protocol",
                   calls=dict(dino=1, sam_encode=0, sam_decode=0), instances=0,
                   prediction_sha256=sha256_file(p.with_suffix(".npz")),
                   features_sha256=sha256_file(p.with_suffix(".features.npz")),
                   historical_prediction_reused=False, inference_gt_used=False)
    atomic_json(p.with_suffix(".json"), receipt)
    assert completed(tmp_path, "development", "one_piece", row, "protocol")
    with pytest.raises(ValueError):
        completed(tmp_path, "development", "one_piece", row, "different")
    receipt["calls"]["dino"] = 0
    atomic_json(p.with_suffix(".json"), receipt)
    with pytest.raises(ValueError):
        completed(tmp_path, "development", "one_piece", row, "protocol")
    receipt["calls"]["dino"] = 1
    atomic_json(p.with_suffix(".json"), receipt)
    p.with_suffix(".npz").write_bytes(b"wrong")
    with pytest.raises(ValueError):
        completed(tmp_path, "development", "one_piece", row, "protocol")


def test_no_gt_in_predictor_and_no_heldout_in_worker(tmp_path):
    params = inspect.signature(DressPromptPredictor.predict).parameters
    assert set(params) == {"self", "image_path", "branches"}
    spec = {"config": {"prompts": {"v4": "dress", "one_piece": "one-piece dress"}},
            "manifests": {"train": "train", "development": "dev", "formal": "formal"}}
    for split, arm in [("test", "v4"), ("confirmation", "v4"), ("train", "one_piece")]:
        with pytest.raises(ValueError):
            validate_task(tmp_path, spec, split, arm)


def test_decoder_lora_initial_parity_and_gradient_isolation():
    import torch
    from multimodal_ecommerce.dress_edge_lora import LowRankLinear

    base = torch.nn.Linear(8, 4)
    x = torch.randn(3, 8)
    expected = base(x).detach()
    wrapped = LowRankLinear(base)
    assert torch.equal(wrapped(x), expected)
    wrapped(x).square().sum().backward()
    assert base.weight.grad is None and base.bias.grad is None
    assert torch.count_nonzero(wrapped.up.weight.grad)
