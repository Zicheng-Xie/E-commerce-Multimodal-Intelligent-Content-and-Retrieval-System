"""Semantic adapter fitting, evidence isolation and full-policy evaluation checks."""

from pathlib import Path

import numpy as np
import pytest

import module3_semantic_v3_eval as evaluation
from multimodal_ecommerce.dress_inference import atomic_json
from multimodal_ecommerce.segmentation import sha256_file


def prediction(score, hard=True):
    count = 2 if hard else 1
    return dict(
        labels=np.array([1, 3][:count]),
        masks=np.ones((count, 4, 4), bool),
        boxes=np.tile(np.array([0, 0, 4, 4], np.float32), (count, 1)),
        scores=np.array([0.7, score][:count], np.float32),
        source=np.array(["native", "hard_verifier"][:count]),
        is_supplement=np.array([False, True][:count]),
        source_indices=np.array([0, 0][:count]),
        linked_baseline_indices=np.array([-1, 0][:count]),
        region_indices=np.array([0, 0][:count]),
    )


def record(name, kind, *, split="validation", hard=True):
    return dict(
        image_id=name,
        split=split,
        pair_id=name,
        native_count=1,
        labels=[1],
        native_scores=[float(np.float32(0.7))],
        gt_labels=[kind],
        mask_ious=[[1.0]],
        candidate_ids=[0],
        targets=[kind],
        hard_probabilities={"0": 0.6} if hard else {},
        raw_supplement_scores=[0.4 if kind == 3 else 0.9],
    )


class FakeData:
    def __init__(self, root):
        self.root = root
        self.root.mkdir(exist_ok=True)
        self.values = [record("a", 3), record("b", 1)]

    def catalog(self, role):
        path = self.root / "catalog" / f"{role}.json"
        if not path.exists():
            atomic_json(path, {"role": role})
        if not (self.root / f"{role}_features.json").exists():
            atomic_json(self.root / f"{role}_features.json", {"images": 2})
        if not (self.root / "feature_protocol.json").exists():
            atomic_json(self.root / "feature_protocol.json", {})

    def records(self, role):
        return iter(self.values)

    def rows(self, role):
        return self.values

    def load(self, role, row):
        value = prediction(
            0.4 if row["targets"][0] == 3 else 0.9, hard=bool(row["hard_probabilities"])
        )
        return None, None, value, None, None, None, None


class FakeFeatures:
    def load(self, role, row):
        positive = row["targets"][0] == 3
        vector = np.array([[1, 0, 0.1] if positive else [0, 1, 0.1]], np.float32)
        logits = np.array([[20, 0] if positive else [0, 20]], np.float32)
        return dict(
            ids=np.array([0]),
            features=vector,
            base_logits=logits,
            margin=np.array([0.2 if positive else -0.2]),
            paired_gt_features=vector.copy(),
            paired_gt_logits=logits.copy(),
        )


def semantic_arm(allow_new=False):
    return {
        "semantic": dict(
            head="semantic",
            alpha=1.0,
            beta=1.0,
            threshold=0.03,
            cap=2,
            allow_new=allow_new,
        )
    }


def test_expansion_does_not_require_teacher_for_immutable_old_dual(
    tmp_path, monkeypatch
):
    """Old dual additions never enter the teacher's editable candidate pool."""
    data = FakeData(tmp_path)
    row = record("old-dual", 3)
    row.update(
        native_count=3,
        labels=[1, 2, 1],
        native_scores=[0.7, 0.6, 0.5],
        mask_ious=[[1.0], [0.0], [0.0]],
        candidate_ids=[0, 1, 2],
        targets=[3, 0, 0],
        hard_probabilities={"1": 0.8},
        raw_supplement_scores=[0.4, 0.3, 0.2],
    )
    data.values = [row]
    current = dict(
        labels=np.array([1, 2, 1, 3, 3]),
        masks=np.ones((5, 4, 4), bool),
        boxes=np.tile(np.array([0, 0, 4, 4], np.float32), (5, 1)),
        scores=np.array([0.7, 0.6, 0.5, 0.4, 0.3], np.float32),
        source=np.array(
            ["native", "native", "native", "protected_dual", "hard_verifier"]
        ),
        is_supplement=np.array([False, False, False, True, True]),
        source_indices=np.array([0, 1, 2, 0, 1]),
        linked_baseline_indices=np.array([-1, -1, -1, 0, 1]),
        region_indices=np.array([0, 1, 2, 0, 1]),
    )
    data.load = lambda *_: (None, None, current, None, None, None, None)
    vectors = dict(
        ids=np.array([0, 1, 2]),
        features=np.eye(3, dtype=np.float32),
        base_logits=np.zeros((3, 2), np.float32),
        margin=np.array([0.2, 0.2, -0.2]),
    )
    features = type("Features", (), {"load": lambda self, *_: vectors})()
    monkeypatch.setattr(evaluation, "REFERENCE_ROOT", tmp_path / "missing-references")
    result = evaluation.evaluate_role(
        data,
        features,
        "development",
        semantic_arm(True),
        {("old-dual", 1): "uncertain"},
    )
    candidate = result["candidates"]["semantic"]
    assert candidate["teacher_failures"] == 0
    assert candidate["checks"]["complete_teacher_review"] is True
    assert candidate["checks"]["protected_arrays_exact"] is True


def test_fitting_uses_gt_class_and_preserves_seed42_when_repeat_added(tmp_path):
    data = FakeData(tmp_path)
    data.values = [
        record("train/a", 3, split="train"),
        record("train/b", 1, split="train"),
    ]
    first = evaluation.train_models(data, FakeFeatures())
    assert first["images"] == 2 and first["examples"] == 2
    assert first["training"]["hard_negatives"] == 1
    before = {
        head: sha256_file(Path(value["checkpoint"]))
        for head, value in first["models"].items()
    }
    second = evaluation.train_models(data, FakeFeatures(), include_seed7=True)
    assert second["repeatability"]["training"]["seed"] == 7
    assert before == {
        head: sha256_file(Path(value["checkpoint"]))
        for head, value in first["models"].items()
    }
    assert evaluation.train_models(data, FakeFeatures()) == first


def test_full_evaluation_counts_fp_removal_keeps_protected_curves_and_freezes(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(evaluation, "REFERENCE_ROOT", tmp_path / "no_references")
    data = FakeData(tmp_path)
    teacher = {("a", 0): "dress", ("b", 0): "non_dress"}
    result = evaluation.evaluate_role(
        data, FakeFeatures(), "development", semantic_arm(), teacher
    )
    candidate = result["candidates"]["semantic"]
    assert result["images"] == 2 and candidate["passed"]
    assert (
        candidate["supplements"]["predicted"]
        == candidate["supplements"]["correct"]
        == 1
    )
    assert candidate["supplements"]["removed_false"] == 1
    assert candidate["supplements"]["lost_correct"] == 0
    assert candidate["delta_pp"]["ap"] == 50.0
    assert candidate["checks"]["protected_curves_exact"]
    assert (
        evaluation.evaluate_role(
            data, FakeFeatures(), "development", semantic_arm(), teacher
        )
        == result
    )
    with pytest.raises(ValueError, match="evidence or policies changed"):
        evaluation.evaluate_role(
            data, FakeFeatures(), "development", semantic_arm(), {}
        )


def test_missing_required_teacher_stays_pending_and_cannot_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "REFERENCE_ROOT", tmp_path / "no_references")
    data = FakeData(tmp_path)
    result = evaluation.evaluate_role(
        data, FakeFeatures(), "development", semantic_arm(), {("a", 0): "dress"}
    )
    candidate = result["candidates"]["semantic"]
    assert candidate["teacher_failures"] == 1
    assert not candidate["checks"]["complete_teacher_review"]
    assert candidate["supplements"]["predicted"] == 2


def test_expansion_counts_new_unique_gt_and_requires_new_precision(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(evaluation, "REFERENCE_ROOT", tmp_path / "no_references")
    data = FakeData(tmp_path)
    data.values.append(record("c", 3, hard=False))
    teacher = {("a", 0): "dress", ("b", 0): "non_dress", ("c", 0): "dress"}
    result = evaluation.evaluate_role(
        data, FakeFeatures(), "development", semantic_arm(True), teacher
    )
    counts = result["candidates"]["semantic"]["supplements"]
    assert (
        counts["new_accepted"]
        == counts["new_correct"]
        == counts["net_new_targets"]
        == 1
    )
    assert counts["new_precision"] == 1.0
    assert result["candidates"]["semantic"]["passed"]


def test_selection_uses_natural_and_stress_retention_before_dev_ranking(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(evaluation, "REFERENCE_ROOT", tmp_path / "no_references")
    data = FakeData(tmp_path)
    teacher = {("a", 0): "dress", ("b", 0): "non_dress"}
    value = evaluation.evaluate_role(
        data, FakeFeatures(), "development", semantic_arm(), teacher
    )
    assert evaluation.select(value, value, value)["winner"] == "semantic"
    import copy

    stress = copy.deepcopy(value)
    stress["candidates"]["semantic"]["checks"]["correct_supplements_preserved"] = False
    decision = evaluation.select(value, stress, value)
    assert decision["winner"] is None
    assert not decision["checks"]["semantic"]["stress_correct_preserved"]


def test_policy_grid_is_finite_and_training_rejects_validation(tmp_path):
    assert len(evaluation.policies()) == 27
    data = FakeData(tmp_path)
    with pytest.raises(ValueError, match="Only official training"):
        evaluation.train_models(data, FakeFeatures())
