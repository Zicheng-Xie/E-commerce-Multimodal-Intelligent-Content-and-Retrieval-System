"""Batch semantic reviews preserve high-score jobs and separate failures from uncertainty."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

import module3_semantic_v3_review as review
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import save_prediction
from multimodal_ecommerce.segmentation import sha256_file


def fixture(tmp_path, monkeypatch, *, fail=False, label="uncertain"):
    image = tmp_path / "image.png"
    Image.new("RGB", (8, 8)).save(image)
    prediction = tmp_path / "prediction.npz"
    pred = dict(
        labels=np.array([1, 2, 1]),
        boxes=np.tile([0, 0, 8, 8], (3, 1)).astype(np.float32),
        scores=np.array([0.9, 0.8, 0.7], np.float32),
        masks=np.ones((3, 8, 8), bool),
        is_supplement=np.zeros(3, bool),
    )
    save_prediction(prediction, pred, (8, 8))
    record = dict(
        image_id="validation/000001",
        image_path=str(image),
        image_sha256=sha256_file(image),
        prediction_path=str(prediction),
        candidate_ids=[0, 1, 2],
        current_supplements=[[0, 0.8]],
        hard_probabilities={"0": 0.99},
        gt_labels=[3],
        targets=[3, 2, 1],
    )
    data = SimpleNamespace(root=tmp_path, records=lambda _: iter([record]))
    calls = []
    identity = dict(model="fake-model", digest="frozen")

    class FakeTeacher:
        def __init__(self, model, root):
            self.identity = identity

        def judge(self, image_path, mask, box):
            assert image_path == str(image)
            assert mask.dtype == bool and box.shape == (4,)
            calls.append("judge")
            if fail:
                raise review.TeacherError("temporary")
            raw = tmp_path / ("raw_" + str(len(calls)) + ".json")
            atomic_json(raw, dict(visible_evidence="原图和局部"))
            return dict(
                label=label,
                prompts=[dict(receipt_path=str(raw), receipt_sha256=sha256_file(raw))],
                seconds=1,
            )

        def close(self):
            calls.append("close")

    monkeypatch.setattr(review, "Teacher", FakeTeacher)
    monkeypatch.setattr(review.time, "sleep", lambda _: None)
    return review.Reviews(data), record, calls


def test_high_probability_current_hard_is_reviewed_and_true_uncertainty_retained(
    tmp_path, monkeypatch
):
    study, row, calls = fixture(tmp_path, monkeypatch)
    result = study.collect("development", model="fake-model")
    assert result["jobs"] == result["completed"] == 1
    assert result["labels"] == {"uncertain": 1}
    assert study.labels("development") == {("validation/000001", 0): "uncertain"}
    assert calls == ["judge", "close"]
    again = study.collect("development", model="fake-model")
    assert again == result
    assert calls == ["judge", "close", "close"]


def test_expansion_reviews_positive_margin_rejected_regions_and_keeps_old_jobs(
    tmp_path, monkeypatch
):
    study, row, calls = fixture(tmp_path, monkeypatch, label="dress")
    result = study.collect(
        "development",
        model="fake-model",
        expansion=True,
        margins_by_image={row["image_id"]: {0: -0.1, 1: 0.031, 2: 0.03}},
        threshold=0.03,
    )
    assert result["jobs"] == 2
    assert set(study.labels("development")) == {
        (row["image_id"], 0),
        (row["image_id"], 1),
    }
    assert result["selection"]["expansion"] is True
    assert calls.count("judge") == 2


def test_missing_expansion_semantic_evidence_fails_before_teacher(
    tmp_path, monkeypatch
):
    study, row, calls = fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="complete frozen margins"):
        study.collect("development", model="fake-model", expansion=True)
    with pytest.raises(ValueError, match="missing or nonfinite"):
        study.collect(
            "development",
            model="fake-model",
            expansion=True,
            margins_by_image={row["image_id"]: {0: 0.0, 1: float("nan"), 2: 0.1}},
        )
    assert calls == []


def test_failure_remains_pending_after_three_attempts_and_is_not_uncertain(
    tmp_path, monkeypatch
):
    study, row, calls = fixture(tmp_path, monkeypatch, fail=True)
    result = study.collect("development", model="fake-model")
    assert result["status"] == "pending" and result["completed"] == 0
    assert len(result["errors"][0]["attempts"]) == 3
    assert result["labels"] == {}
    assert study.labels("development") == {}
    assert calls == ["judge", "judge", "judge", "close"]


def test_changed_raw_response_and_prediction_refuse_cached_labels(
    tmp_path, monkeypatch
):
    study, row, calls = fixture(tmp_path, monkeypatch)
    study.collect("development", model="fake-model")
    job = study._path("development", {"image_id": row["image_id"], "native_index": 0})
    value = read(job)
    raw = Path(value["result"]["prompts"][0]["receipt_path"])
    raw.write_text('{"tampered":true}')
    with pytest.raises(ValueError, match="raw prompt receipt"):
        study.labels("development")


def test_default_model_requires_frozen_completed_pilot(tmp_path, monkeypatch):
    study, row, calls = fixture(tmp_path, monkeypatch)
    atomic_json(
        tmp_path / "teacher_pilot" / "decision.json",
        dict(winner=None, status="incomplete"),
    )
    with pytest.raises(ValueError, match="complete frozen model selection"):
        study.collect("development")
    assert calls == []
