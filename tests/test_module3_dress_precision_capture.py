"""Check resume behavior and the required history gate before real inference."""

import pytest

import module3_dress_precision_capture as capture
from multimodal_ecommerce.dress_inference import atomic_json
from multimodal_ecommerce.segmentation import sha256_file


def test_complete_receipts_resume_without_launching_a_model(tmp_path, monkeypatch):
    row = dict(image_id="train/000001")
    receipt = dict(reused=False, calls={"dino": 1}, seconds=3.0, max_rss=123)
    monkeypatch.setattr(capture, "protocol", lambda _: "fixed")
    monkeypatch.setattr(capture, "capture_rows", lambda *_: [row])
    monkeypatch.setattr(capture, "receipt", lambda *_: receipt)

    def unexpected(*args, **kwargs):
        raise AssertionError("An image already has a verified capture")

    monkeypatch.setattr(capture.subprocess, "Popen", unexpected)
    initial = capture.capture(tmp_path, "mining", 1024, workers=2)
    summary = capture.summary_path(tmp_path, "mining", 1024)
    saved_at = summary.stat().st_mtime_ns
    assert capture.capture(tmp_path, "mining", 1024, workers=3) == initial
    assert summary.stat().st_mtime_ns == saved_at


def test_new_confirmation_rejects_failed_or_changed_history(tmp_path, monkeypatch):
    rows = [{"image_id": "validation/000001"}]
    monkeypatch.setattr(capture, "rows", lambda *_: rows)
    decision, history, reviewed = (tmp_path / name for name in
                                   ("decision.json", "formal_evaluation.json", "reviewed_evaluation.json"))
    gate = tmp_path / "historical_gate.json"
    atomic_json(decision, {"winner": "C"})
    atomic_json(history, {"passed": True})
    atomic_json(reviewed, {"passed": True})
    record = dict(passed=False, decision_sha256=sha256_file(decision),
                  evidence={p.name: sha256_file(p) for p in (history, reviewed)})
    atomic_json(gate, record)
    with pytest.raises(ValueError, match="passing both historical sets"):
        capture.capture_rows(tmp_path, "group_confirmation")

    record["passed"] = True
    atomic_json(gate, record)
    assert capture.capture_rows(tmp_path, "image_confirmation") == rows
    atomic_json(history, {"passed": False})
    with pytest.raises(ValueError, match="passing both historical sets"):
        capture.capture_rows(tmp_path, "image_confirmation")
