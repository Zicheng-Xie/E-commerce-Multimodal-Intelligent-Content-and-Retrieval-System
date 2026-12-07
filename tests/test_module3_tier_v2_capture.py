"""Exercise conditional-view recovery and held-out gates without visual models."""

import numpy as np
import pytest

import module3_tier_v2_capture as capture
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.segmentation import sha256_file


class _Scorer:
    def __init__(self):
        self.calls = []
        self.fail = set()

    def score_views(self, image_path, current, indices, geometry, *, include_v0=False):
        index = int(indices[0])
        self.calls.append((image_path, index, include_v0))
        if index in self.fail:
            raise RuntimeError("frozen encoder failed")
        assert geometry.shape == (2, 36)
        assert len(current["labels"]) == 4
        return np.array(
            [[0.6 + 0.1 * index, 0.75, 0.80] if include_v0 else [0.75, 0.80]]
        )


def _study(tmp_path, monkeypatch):
    study = capture.Study.__new__(capture.Study)
    study.root = tmp_path
    study.params = {"v0_absolute_tolerance": 1e-6}
    study._rows = {}
    protocol = {"frozen": "view-protocol"}
    monkeypatch.setattr(study, "prepare", lambda: protocol)
    row = dict(image_id="train/000001", image_path="/image-only/input.jpg")
    marker = dict(
        prediction_sha256="frozen-prediction", features_sha256="frozen-features"
    )
    current = dict(
        labels=np.array([1, 2, 3, 3]),
        is_supplement=np.array([False, False, True, True]),
    )
    vectors = dict(ids=np.array([0, 1]), x=np.zeros((2, 36), dtype=np.float32))
    probabilities = {0: 0.6, 1: 0.7}
    monkeypatch.setattr(study, "_source", lambda role: (tmp_path, "source-identity"))
    monkeypatch.setattr(capture, "receipt", lambda *args: marker)
    monkeypatch.setattr(study, "rows", lambda role: [row])
    monkeypatch.setattr(
        study,
        "catalog",
        lambda role: [
            dict(
                image_id=row["image_id"],
                probabilities=probabilities,
                support={0: False, 1: False},
                review=[0, 1],
                source_receipt_sha256=digest(marker),
            )
        ],
    )
    monkeypatch.setattr(
        study,
        "_load",
        lambda role, row: (
            {},
            vectors,
            current,
            probabilities,
            {0: False, 1: False},
            [0, 1],
            marker,
        ),
    )
    scorer = _Scorer()
    monkeypatch.setattr(study, "_get_scorer", lambda: scorer)
    return study, row, marker, protocol, scorer


def test_successful_resume_keeps_immutable_science_summary_and_skips_views(
    tmp_path, monkeypatch
):
    study, _, _, _, scorer = _study(tmp_path, monkeypatch)
    first = study.capture("mining")
    path = tmp_path / "mining_views.json"
    saved = path.read_bytes()
    assert first["new"] == 2
    assert first["view_failures"] == 0
    assert len(scorer.calls) == 2

    second = study.capture("mining")

    assert second == first
    assert path.read_bytes() == saved
    assert len(scorer.calls) == 2
    assert second["records_sha256"] == first["records_sha256"]
    assert second["elapsed_this_resume_seconds"] == first["elapsed_this_resume_seconds"]


def test_failed_capture_records_error_continues_and_retry_repairs_it(
    tmp_path, monkeypatch
):
    study, row, _, _, scorer = _study(tmp_path, monkeypatch)
    scorer.fail = {0}
    first = study.capture("mining")

    assert first["triggered"] == 2
    assert first["view_failures"] == 1
    assert first["errors"] == [
        dict(
            image_id=row["image_id"],
            native_index=0,
            error="frozen encoder failed",
            error_type="RuntimeError",
        )
    ]
    assert not study._view_path("mining", row["image_id"], 0).exists()
    assert study._view_path("mining", row["image_id"], 1).is_file()
    assert [call[1] for call in scorer.calls] == [0, 1]

    scorer.fail.clear()
    repaired = study.capture("mining")

    assert repaired["triggered"] == 2
    assert repaired["view_failures"] == 0
    assert repaired["errors"] == []
    assert repaired["new"] == repaired["reused"] == 1
    assert [call[1] for call in scorer.calls] == [0, 1, 0]
    assert read(tmp_path / "mining_views.json") == repaired


@pytest.mark.parametrize(
    "changed", ["protocol", "source_receipt", "native_index", "image_id"]
)
def test_view_cache_rejects_old_protocol_source_or_candidate_identity(
    tmp_path, monkeypatch, changed
):
    study, row, marker, protocol, _ = _study(tmp_path, monkeypatch)
    study._capture_one("mining", row, 0)
    path = study._view_path("mining", row["image_id"], 0)
    value = read(path)
    if changed == "protocol":
        protocol["frozen"] = "new protocol"
    elif changed == "source_receipt":
        marker["features_sha256"] = "different features"
    else:
        value[changed] = 1 if changed == "native_index" else "train/other"
        atomic_json(path, value)

    with pytest.raises(ValueError, match="cache identity changed"):
        study._view("mining", row, 0, marker)


def test_completed_capture_refuses_changed_view_payload(tmp_path, monkeypatch):
    study, row, _, _, scorer = _study(tmp_path, monkeypatch)
    study.capture("mining")
    summary = (tmp_path / "mining_views.json").read_bytes()
    path = study._view_path("mining", row["image_id"], 0)
    value = read(path)
    value["scores"][1] = 0.25
    atomic_json(path, value)

    with pytest.raises(ValueError, match="Completed conditional-view capture changed"):
        study.capture("mining")
    assert (tmp_path / "mining_views.json").read_bytes() == summary
    assert len(scorer.calls) == 2


def test_pilot_checks_v0_before_accepting_new_view_receipt(tmp_path, monkeypatch):
    study, row, _, _, scorer = _study(tmp_path, monkeypatch)
    valid = study._capture_one("mining", row, 0, verify_v0=True)
    assert valid["v0_checked"] is True
    assert valid["v0_absolute_error"] == 0
    assert scorer.calls == [(row["image_path"], 0, True)]
    assert valid["scores"] == [0.6, 0.75, 0.8]
    assert valid["inference_gt_used"] is False
    assert valid["calls"] == dict(dino=0, sam=0, view_encoder_batches=6)

    other = dict(row, image_id="train/000002")
    monkeypatch.setattr(
        scorer, "score_views", lambda *args, **kwargs: np.array([[0.2, 0.8, 0.9]])
    )
    with pytest.raises(ValueError, match="V0 differs"):
        study._capture_one("mining", other, 0, verify_v0=True)
    assert not study._view_path("mining", other["image_id"], 0).exists()


@pytest.mark.parametrize(
    "role, rows",
    [
        ("calibration", [dict(image_id="train/1", split="train")]),
        (
            "calibration",
            [
                dict(image_id="train/1", split="train"),
                dict(image_id="train/1", split="train"),
            ],
        ),
        (
            "calibration",
            [
                dict(image_id="train/1", split="train"),
                dict(image_id="test/2", split="test"),
            ],
        ),
        (
            "calibration",
            [
                dict(image_id="train/1", split="train"),
                dict(image_id="validation/2", split="validation"),
            ],
        ),
        (
            "development",
            [
                dict(image_id="validation/1", split="validation"),
                dict(image_id="train/2", split="train"),
            ],
        ),
    ],
)
def test_rows_reject_wrong_counts_duplicates_and_official_splits(
    tmp_path, monkeypatch, role, rows
):
    study = capture.Study.__new__(capture.Study)
    study.root, study._rows = tmp_path, {}
    monkeypatch.setattr(capture, "COUNTS", {"calibration": 2, "development": 2})
    monkeypatch.setattr(capture, "iter_rows", lambda path: iter(rows))
    with pytest.raises(ValueError, match="official split or frozen count"):
        study.rows(role)
    assert study._rows == {}


def test_rows_accept_frozen_split_and_unknown_test_role_is_rejected(
    tmp_path, monkeypatch
):
    study = capture.Study.__new__(capture.Study)
    study.root, study._rows = tmp_path, {}
    expected = [
        dict(image_id="train/1", split="train"),
        dict(image_id="train/2", split="train"),
    ]
    monkeypatch.setattr(capture, "COUNTS", {"calibration": 2})
    monkeypatch.setattr(capture, "iter_rows", lambda path: iter(expected))
    assert study.rows("calibration") == expected
    with pytest.raises(ValueError, match="Unknown conditional-view cohort"):
        study.rows("test")


@pytest.mark.parametrize(
    "failure", ["failed_gate", "no_winner", "changed_decision", "changed_evidence"]
)
def test_fresh_gate_refuses_failed_or_mutated_evidence_before_loading_models(
    tmp_path, monkeypatch, failure
):
    study = capture.Study.__new__(capture.Study)
    study.root = tmp_path
    decision = tmp_path / "decision.json"
    evidence = tmp_path / "formal.json"
    atomic_json(decision, dict(winner="policy"))
    atomic_json(evidence, dict(passed=True))
    gate = dict(
        passed=True,
        decision_sha256=sha256_file(decision),
        evidence={evidence.name: sha256_file(evidence)},
    )
    if failure == "failed_gate":
        gate["passed"] = False
    elif failure == "no_winner":
        atomic_json(decision, dict(winner=None))
        gate["decision_sha256"] = sha256_file(decision)
    elif failure == "changed_decision":
        atomic_json(decision, dict(winner="different policy"))
    else:
        atomic_json(evidence, dict(passed=False))
    atomic_json(tmp_path / "historical_gate.json", gate)

    def forbidden(*args, **kwargs):
        raise AssertionError("Fresh data or model accessed before the historical gate")

    monkeypatch.setattr(study, "prepare", forbidden)
    monkeypatch.setattr(study, "rows", forbidden)
    monkeypatch.setattr(capture, "Forward", forbidden)
    with pytest.raises(ValueError, match="frozen passing historical gates"):
        study._capture_fresh("image_confirmation")
