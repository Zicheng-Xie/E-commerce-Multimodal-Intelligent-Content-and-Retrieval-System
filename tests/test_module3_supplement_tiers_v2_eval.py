"""Exercise independent V2 selection, compact accounting, and stopping gates."""

from types import SimpleNamespace

import numpy as np
import pytest

import module3_supplement_tiers_v2 as experiment
from multimodal_ecommerce.dress_inference import atomic_json


def _candidate(*, passed=True, false_positives=2, ap=0.5):
    return dict(
        passed=passed,
        checks=dict(
            protected_arrays_exact=True,
            protected_curves_exact=True,
            correct_supplements_preserved=True,
            complete_review=True,
            fewer_formal_false_positives=True,
        ),
        supplements=dict(false_positives=false_positives),
        curves=dict(per_class={"3": dict(ap=ap, ap50=0.7, ap75=0.6)}),
    )


def test_calibration_retains_all_correct_targets_and_uses_natural_fp_reduction():
    natural, stress = _candidate(), _candidate()
    stress["checks"]["fewer_formal_false_positives"] = False
    assert experiment.calibration_eligible(natural, stress)
    stress["checks"]["correct_supplements_preserved"] = False
    assert not experiment.calibration_eligible(natural, stress)
    stress["checks"]["correct_supplements_preserved"] = True
    natural["checks"]["fewer_formal_false_positives"] = False
    assert not experiment.calibration_eligible(natural, stress)


def test_unique_winner_requires_calibration_then_ranks_false_positives_first(tmp_path):
    for name in ("calibration_decision.json", "development.json"):
        atomic_json(tmp_path / name, {})
    names = list(experiment.policies())
    candidates = {name: _candidate() for name in names}
    candidates[names[2]] = _candidate(false_positives=0, ap=0.9)
    candidates[names[1]] = _candidate(false_positives=1, ap=0.49)
    calibration = dict(eligible=names[:2])
    result = experiment.select(tmp_path, calibration, dict(candidates=candidates))
    assert result["winner"] == names[1]
    assert result["selected_policy"] == experiment.policies()[names[1]]
    assert result["automatic_adoption"] is False
    atomic_json(tmp_path / "development.json", {"changed": True})
    with pytest.raises(ValueError, match="selection evidence"):
        experiment.select(tmp_path, calibration, dict(candidates=candidates))


def test_exact_tie_prefers_no_penalty_then_lower_formal_cutoff(tmp_path):
    for name in ("calibration_decision.json", "development.json"):
        atomic_json(tmp_path / name, {})
    names = list(experiment.policies())
    result = experiment.select(
        tmp_path,
        dict(eligible=names),
        dict(candidates={name: _candidate() for name in names}),
    )
    assert result["selected_policy"] == dict(penalty=0.0, cutoff=0.35)


def test_run_stops_at_failed_development_without_consuming_historical_sets(
    monkeypatch, tmp_path
):
    calls = []
    study = SimpleNamespace(pilot=lambda **_: calls.append("pilot"))
    monkeypatch.setattr(experiment, "prepare", lambda *_: calls.append("prepare"))
    monkeypatch.setattr(experiment, "development", lambda *_: dict(winner=None))
    monkeypatch.setattr(experiment, "report", lambda *_: calls.append("report"))
    monkeypatch.setattr(
        experiment, "regression", lambda *_: pytest.fail("historical sets consumed")
    )
    monkeypatch.setattr(
        experiment, "confirmation", lambda *_: pytest.fail("fresh sets consumed")
    )
    experiment.run(tmp_path, study)
    assert calls == ["prepare", "pilot", "report"]


def test_run_stops_after_failed_history_and_keeps_confirmation_unused(
    monkeypatch, tmp_path
):
    calls = []
    study = SimpleNamespace(pilot=lambda **_: calls.append("pilot"))
    monkeypatch.setattr(experiment, "prepare", lambda *_: None)
    monkeypatch.setattr(experiment, "development", lambda *_: dict(winner="chosen"))
    monkeypatch.setattr(experiment, "regression", lambda *_: dict(passed=False))
    monkeypatch.setattr(
        experiment, "confirmation", lambda *_: pytest.fail("fresh sets consumed")
    )
    monkeypatch.setattr(experiment, "report", lambda *_: calls.append("report"))
    experiment.run(tmp_path, study)
    assert calls == ["pilot", "report"]


def test_review_row_recovers_correct_v1_low_confidence_without_score_changes():
    item = SimpleNamespace(
        image_id="validation/example",
        labels=np.array([1]),
        scores=np.array([0.6]),
        gt_labels=np.array([3]),
        mask_ious=np.array([[1.0]]),
        ids=np.array([0]),
        class_targets=np.array([3]),
    )
    current = dict(
        labels=np.array([1, 3]),
        scores=np.array([0.6, 0.8]),
        masks=np.ones((2, 4, 4), dtype=bool),
        boxes=np.array([[0, 0, 4, 4], [0, 0, 4, 4]]),
        source=np.array(["native", "hard_verifier"]),
        is_supplement=np.array([False, True]),
        linked_baseline_indices=np.array([-1, 0]),
        region_indices=np.array([0, 0]),
    )
    before = {k: v.copy() for k, v in current.items()}
    entry = (
        item,
        current,
        {0: 0.52},
        {0: False},
        {0: [0.52, 0.7, 0.65]},
        dict(image_id=item.image_id, errors=[]),
    )
    result = experiment.review_row(entry, {"test": dict(penalty=0.0, cutoff=0.5)})
    assert result["arms"]["test"]["recovery_from_v1"] == 1
    assert result["arms"]["test"]["recovery"]["lost_correct"] == 0
    assert result["arms"]["tier_v1"]["recovery"]["lost_correct"] == 1
    assert result["arms"]["test"]["compact"]["scores"] == [0.6, 0.8]
    assert all(np.array_equal(current[key], value) for key, value in before.items())


def test_completed_role_rejects_changed_capture_or_replay(monkeypatch, tmp_path):
    monkeypatch.setattr(experiment, "prepare", lambda *_: {"frozen": True})
    study = SimpleNamespace(capture=lambda _: {"captured": True})
    cache = tmp_path / "development.replay.jsonl"
    cache.write_text("{}\n")
    atomic_json(
        tmp_path / "development.json",
        dict(identity={"wrong": True}, replay_sha256=experiment.sha256_file(cache)),
    )
    with pytest.raises(ValueError, match="capture changed"):
        experiment.evaluate_role(tmp_path, study, "development", {})
