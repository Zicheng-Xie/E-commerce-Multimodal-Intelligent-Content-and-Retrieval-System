"""Frozen selection and restart checks for the output-tier replay."""

import json

import pytest

import module3_dress_supplement_tiers as tiers


def candidate(*, passed=True):
    return dict(
        passed=passed,
        checks=dict(dress_metrics_retained=True, correct_supplements_preserved=True),
        supplements=dict(precision=0.8),
        curves=dict(per_class={"3": dict(ap=0.5, ap50=0.7, ap75=0.6)}),
    )


def test_selection_requires_calibration_and_development_and_freezes(tmp_path):
    for name in ("calibration", "development"):
        (tmp_path / f"{name}.json").write_text("{}")
    names = list(tiers.policies())
    calibration = dict(candidates={name: candidate(passed=False) for name in names})
    development = dict(candidates={name: candidate() for name in names})
    decision = tiers.select(tmp_path, calibration, development)
    assert decision["winner"] is None
    assert decision["diagnostic"] == "p55_a0_i0"
    assert decision["status"] == "no_auto_upgrade"
    (tmp_path / "development.json").write_text('{"changed":true}')
    with pytest.raises(ValueError, match="evidence changed"):
        tiers.select(tmp_path, calibration, development)


def test_resume_discards_only_an_interrupted_tail(tmp_path):
    path = tmp_path / "replay.jsonl"
    first = '{"image_id":"validation/000001"}\n'
    path.write_text(first + '{"image_id":')
    assert tiers.complete_lines(path) == [dict(image_id="validation/000001")]
    assert path.read_text() == first
    path.write_text("malformed\n")
    with pytest.raises(json.JSONDecodeError):
        tiers.complete_lines(path)


def test_completed_replay_rejects_protocol_and_payload_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(tiers, "prepare", lambda _: {"frozen": True})
    cache = tmp_path / "development.replay.jsonl"
    cache.write_text("{}\n")
    result = dict(
        identity=dict(protocol_sha256="wrong", arms={}),
        replay_sha256=tiers.sha256_file(cache),
    )
    tiers.atomic_json(tmp_path / "development.json", result)
    with pytest.raises(ValueError, match="identity or decisions changed"):
        tiers.evaluate_role(tmp_path, "development", {}, None, None)


def test_baseline_must_match_all_archived_curves(monkeypatch):
    monkeypatch.setattr(tiers, "read", lambda _: dict(candidate={"3": {"ap": 0.5}}))
    with pytest.raises(ValueError, match="AP or curves differ"):
        tiers.validate_existing_baseline("formal", dict(curves=dict(per_class={})))


def test_report_keeps_formal_metrics_and_sidecar_counts(tmp_path):
    decision = dict(
        status="no_auto_upgrade",
        diagnostic="p55_a0_i0",
        selected_policy=tiers.policies()["p55_a0_i0"],
    )
    tiers.atomic_json(tmp_path / "decision.json", decision)
    value = dict(
        curves=dict(per_class={"3": dict(ap=0.5, ap50=0.7, ap75=0.6)}),
        supplements=dict(correct=4, predicted=5, precision=0.8, lost_correct=0),
        decisions=dict(supplemental=3, filtered=1),
    )
    tiers.atomic_json(
        tmp_path / "formal.json",
        dict(images=5000, baseline=value, candidates={"p55_a0_i0": value}),
    )
    text = tiers.report(tmp_path).read_text()
    assert "no_auto_upgrade" in text
    assert "50.0000%" in text
    assert "| 3 | 1 | 0 |" in text
    assert "正式 AP 由正式输出计算" in text
