from types import SimpleNamespace

import pytest

from multimodal_ecommerce import dress_guard_release as release
from multimodal_ecommerce.dress_inference import atomic_json


def test_guard_activates_only_after_both_complete_seals(tmp_path, monkeypatch):
    study = SimpleNamespace(root=tmp_path, config_path=tmp_path / "config.json")
    selection = {"winner": "containment"}
    path = tmp_path / "default.json"
    atomic_json(tmp_path / "decision.json", selection)
    for split in ("formal", "confirmation"):
        folder = tmp_path / "evaluation" / split
        folder.mkdir(parents=True)
        for name in ("seal", "gates"):
            atomic_json(folder / f"{name}.json", {})
    monkeypatch.setattr(release, "_verified_selection", lambda *_: None)
    monkeypatch.setattr(release, "_stage", lambda *args, **_: (args[-1], "identity"))
    monkeypatch.setattr(release, "_finalized", lambda *args: {"passed": args[-2] == "formal"})
    with pytest.raises(ValueError, match="both sealed validation passes"):
        release.publish_guard(study, selection, path)
    assert not path.exists()
    monkeypatch.setattr(release, "_finalized", lambda *_: {"passed": True})
    entry = release.publish_guard(study, selection, path)
    assert path.exists() and entry["selected_candidate"] == "containment"
    assert entry["adoption"]["test_used"] is False
    assert release.publish_guard(study, selection, path) == entry


def test_explicit_acceptance_keeps_precision_failure(tmp_path, monkeypatch):
    study = SimpleNamespace(root=tmp_path, config_path=tmp_path / "config.json")
    selection = {"winner": "containment"}
    path = tmp_path / "default.json"
    passing = {"passed": True}
    failing = {
        "passed": False,
        "checks": {"protected_arrays_exact": True, "new_candidate_precision": False},
        "incremental_precision": .75,
    }
    atomic_json(tmp_path / "decision.json", selection)
    for split, gate in (("formal", passing), ("confirmation", failing)):
        folder = tmp_path / "evaluation" / split
        folder.mkdir(parents=True)
        atomic_json(folder / "seal.json", {})
        atomic_json(folder / "gates.json", {"containment": gate})
    monkeypatch.setattr(release, "GuardStudy", lambda *_: study)
    monkeypatch.setattr(release, "_verified_selection", lambda *_: None)
    monkeypatch.setattr(release, "_stage", lambda *args, **_: (args[-1], "identity"))
    monkeypatch.setattr(release, "_finalized", lambda *args: passing if args[-2] == "formal" else failing)
    entry = release.publish_guard(study, selection, path, explicit_user_acceptance=True)
    assert entry["adoption"]["basis"] == "explicit_user_acceptance"
    assert entry["adoption"]["confirmation_precision"] == .75
    assert entry["adoption"]["automatic_gate_passed"] is False
    assert release.load_guard_release(path)[0] == entry
    failing["checks"]["protected_arrays_exact"] = False
    with pytest.raises(ValueError, match="only to the independent precision shortfall"):
        release.publish_guard(study, selection, tmp_path / "invalid.json", explicit_user_acceptance=True)
