"""Seed routing and loss journals remain correct across budget recovery."""

import json

import pytest
import torch

from module3_config_comparison import (
    explicit_reference,
    read_training_segments,
    run_case,
)
from module3_scale_training_report import next_stage
from test_module3_scale_training import reference_fixture


def test_seed7_reference_cannot_use_seed42_checkpoint_metadata(tmp_path):
    cfg, val, identity = reference_fixture(tmp_path)
    cfg["seed"] = 7
    with pytest.raises(ValueError, match="Reference"):
        explicit_reference(cfg, val, identity)
    path = tmp_path / "case/config.json"
    saved = json.loads(path.read_text())
    saved["config"]["seed"] = 7
    path.write_text(json.dumps(saved))
    assert explicit_reference(cfg, val, identity)[2]["epoch"] == 9
    assert next_stage(7, "passed", 0.1) == "joint_seed_review"
    assert next_stage(7, "failed", 0.1) == "diagnose_before_expansion"
    assert next_stage(42, "passed", 0.1) == "seed7_confirmation_next"


def test_budget_recovery_preserves_and_merges_loss_journals(tmp_path, monkeypatch):
    import module3_config_comparison as runner

    clock = [0.0]
    monkeypatch.setattr(runner.time, "perf_counter", lambda: clock[0])

    def initialize(*args):
        model = torch.nn.Module()
        model.backbone = torch.nn.Linear(1, 1)
        model.head = torch.nn.Linear(1, 1)
        return model, torch.optim.SGD(model.parameters(), lr=0.1)

    monkeypatch.setattr(runner, "initialize", initialize)

    def update(model, opt, row):
        clock[0] = 20.0 if row["image_id"] == "two" else clock[0] + 1
        return dict(losses=dict(loss=1.0), classifier_gradient_norm=1.0)

    monkeypatch.setattr(runner, "update", update)
    monkeypatch.setattr(
        runner,
        "evaluate_budget",
        lambda *args: dict(
            status="completed", mask_map=0.2, mask_ap50=0.3, seconds=0.0, images=0
        ),
    )
    case = dict(name="scale1000", overrides={}, resume_baseline=False, epochs=1)
    rows = [dict(image_id=s) for s in ["one", "two", "three"]]
    first = run_case(case, {}, None, rows, [], {}, tmp_path / "first", 10.0, {})
    assert first["status"] == "incomplete" and first["next_index"] == 2
    checkpoint = torch.load(first["resume"], weights_only=True)
    assert [
        r["step"] for r in read_training_segments(checkpoint["training_segments"], 1)
    ] == [1, 2]
    clock[0] = 0.0
    second = run_case(
        case,
        {},
        None,
        rows,
        [],
        {},
        tmp_path / "second",
        10.0,
        {},
        resume_path=first["resume"],
    )
    assert second["status"] == "completed"
    final = torch.load(tmp_path / "second/epoch_01/checkpoint.pt", weights_only=True)
    assert final["step"] == 3
    report = json.loads((tmp_path / "second/epoch_01/report.json").read_text())
    assert [r["step"] for r in report["training_log"]] == [1, 2, 3]
    assert len(final["training_segments"]) == 2


def test_missing_or_corrupted_journal_is_not_silently_accepted(tmp_path):
    path = tmp_path / "journal.jsonl"
    path.write_text(json.dumps(dict(step=2)) + "\n")
    with pytest.raises(ValueError, match="cursor"):
        read_training_segments(
            [dict(epoch=1, path=str(path), start_step=0, end_step=1)], 1
        )


def test_joint_decision_needs_each_seed_completed_and_passed():
    from module3_scale_pair_report import joint_decision

    pairs = [
        dict(seed=42, comparison=dict(status="passed")),
        dict(seed=7, comparison=dict(status="failed")),
    ]
    assert joint_decision(pairs) == "failed"
    pairs[1]["comparison"]["status"] = "incomplete"
    assert joint_decision(pairs) == "incomplete"
    pairs[1]["comparison"]["status"] = "passed"
    assert joint_decision(pairs) == "passed"
    with pytest.raises(ValueError):
        joint_decision(pairs[:1])


def test_joint_comparison_rejects_different_lists_or_training_settings():
    from module3_scale_pair_report import compatible

    common = dict(
        subsets_sha256="train",
        validation_sha256="val",
        weights_sha256="weights",
        release_sha256="release",
    )
    pairs = [
        dict(
            common, seed=s, training_config=dict(seed=s, lr=0.001, freeze_policy="eval")
        )
        for s in [42, 7]
    ]
    compatible(pairs)
    pairs[1]["subsets_sha256"] = "other"
    with pytest.raises(ValueError, match="identity"):
        compatible(pairs)
    pairs[1]["subsets_sha256"] = "train"
    pairs[1]["training_config"]["lr"] = 0.003
    with pytest.raises(ValueError, match="settings"):
        compatible(pairs)
