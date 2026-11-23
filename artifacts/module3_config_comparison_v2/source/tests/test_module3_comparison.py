"""Comparison selection, restore compatibility and budget interruption."""

import time
import pytest
import torch
from module3_config_comparison import (
    candidates,
    choose_epoch,
    save_state,
    restore_state,
    run_case,
)


def test_selection_requires_completed_gain_and_no_ap50_regression():
    baseline = {"ap": 0.1, "ap50": 0.2}
    cases = [
        {"name": "gain", "status": "completed", "best": {"ap": 0.12, "ap50": 0.21}},
        {"name": "partial", "status": "incomplete", "best": {"ap": 0.8, "ap50": 0.9}},
        {"name": "regression", "status": "completed", "best": {"ap": 0.3, "ap50": 0.1}},
    ]
    assert [c["name"] for c in candidates(cases, baseline, 0.01)] == ["gain"]
    assert (
        choose_epoch(
            [{"epoch": 3, "ap": 0.2, "ap50": 0.3}, {"epoch": 2, "ap": 0.2, "ap50": 0.3}]
        )["epoch"]
        == 2
    )


def test_resume_restores_optimizer_rng_and_cursor(tmp_path):
    m = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9)
    x = torch.ones(1, 2)
    opt.zero_grad()
    m(x).sum().backward()
    opt.step()
    p = tmp_path / "checkpoint.pt"
    config = {"lr": 0.1, "freeze_policy": "eval"}
    identity = {"subset": "a"}
    save_state(p, m, opt, config, identity, 2, 8, 430)
    expected = torch.rand(3)
    opt.param_groups[0]["lr"] = 0.5
    state = restore_state(p, m, opt, config, identity)
    assert state["next_index"] == 8 and state["epoch"] == 2 and state["step"] == 430
    assert opt.param_groups[0]["lr"] == 0.1 and opt.state
    assert torch.equal(torch.rand(3), expected)
    with pytest.raises(ValueError):
        restore_state(p, m, opt, {"lr": 0.3}, identity)
    with pytest.raises(ValueError):
        restore_state(p, m, opt, config, {"subset": "b"})


def test_expired_budget_saves_resumable_checkpoint(tmp_path, monkeypatch):
    import module3_config_comparison as runner

    model = torch.nn.Module()
    model.backbone = torch.nn.Linear(2, 1)
    model.head = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    monkeypatch.setattr(runner, "initialize", lambda *args: (model, opt))
    r = run_case(
        {"name": "trial", "overrides": {}, "resume_baseline": False, "epochs": 1},
        {"lr": 0.1},
        None,
        [{}],
        [],
        {"subset": "a"},
        tmp_path / "trial",
        time.perf_counter() - 1,
        {},
    )
    assert r["status"] == "incomplete" and r["next_index"] == 0
    assert (tmp_path / "trial/resume.pt").is_file()
