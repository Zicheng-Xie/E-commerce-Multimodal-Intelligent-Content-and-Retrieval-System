"""Ordering is deterministic, checkpoint-bound and independent of model RNG."""

import json
import random
from pathlib import Path

import pytest
import torch

from module3_config_comparison import (
    explicit_reference,
    fixed_comparison,
    restore_state,
    run_case,
    save_state,
)
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.segmentation_order import (
    FROZEN,
    SHUFFLE,
    epoch_order,
    validate_order_state,
)
from test_module3_scale_training import reference_fixture


def test_order_is_a_reproducible_permutation_without_rng_consumption():
    rows = [dict(image_id=f"train/{i:03}") for i in range(30)]
    torch_state, python_state = torch.get_rng_state(), random.getstate()
    first = epoch_order(rows, SHUFFLE, 42, 1)
    assert first == epoch_order(rows, SHUFFLE, 42, 1)
    assert sorted(first[0]) == list(range(30))
    assert set(first[2]) == {r["image_id"] for r in rows}
    assert first[0] != epoch_order(rows, SHUFFLE, 42, 2)[0]
    assert first[0] != epoch_order(rows, SHUFFLE, 7, 1)[0]
    assert epoch_order(rows, FROZEN, 42, 1)[0] == list(range(30))
    assert torch.equal(torch_state, torch.get_rng_state())
    assert python_state == random.getstate()
    with pytest.raises(ValueError, match="unique"):
        epoch_order([rows[0], rows[0]], SHUFFLE, 42, 1)


def test_order_checkpoint_rejects_tampering_before_mutating_model_or_rng(tmp_path):
    rows = [dict(image_id=str(i)) for i in range(6)]
    cfg = dict(seed=42, order_policy=SHUFFLE)
    _, context, _ = epoch_order(rows, SHUFFLE, 42, 1)
    model = torch.nn.Linear(1, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    path = tmp_path / "state.pt"
    save_state(path, model, opt, cfg, {}, 0, 2, 2, order_context=context)
    state = torch.load(path, weights_only=True)
    state["order_context"]["sha256"] = "tampered"
    torch.save(state, path)
    params = {k: v.clone() for k, v in model.state_dict().items()}
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match="hash"):
        restore_state(path, model, opt, cfg, {}, rows)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(params[k], v) for k, v in model.state_dict().items())
    state["order_context"] = context
    state["order_context"]["policy"] = FROZEN
    with pytest.raises(ValueError, match="policy"):
        validate_order_state(state, cfg, rows)


def test_legacy_state_is_frozen_only_and_phase_cursor_is_checked():
    rows = [dict(image_id=str(i)) for i in range(6)]
    legacy = dict(epoch=0, next_index=2)
    validate_order_state(legacy, {}, rows)
    with pytest.raises(ValueError, match="missing"):
        validate_order_state(legacy, dict(order_policy=SHUFFLE), rows)
    _, context, _ = epoch_order(rows, SHUFFLE, 42, 2)
    state = dict(legacy, order_context=context)
    with pytest.raises(ValueError, match="epoch"):
        validate_order_state(state, dict(order_policy=SHUFFLE), rows)
    state.update(epoch=1, next_index=7)
    with pytest.raises(ValueError, match="cursor"):
        validate_order_state(state, dict(order_policy=SHUFFLE), rows)


def test_shuffle_continuous_and_mid_epoch_resumed_training_are_identical(
    tmp_path, monkeypatch
):
    import module3_config_comparison as runner

    clock = [0.0]
    monkeypatch.setattr(runner.time, "perf_counter", lambda: clock[0])

    def initialize(*args):
        torch.manual_seed(42)
        model = torch.nn.Module()
        model.backbone = torch.nn.Linear(1, 1)
        model.head = torch.nn.Linear(1, 1)
        return model, torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    def update(model, opt, row):
        opt.zero_grad()
        value = torch.tensor([[float(row["value"]) / 10]]) + torch.rand(1, 1)
        loss = model.head(model.backbone(value)).square().sum()
        loss.backward()
        opt.step()
        clock[0] += 1
        return dict(
            losses=dict(loss=float(loss.detach())), classifier_gradient_norm=1.0
        )

    monkeypatch.setattr(runner, "initialize", initialize)
    monkeypatch.setattr(runner, "update", update)
    monkeypatch.setattr(
        runner,
        "evaluate_budget",
        lambda *args: dict(
            status="completed", mask_map=0.2, mask_ap50=0.3, seconds=0.0, images=0
        ),
    )
    rows = [dict(image_id=str(i), value=i) for i in range(6)]
    case = dict(
        name="shuffle",
        overrides=dict(order_policy=SHUFFLE),
        resume_baseline=False,
        epochs=2,
    )
    args = (case, dict(seed=42), None, rows, [], {})
    full = tmp_path / "full"
    assert run_case(*args, full, 100.0, {})["status"] == "completed"
    clock[0] = 0.0
    partial = run_case(*args, tmp_path / "partial", 2.0, {})
    assert partial["next_index"] == 2
    clock[0] = 0.0
    resumed = tmp_path / "resumed"
    assert (
        run_case(*args, resumed, 100.0, {}, resume_path=partial["resume"])["status"]
        == "completed"
    )
    a = torch.load(full / "epoch_02/checkpoint.pt", weights_only=True)
    b = torch.load(resumed / "epoch_02/checkpoint.pt", weights_only=True)
    assert a["step"] == b["step"] == 12
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    for key, state in a["optimizer"]["state"].items():
        assert torch.equal(
            state["momentum_buffer"], b["optimizer"]["state"][key]["momentum_buffer"]
        )
    assert torch.equal(a["rng"], b["rng"])
    log = json.loads((resumed / "epoch_01/report.json").read_text())["training_log"]
    assert [r["index"] for r in log] == list(range(6))
    assert [r["source_index"] for r in log] == epoch_order(rows, SHUFFLE, 42, 1)[0]


def test_reference_uses_its_own_subset_hash_but_rejects_other_release(tmp_path):
    cfg, val, identity = reference_fixture(tmp_path)
    metadata_path = tmp_path / "case/config.json"
    metadata = json.loads(metadata_path.read_text())
    subsets_path = tmp_path / "expanded.json"
    subsets_path.write_text(
        json.dumps(
            dict(train=[dict(image_id=str(i)) for i in range(1000)], validation=val)
        )
    )
    metadata["identity"]["parent"]["subsets"] = sha256_file(subsets_path)
    metadata_path.write_text(json.dumps(metadata))
    cfg["reference"].update(subsets=str(subsets_path), train_images=1000)
    assert explicit_reference(cfg, val, identity)[2]["train_images"] == 1000
    metadata["identity"]["parent"]["manifest"] = "different-release"
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Reference"):
        explicit_reference(cfg, val, identity)


def test_shuffle_gate_requires_ninth_epoch_class3_and_both_overall_metrics():
    result = dict(status="completed", epochs=[dict(epoch=9, ap=0.15, ap50=0.27)])
    baseline = dict(ap=0.1488, ap50=0.2602)
    metrics = dict(per_class={"3": dict(ap50=0.1)})
    args = (result, baseline, 9, 0.01, "class3_recovery_no_overall_drop", metrics)
    assert fixed_comparison(*args)["status"] == "passed"
    metrics["per_class"]["3"]["ap50"] = 0
    assert fixed_comparison(*args)["status"] == "failed"
    metrics["per_class"]["3"]["ap50"] = 0.1
    result["epochs"][0]["ap50"] = 0.25
    assert fixed_comparison(*args)["status"] == "failed"
    result["status"] = "incomplete"
    assert fixed_comparison(*args)["status"] == "incomplete"


def test_order_audit_checks_committed_source_indices(tmp_path):
    from module3_order_diagnosis import audit_orders

    rows = [
        dict(image_id=str(i), objects=[dict(category_id=3 if i < 50 else 1)])
        for i in range(1000)
    ]
    folder = tmp_path / "order_shuffle"
    (folder / "orders").mkdir(parents=True)
    segments = []
    for epoch in range(1, 10):
        indices, context, ids = epoch_order(rows, SHUFFLE, 42, epoch)
        (folder / "orders" / f"epoch_{epoch:02}.json").write_text(
            json.dumps(dict(context=context, source_indices=indices, image_ids=ids))
        )
        path = folder / f"training_epoch_{epoch:02}.jsonl"
        path.write_text(
            "".join(
                json.dumps(
                    dict(
                        step=(epoch - 1) * 1000 + i + 1,
                        index=i,
                        source_index=source,
                        image_id=ids[i],
                    )
                )
                + "\n"
                for i, source in enumerate(indices)
            )
        )
        segments.append(
            dict(
                epoch=epoch,
                path=str(path),
                start_step=(epoch - 1) * 1000,
                end_step=epoch * 1000,
            )
        )
    state = dict(
        config=dict(order_policy=SHUFFLE, seed=42),
        epoch=9,
        step=9000,
        next_index=0,
        pending_validation=False,
        order_context=context,
        training_segments=segments,
    )
    result = audit_orders(tmp_path, state, rows)
    assert len(result) == 9 and all(r["updates"] == 1000 for r in result)
    prior = tmp_path / "prior_attempt"
    (prior / "orders").mkdir(parents=True)
    old_order = folder / "orders/epoch_02.json"
    old_order.rename(prior / "orders/epoch_02.json")
    old_journal = Path(segments[1]["path"])
    old_journal.rename(prior / old_journal.name)
    segments[1]["path"] = str(prior / old_journal.name)
    assert (
        "prior_attempt"
        in audit_orders(tmp_path, state, rows)[1]["permutation_files"][0]
    )
    lines = path.read_text().splitlines()
    corrupted = json.loads(lines[0])
    corrupted["source_index"] = -1
    lines[0] = json.dumps(corrupted)
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="Journal"):
        audit_orders(tmp_path, state, rows)
