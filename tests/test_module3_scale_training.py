"""The expanded experiment must compare complete ninth epochs on the same list."""

import json

import pytest

from module3_config_comparison import explicit_reference, fixed_comparison
from multimodal_ecommerce.segmentation import sha256_file


def test_best_epoch_cannot_replace_fixed_ninth_epoch():
    result = dict(
        status="completed",
        epochs=[dict(epoch=8, ap=0.8, ap50=0.9), dict(epoch=9, ap=0.09, ap50=0.18)],
        best=dict(epoch=8, ap=0.8, ap50=0.9),
    )
    assert (
        fixed_comparison(result, dict(ap=0.09, ap50=0.18), 9, 0.01)["status"]
        == "failed"
    )
    result["epochs"][1].update(ap=0.11, ap50=0.19)
    assert (
        fixed_comparison(result, dict(ap=0.09, ap50=0.18), 9, 0.01)["status"]
        == "passed"
    )


def test_incomplete_result_or_missing_ninth_epoch_cannot_pass():
    row = dict(epoch=9, ap=0.9, ap50=0.9)
    baseline = dict(ap=0.09, ap50=0.18)
    assert (
        fixed_comparison(dict(status="incomplete", epochs=[row]), baseline, 9, 0.01)[
            "status"
        ]
        == "incomplete"
    )
    assert (
        fixed_comparison(
            dict(status="completed", epochs=[dict(row, epoch=8)]), baseline, 9, 0.01
        )["status"]
        == "incomplete"
    )


def reference_fixture(tmp_path):
    def write(path, obj):
        path.write_text(json.dumps(obj))

    folder = tmp_path / "case/epoch_09"
    folder.mkdir(parents=True)
    subsets = tmp_path / "subsets.json"
    validation = [dict(image_id="validation/1", image_sha256="v")]
    write(subsets, dict(train=[dict(image_id="train/1")], validation=validation))
    identity = dict(subsets=sha256_file(subsets), manifest="release", weights="weights")
    write(
        folder.parent / "config.json",
        dict(config=dict(seed=42), identity=dict(parent=identity)),
    )
    write(
        folder / "report.json",
        dict(
            epoch=9,
            metrics=dict(status="completed", images=1, mask_map=0.09, mask_ap50=0.18),
        ),
    )
    (folder / "checkpoint.pt").write_bytes(b"checkpoint")
    cfg = dict(
        seed=42,
        reference=dict(
            folder=str(folder),
            epoch=9,
            train_images=1,
            subsets=str(subsets),
            checkpoint_sha256=sha256_file(folder / "checkpoint.pt"),
        ),
    )
    return cfg, validation, identity


def test_reference_rejects_fifth_epoch_and_changed_validation(tmp_path):
    cfg, val, identity = reference_fixture(tmp_path)
    assert explicit_reference(cfg, val, identity)[2]["epoch"] == 9
    with pytest.raises(ValueError, match="Reference"):
        explicit_reference(cfg, [dict(image_id="validation/other")], identity)
    path = tmp_path / "case/epoch_09/report.json"
    report = json.loads(path.read_text())
    report["epoch"] = 5
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Reference"):
        explicit_reference(cfg, val, identity)


def test_reference_rejects_partial_validation_and_changed_checkpoint(tmp_path):
    cfg, val, identity = reference_fixture(tmp_path)
    path = tmp_path / "case/epoch_09/report.json"
    report = json.loads(path.read_text())
    report["metrics"]["status"] = "incomplete"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Reference"):
        explicit_reference(cfg, val, identity)
    report["metrics"]["status"] = "completed"
    path.write_text(json.dumps(report))
    (path.parent / "checkpoint.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash"):
        explicit_reference(cfg, val, identity)


def test_general_report_dispatches_fixed_comparison_without_fifth_epoch_label(
    tmp_path, monkeypatch
):
    from module3_comparison_report import main

    (tmp_path / "summary.json").write_text(json.dumps(dict(fixed_comparisons={})))
    calls = []
    monkeypatch.setattr(
        "module3_scale_training_report.main", lambda root: calls.append(root)
    )
    main(tmp_path)
    assert calls == [tmp_path]


def test_recovery_cannot_reset_original_wall_clock_budget(monkeypatch):
    from module3_config_comparison import remaining_budget

    monkeypatch.setattr("module3_config_comparison.time.time", lambda: 100.0)
    assert remaining_budget(3600, 120.0) == 20.0
    assert remaining_budget(10, 120.0) == 10.0
    with pytest.raises(ValueError, match="budget exhausted"):
        remaining_budget(3600, 99.0)
