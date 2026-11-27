"""Fixed-epoch paired evidence must not become best-epoch or aggregate evidence."""

import json

import pytest

from module3_seed_confirmation_report import fixed_metrics, paired_decision


def pair(seed, ap9=0.071, ap50_9=0.15, status="completed"):
    return dict(seed=seed, status=status, ap5=0.06, ap9=ap9, ap50_5=0.14, ap50_9=ap50_9)


def test_each_seed_must_pass_not_just_average():
    assert paired_decision([pair(42), pair(7)]) == "ready_for_scale_design"
    assert paired_decision([pair(42, ap9=0.2), pair(7, ap9=0.065)]) == "hold_scale"
    assert paired_decision([pair(42), pair(7, ap50_9=0.13)]) == "hold_scale"


def test_incomplete_seed_never_authorizes_expansion():
    assert (
        paired_decision([pair(42), pair(7, ap9=None, status="incomplete")])
        == "incomplete"
    )
    with pytest.raises(ValueError):
        paired_decision([pair(42), pair(42)])


def test_fixed_epoch_requires_complete_full_validation(tmp_path):
    path = tmp_path / "report.json"
    metrics = dict(status="completed", images=106, mask_map=0.1, mask_ap50=0.2)
    path.write_text(json.dumps(dict(epoch=8, metrics=metrics)))
    assert fixed_metrics(tmp_path, 9) is None
    path.write_text(
        json.dumps(dict(epoch=9, metrics=dict(metrics, status="incomplete")))
    )
    assert fixed_metrics(tmp_path, 9) is None
    path.write_text(json.dumps(dict(epoch=9, metrics=dict(metrics, images=105))))
    assert fixed_metrics(tmp_path, 9) is None
    path.write_text(json.dumps(dict(epoch=9, metrics=metrics)))
    assert fixed_metrics(tmp_path, 9) == metrics


def test_missing_target_epoch_does_not_fall_back_to_best(tmp_path):
    (tmp_path / "result.json").write_text(json.dumps({"best": {"epoch": 8, "ap": 0.9}}))
    assert fixed_metrics(tmp_path, 9) is None


def test_legacy_status_compatibility_only_applies_to_baseline(tmp_path):
    metrics = dict(images=106, mask_map=0.1, mask_ap50=0.2)
    path = tmp_path / "report.json"
    path.write_text(json.dumps(dict(epoch=5, metrics=metrics)))
    assert fixed_metrics(tmp_path, 5) == metrics
    path.write_text(json.dumps(dict(epoch=9, metrics=metrics)))
    assert fixed_metrics(tmp_path, 9) is None
