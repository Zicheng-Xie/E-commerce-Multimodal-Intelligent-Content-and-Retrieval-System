"""Read-only evidence summaries never splice winning metrics or imply adoption."""

from copy import deepcopy
import hashlib
import json

import pytest

import module3_semantic_v3_conclusions as conclusions


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def version(ap, *, false=3, lost=0, new=0):
    return dict(
        curves={
            "per_class": {
                str(category): dict(
                    ap=ap + category / 100, ap50=ap + 0.1, ap75=ap + 0.05
                )
                for category in (1, 2, 3)
            }
        },
        supplements=dict(
            correct=2,
            predicted=2 + false,
            false_positives=false,
            precision=2 / (2 + false),
            lost_correct=lost,
            net_new_targets=new,
            new_accepted=new,
            new_correct=new,
            new_precision=1.0 if new else None,
            removed_false=1,
            removed_correct=lost,
        ),
        checks={"retention": lost == 0, "precision": false < 3},
        passed=lost == 0 and false < 3,
        teacher_failures=0,
    )


def fixture(tmp_path):
    baseline = tmp_path / "default.json"
    write(baseline, {"unchanged": "mainline"})
    write(
        tmp_path / "protocol.json",
        dict(
            config={"baseline_release": str(baseline)},
            input_sha256={str(baseline): conclusions.checksum(baseline)},
        ),
    )
    for index, role in enumerate(conclusions.ROLES):
        initial = dict(
            images=(1024, 3072, 500)[index],
            baseline=version(0.1 + index / 10),
            references={"tier_v1": version(0.08), "tier_v2": version(0.09)},
            candidates={
                "one": version(0.15 + index / 10, lost=1),
                "unrelated": version(0.9),
            },
            seconds=3,
        )
        write(tmp_path / f"{role}.json", initial)
        expanded = deepcopy(initial)
        expanded["candidates"] = {
            "expanded_2": version(0.17 + index / 10, false=1, new=1),
            "expanded_4": version(0.95),
        }
        expanded["seconds"] = 4
        write(tmp_path / f"{role}_expanded.json", expanded)
    write(
        tmp_path / "initial_decision.json",
        dict(
            winner=None,
            diagnostic_ranking=["one", "unrelated"],
            checks={"one": {"stress_correct_preserved": False}},
        ),
    )
    write(
        tmp_path / "expansion_decision.json",
        dict(
            winner=None,
            diagnostic_ranking=["expanded_2", "expanded_4"],
            checks={"expanded_2": {"development_passed": False}},
        ),
    )
    write(tmp_path / "selection.json", dict(name=None, stage="no_winner", policy=None))
    return baseline


def select_expansion(root):
    policy = {"cap": 2}
    decision_path = root / "expansion_decision.json"
    decision = json.loads(decision_path.read_text())
    write(decision_path, dict(decision, winner="expanded_2", selected_policy=policy))
    write(
        root / "selection.json",
        dict(name="expanded_2", stage="expanded", policy=policy),
    )
    write(
        root / "frozen_candidate.json",
        dict(
            selected_candidate="expanded_2",
            policy=policy,
            seed_check=dict(required=False, passed=True),
        ),
    )
    return policy


def complete_followup(root, name, roles, policy, *, passed):
    filenames = {}
    for index, role in enumerate(roles):
        path = root / f"{role}.json"
        write(
            path,
            dict(
                images=(5000, 1000)[index],
                identity=dict(arms={"candidate": policy}),
                baseline=version(0.25),
                candidates={"candidate": version(0.30, false=1 if passed else 3)},
            ),
        )
        filenames[path.name] = conclusions.checksum(path)
    write(
        root / f"{name}.json",
        dict(
            passed=passed,
            candidate_sha256=conclusions.checksum(root / "frozen_candidate.json"),
            evidence=filenames,
        ),
    )


def test_report_keeps_whole_diagnostic_arms_separate_and_does_not_adopt(tmp_path):
    baseline = fixture(tmp_path)
    original = {str(p): p.read_bytes() for p in tmp_path.rglob("*.json")}
    summary = conclusions.produce(tmp_path)
    assert summary["selected_candidate"] is None
    assert summary["automatic_adoption"] is False
    assert summary["baseline_config"]["unchanged"] is True
    assert (
        summary["input_sha256"][str(baseline)]
        == hashlib.sha256(baseline.read_bytes()).hexdigest()
    )
    for index, role in enumerate(conclusions.ROLES):
        versions = summary["cohorts"][role]["versions"]
        assert [v["arm"] for v in versions] == [
            None,
            "tier_v1",
            "tier_v2",
            "one",
            "expanded_2",
        ]
        assert versions[-1]["per_class"]["3"]["ap"] == pytest.approx(0.20 + index / 10)
        assert versions[-2]["failed_checks"] == ["retention", "precision"]
    assert all(status["status"] == "未运行" for status in summary["followup"].values())
    report = (tmp_path / "conclusions.md").read_text()
    assert "诊断方案，不代表已升级" in report
    assert "stress_correct_preserved" in report
    assert "新增正确/新增补报" in report
    assert "unrelated" not in report and "expanded_4" not in report
    for path, content in original.items():
        assert type(baseline)(path).read_bytes() == content
    assert set(str(p) for p in tmp_path.rglob("*.json")) - set(original) == {
        str(tmp_path / "summary.json")
    }


def test_selected_expansion_is_reported_by_frozen_name_not_other_arm_maxima(tmp_path):
    fixture(tmp_path)
    policy = select_expansion(tmp_path)
    complete_followup(
        tmp_path, "historical_gate", conclusions.HISTORY, policy, passed=False
    )
    summary = conclusions.produce(tmp_path)
    for value in summary["cohorts"].values():
        frozen = [v for v in value["versions"] if v["label"] == "V3 冻结候选"]
        assert len(frozen) == 1 and frozen[0]["arm"] == "expanded_2"
    assert summary["automatic_adoption"] is False
    assert summary["followup"]["formal"]["versions"][-1]["arm"] == "expanded_2"
    assert summary["followup"]["image_confirmation"]["status"] == "未运行"


def test_incomparable_controls_stop_report_instead_of_comparing_different_cohorts(
    tmp_path,
):
    fixture(tmp_path)
    path = tmp_path / "mining_expanded.json"
    value = json.loads(path.read_text())
    value["baseline"]["curves"]["per_class"]["3"]["ap"] += 0.01
    write(path, value)
    with pytest.raises(ValueError, match="different controls: mining"):
        conclusions.produce(tmp_path)
    assert not (tmp_path / "summary.json").exists()


def test_timing_uses_unique_review_receipts_and_keeps_wall_time_unknown(tmp_path):
    fixture(tmp_path)
    write(
        tmp_path / "train_features.json",
        dict(
            role="train",
            images=2048,
            regions=4656,
            cached_regions=4639,
            paired_rows=1937,
            summed_image_seconds=100,
            elapsed_this_resume_seconds=15,
        ),
    )
    write(
        tmp_path / "reviews/calibration/a.json",
        dict(
            job={"image_id": "a"},
            result={
                "seconds": 9,
                "prompts": [{"receipt_path": "raw0"}, {"receipt_path": "raw1"}],
            },
        ),
    )
    # Initial/expansion summaries both refer to the same saved region and must not double count it.
    for name in ("existing_summary.json", "expansion_example.json"):
        write(
            tmp_path / "reviews/calibration" / name,
            {"summed_teacher_seconds": 9, "completed": 1},
        )
    write(
        tmp_path / "training.json",
        dict(
            images=2048,
            examples=2812,
            training=dict(
                positives=521,
                negatives=2291,
                hard_negatives=2,
                paired_rows=1937,
                updates=880,
                seed=42,
                seconds=3.5,
            ),
        ),
    )
    summary = conclusions.produce(tmp_path)
    assert summary["timing"]["teacher_region_seconds_sum"] == 9
    assert summary["timing"]["feature_image_seconds_sum"] == 100
    assert summary["timing"]["finite_grid_evaluation_seconds_sum"] == 21
    assert summary["timing"]["end_to_end_wall_seconds"] is None
    teacher = next(s for s in summary["stages"] if s["kind"] == "教师核验")
    assert teacher["model_calls"] == 2 and teacher["regions"] == 1
    assert summary["training"]["hard_negatives"] == 2
    assert "只有 **2 条**" in (tmp_path / "conclusions.md").read_text()


def test_baseline_drift_and_dispatch_override_are_reported(tmp_path, monkeypatch):
    baseline = fixture(tmp_path)
    monkeypatch.setattr(conclusions, "REPOSITORY", tmp_path)
    assert conclusions.produce(tmp_path)["default_dispatch_unchanged"] is True
    write(tmp_path / conclusions.DEFAULT_OVERRIDE, {"overrides": "mainline"})
    summary = conclusions.produce(tmp_path)
    assert summary["baseline_config"]["unchanged"] is True
    assert summary["default_override"]["present"] is True
    assert summary["default_dispatch_unchanged"] is False
    write(baseline, {"changed": True})
    summary = conclusions.produce(tmp_path)
    assert summary["baseline_config"]["unchanged"] is False
    assert summary["source_sha256"] == conclusions.checksum(conclusions.__file__)


def test_semantic_adoption_marker_prevents_claiming_unchanged_default(
    tmp_path, monkeypatch
):
    fixture(tmp_path)
    monkeypatch.setattr(conclusions, "REPOSITORY", tmp_path)
    marker = tmp_path / conclusions.SEMANTIC_OVERRIDE
    write(marker, {"selected_candidate": "expanded_2"})
    summary = conclusions.produce(tmp_path)
    assert summary["baseline_config"]["unchanged"] is True
    assert summary["default_override"]["present"] is False
    assert summary["semantic_default_override"]["present"] is True
    assert summary["semantic_default_override"]["sha256"] == conclusions.checksum(
        marker
    )
    assert summary["default_dispatch_unchanged"] is False
    assert "显式采用语义版本" in (tmp_path / "conclusions.md").read_text()


@pytest.mark.parametrize("missing", ["development_expanded.json", "selection.json"])
def test_partial_development_cannot_write_final_report(
    tmp_path,
    missing,
):
    fixture(tmp_path)
    (tmp_path / missing).unlink()
    with pytest.raises(ValueError, match=missing):
        conclusions.produce(tmp_path)
    assert not (tmp_path / "conclusions.md").exists()
    assert not (tmp_path / "summary.json").exists()


def test_passing_development_and_regression_require_their_gated_results(tmp_path):
    fixture(tmp_path)
    policy = select_expansion(tmp_path)
    with pytest.raises(ValueError, match="historical_gate"):
        conclusions.produce(tmp_path)
    complete_followup(
        tmp_path, "historical_gate", conclusions.HISTORY, policy, passed=True
    )
    with pytest.raises(ValueError, match="confirmation_gate"):
        conclusions.produce(tmp_path)
    complete_followup(
        tmp_path, "confirmation_gate", conclusions.FRESH, policy, passed=False
    )
    summary = conclusions.produce(tmp_path)
    assert summary["followup"]["group_confirmation"]["status"] == "已完成"
    assert summary["gates"]["confirmation_gate"]["passed"] is False
    path = tmp_path / "formal.json"
    value = json.loads(path.read_text())
    write(path, dict(value, images=1))
    with pytest.raises(ValueError, match="does not match its frozen gate"):
        conclusions.produce(tmp_path)


def test_pilot_class_statistics_keep_uncertain_in_full_denominator(tmp_path):
    fixture(tmp_path)
    rows = [
        dict(gt_label=3, result=dict(label="dress", prompts=[{}, {}])),
        dict(gt_label=3, result=dict(label="uncertain", prompts=[{}, {}])),
        dict(gt_label=1, result=dict(label="dress", prompts=[{}, {}])),
        dict(gt_label=2, result=dict(label="non_dress", prompts=[{}, {}])),
    ]
    path = tmp_path / "teacher_pilot/local_model.json"
    write(path, dict(records=rows, balanced_accuracy=0.5, seconds=10))
    write(
        tmp_path / "teacher_pilot/decision.json",
        dict(
            candidates={"local:model": {}},
            evidence={"local:model": conclusions.checksum(path)},
        ),
    )
    value = conclusions.produce(tmp_path)["teacher_pilot"]["local:model"]
    assert value["classes"]["3"] == dict(
        total=2, correct=1, uncertain=1, explicit_wrong=0
    )
    assert value["classes"]["1"]["explicit_wrong"] == 1
    assert value["regions"] == 4 and value["prompts"] == 8
    write(path, dict(records=[], balanced_accuracy=1, seconds=1))
    with pytest.raises(ValueError, match="Teacher pilot evidence changed"):
        conclusions.produce(tmp_path)
