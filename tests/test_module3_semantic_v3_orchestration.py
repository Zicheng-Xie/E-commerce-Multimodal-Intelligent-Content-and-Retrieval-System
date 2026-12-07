"""Frozen selection, seed checks and fresh-cohort gates without model inference."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

import module3_semantic_tiers_v3 as orchestration
import module3_semantic_v3_fresh as fresh
from module3_semantic_v3_review import Reviews
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.segmentation import sha256_file


def policy(head="semantic", allow_new=False):
    return dict(head=head, alpha=4, beta=5, threshold=0.03, allow_new=allow_new, cap=2)


def data_and_gate(tmp_path):
    baseline = tmp_path / "baseline.json"
    atomic_json(baseline, {"version": "untouched-mainline"})
    candidate = tmp_path / "frozen_candidate.json"
    atomic_json(candidate, {"selected_candidate": "one", "policy": policy()})
    result = tmp_path / "formal.json"
    atomic_json(result, {"passed": True})
    atomic_json(
        tmp_path / "historical_gate.json",
        dict(
            passed=True,
            candidate_sha256=sha256_file(candidate),
            evidence={result.name: sha256_file(result)},
        ),
    )
    return SimpleNamespace(root=tmp_path, params={"baseline_release": str(baseline)})


def test_fresh_gate_binds_passing_result_candidate_and_baseline(tmp_path):
    data = data_and_gate(tmp_path)
    value = fresh.identity(data)
    assert fresh.identity(data) == value
    assert read(tmp_path / "fresh_capture_protocol.json")["prediction_gt_used"] is False
    atomic_json(tmp_path / "baseline.json", {"version": "changed"})
    with pytest.raises(ValueError, match="capture identity changed"):
        fresh.identity(data)


@pytest.mark.parametrize("change", ["failed", "candidate", "evidence"])
def test_fresh_gate_refuses_failed_or_changed_historical_evidence(tmp_path, change):
    data = data_and_gate(tmp_path)
    if change == "failed":
        gate = read(tmp_path / "historical_gate.json")
        atomic_json(tmp_path / "historical_gate.json", dict(gate, passed=False))
    elif change == "candidate":
        atomic_json(tmp_path / "frozen_candidate.json", {"selected_candidate": "other"})
    else:
        atomic_json(tmp_path / "formal.json", {"passed": False})
    with pytest.raises(ValueError, match="passing frozen historical gate"):
        fresh.identity(data)
    assert not (tmp_path / "fresh_capture_protocol.json").exists()


def test_fresh_role_and_gate_reject_before_constructing_models(tmp_path, monkeypatch):
    data = data_and_gate(tmp_path)
    calls = []
    monkeypatch.setattr(fresh, "Forward", lambda: calls.append("model"))
    with pytest.raises(ValueError, match="Only frozen fresh"):
        fresh.capture(data, "test")
    gate = read(tmp_path / "historical_gate.json")
    atomic_json(tmp_path / "historical_gate.json", dict(gate, passed=False))
    with pytest.raises(ValueError, match="passing frozen"):
        fresh.capture(data, "image_confirmation")
    assert calls == []


def test_fresh_resume_reuses_only_receipted_current_protocol(tmp_path, monkeypatch):
    data = data_and_gate(tmp_path)
    data.rows = lambda role: [{"image_id": "validation/1"}]
    expected = fresh.identity(data)
    seen = []

    def receipt(root, role, row, protocol):
        seen.append((role, protocol))
        return {"calls": {"dino": 1}, "identity": protocol, "image_id": row["image_id"]}

    monkeypatch.setattr(fresh, "receipt", receipt)
    monkeypatch.setattr(
        fresh, "Forward", lambda: pytest.fail("Resumed evidence must avoid model calls")
    )
    result = fresh.capture(data, "image_confirmation")
    assert result["images"] == result["dino_calls"] == 1
    assert result["prediction_gt_used"] is False
    assert seen == [("image_confirmation", expected)]
    assert fresh.capture(data, "image_confirmation") == result


@pytest.mark.parametrize(
    "initial_winner,expanded_winner,expected_stage",
    [
        ("chosen", "expanded_4", "expanded"),
        ("chosen", None, "existing_only"),
        (None, None, "no_winner"),
    ],
)
def test_expansion_freezes_one_initial_policy_and_never_reselects_parameters(
    tmp_path, monkeypatch, initial_winner, expanded_winner, expected_stage
):
    data = SimpleNamespace(root=tmp_path)
    chosen, unrelated = policy("free"), policy("fit42")
    atomic_json(
        tmp_path / "initial_decision.json",
        dict(
            winner=initial_winner,
            diagnostic_ranking=["chosen", "unrelated"],
            selected_policy=chosen if initial_winner else None,
        ),
    )
    atomic_json(
        tmp_path / "development.json",
        {"identity": {"arms": {"chosen": chosen, "unrelated": unrelated}}},
    )
    observed = []
    monkeypatch.setattr(orchestration, "margins", lambda *args: {"a": {0: 0.1}})

    def review(*args, **kwargs):
        assert kwargs["threshold"] == chosen["threshold"]
        assert kwargs["expansion"] is True
        return {("a", 0): "dress"}

    def evaluate(_data, _features, role, arms, labels, output_name):
        observed.append((role, deepcopy(arms)))
        atomic_json(tmp_path / f"{output_name}.json", {"role": role})
        return {"role": role}

    monkeypatch.setattr(orchestration, "teacher_stage", review)
    monkeypatch.setattr(orchestration, "evaluate_role", evaluate)
    monkeypatch.setattr(
        orchestration,
        "select",
        lambda *args: dict(
            winner=expanded_winner,
            selected_policy=(
                dict(chosen, allow_new=True, cap=4) if expanded_winner else None
            ),
        ),
    )
    result = orchestration.expansion(data, object())
    assert result["stage"] == expected_stage
    assert result["automatic_adoption"] is False
    assert [role for role, _ in observed] == list(orchestration.INITIAL)
    for _, arms in observed:
        assert arms == {
            f"expanded_{cap}": dict(chosen, allow_new=True, cap=cap) for cap in (2, 4)
        }
    frozen = read(tmp_path / "expansion_selection.json")
    assert frozen["policy"] == chosen
    assert frozen["diagnostic"] is (initial_winner is None)
    if initial_winner is None and expanded_winner is None:
        assert result["policy"] is None


@pytest.mark.parametrize("head", [None, "semantic", "free"])
def test_seed_repeat_is_only_required_for_the_selected_trained_head(
    tmp_path, monkeypatch, head
):
    data = SimpleNamespace(root=tmp_path)
    monkeypatch.setattr(
        orchestration,
        "train_models",
        lambda *a, **k: pytest.fail("Unexpected retraining"),
    )
    assert orchestration.seed_check(
        data, None, {"policy": policy(head) if head else None}
    ) == {"required": False, "passed": True}


@pytest.mark.parametrize("allow_new,fail_role", [(False, None), (True, "mining")])
def test_seed7_reuses_selected_parameters_and_failures_block_gate(
    tmp_path, monkeypatch, allow_new, fail_role
):
    data = SimpleNamespace(root=tmp_path)
    selected = policy("fit42", allow_new)
    calls, reviewed = [], []

    def train(_data, _features, **kwargs):
        calls.append(kwargs)

    def evaluate(_data, _features, role, arms, labels, output_name):
        assert arms == {"seed7": dict(selected, head="fit7")}
        atomic_json(tmp_path / f"{output_name}.json", {"role": role})
        return {
            "candidates": {
                "seed7": {"checks": {"preserved": role != fail_role, "protected": True}}
            }
        }

    def review(*args, **kwargs):
        reviewed.append(kwargs)
        return {}

    monkeypatch.setattr(orchestration, "train_models", train)
    monkeypatch.setattr(orchestration, "evaluate_role", evaluate)
    monkeypatch.setattr(orchestration, "teacher_stage", review)
    monkeypatch.setattr(orchestration, "margins", lambda *args: {})
    monkeypatch.setattr(
        orchestration, "Reviews", lambda *args: SimpleNamespace(labels=lambda role: {})
    )
    result = orchestration.seed_check(data, object(), {"policy": selected})
    assert calls == [{"include_seed7": True}]
    assert result["required"] is True
    assert result["passed"] is (fail_role is None)
    assert len(reviewed) == 3
    assert all(item.get("expansion", False) is allow_new for item in reviewed)


def test_run_does_not_start_fresh_confirmation_after_failed_regression(
    tmp_path, monkeypatch
):
    data = SimpleNamespace(root=tmp_path, teacher_pilot=lambda: "pilot-manifest")
    atomic_json(tmp_path / "teacher_pilot/decision.json", {"winner": "mock"})
    calls = []
    for name in ("prepare", "feature_stage", "initial", "freeze", "report"):
        monkeypatch.setattr(
            orchestration, name, lambda *a, _name=name, **k: calls.append(_name)
        )
    monkeypatch.setattr(
        orchestration,
        "Features",
        lambda d: SimpleNamespace(close=lambda: calls.append("close")),
    )
    monkeypatch.setattr(orchestration, "expansion", lambda *a: {"name": "candidate"})
    monkeypatch.setattr(orchestration, "seed_check", lambda *a: {"passed": True})
    monkeypatch.setattr(orchestration, "historical", lambda *a: {"passed": False})
    monkeypatch.setattr(
        orchestration,
        "confirmation",
        lambda *a: pytest.fail("Fresh data may not be used after a failed gate"),
    )
    orchestration.run(data)
    assert calls[-2:] == ["report", "close"]


def scoped_teacher_fixture(tmp_path, monkeypatch):
    row = dict(
        image_id="validation/1",
        image_path="image-only.png",
        image_sha256="fixed-image",
        prediction_path="prediction-only.npz",
        candidate_ids=[0, 1, 2, 3, 4],
        current_supplements=[[0, 0.8], [1, 0.6]],
        hard_probabilities={"1": 0.6},
    )
    data = SimpleNamespace(root=tmp_path, records=lambda _: [row])
    stored = {(row["image_id"], 1): "non_dress"}

    class CachedReviews(Reviews):
        def collect(self, role, **kwargs):
            return {"status": "complete"}

        def labels(self, role):
            return dict(stored)

    monkeypatch.setattr(orchestration, "Reviews", CachedReviews)
    return data, row["image_id"], stored


def test_existing_teacher_identity_does_not_change_after_expansion_reviews(
    tmp_path, monkeypatch
):
    data, image, stored = scoped_teacher_fixture(tmp_path, monkeypatch)
    before = orchestration.teacher_stage(data, None, "development")
    stored.update(
        {(image, 2): "dress", (image, 3): "non_dress", (image, 4): "uncertain"}
    )
    after = orchestration.teacher_stage(data, None, "development")
    assert before == after == {(image, 1): "non_dress"}
    # Old dual index 0 is immutable and never creates an extra review requirement.
    assert (image, 0) not in after


def test_expansion_teacher_scope_excludes_other_policy_or_seed_reviews(
    tmp_path, monkeypatch
):
    data, image, stored = scoped_teacher_fixture(tmp_path, monkeypatch)
    stored.update(
        {(image, 2): "dress", (image, 3): "non_dress", (image, 4): "uncertain"}
    )
    selected = orchestration.teacher_stage(
        data,
        None,
        "development",
        expansion=True,
        margins_by_image={image: {0: 0.9, 1: -0.2, 2: 0.04, 3: 0.03, 4: -0.01}},
        threshold=0.03,
    )
    assert selected == {(image, 1): "non_dress", (image, 2): "dress"}
    seed = orchestration.teacher_stage(
        data,
        None,
        "development",
        expansion=True,
        margins_by_image={image: {0: 0.9, 1: -0.2, 2: 0.02, 3: 0.05, 4: -0.01}},
        threshold=0.03,
    )
    assert seed == {(image, 1): "non_dress", (image, 3): "non_dress"}


def test_completed_teacher_summary_cannot_silently_omit_a_required_label(
    tmp_path, monkeypatch
):
    data, image, _ = scoped_teacher_fixture(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="lacks required evidence"):
        orchestration.teacher_stage(
            data,
            None,
            "development",
            expansion=True,
            margins_by_image={image: {0: 0.9, 1: -0.2, 2: 0.04, 3: 0.03, 4: -0.01}},
            threshold=0.03,
        )


def isolated_rows():
    return {
        role: [
            dict(
                image_id=role + "/1",
                image_sha256=role + "-bytes",
                pair_id=role + "-product",
            )
        ]
        for role in orchestration.COUNTS
    }


def test_all_cohorts_are_image_disjoint_and_train_groups_are_independent():
    values = isolated_rows()
    # Numeric product IDs may overlap across official splits without proving identity.
    values["development"][0]["pair_id"] = values["train"][0]["pair_id"]
    result = orchestration.validate_cohorts(SimpleNamespace(rows=values.__getitem__))
    assert result["image_id_and_bytes_disjoint"] is True
    assert result["train_calibration_mining_groups_disjoint"] is True
    assert (
        result["cross_split_numeric_product_ids_not_used_for_global_group_claim"]
        is True
    )


@pytest.mark.parametrize(
    "left,right,field",
    [
        ("train", "calibration", "pair_id"),
        ("calibration", "mining", "pair_id"),
        ("development", "formal", "image_id"),
        ("formal", "image_confirmation", "image_sha256"),
        ("confirmation", "group_confirmation", "image_id"),
    ],
)
def test_any_image_overlap_or_training_product_overlap_stops_preparation(
    left, right, field
):
    values = isolated_rows()
    values[right][0][field] = values[left][0][field]
    with pytest.raises(ValueError, match="overlap"):
        orchestration.validate_cohorts(SimpleNamespace(rows=values.__getitem__))
