"""Frozen cohort provenance, non-oracle history, local budget and selection."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

import module3_joint_protocol as protocol
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.segmentation import sha256_file


def curves(dress=0.5):
    return dict(
        variant="baseline",
        gt_assisted=False,
        per_class={
            "1": dict(ap=0.6, ap50=0.7, ap75=0.65),
            "2": dict(ap=0.55, ap50=0.7, ap75=0.6),
            "3": dict(ap=dress, ap50=dress + 0.1, ap75=dress + 0.05),
        },
    )


def evaluated(dress=0.5, precision=0.6, lost=0, role="calibration"):
    return dict(
        role=role,
        images=protocol.COUNTS[role],
        curves=curves(dress),
        protected_arrays_exact=True,
        supplements=dict(precision=precision, lost_correct=lost),
    )


def reference(dress=0.5):
    return dict(
        dress={m: curves(dress)["per_class"]["3"][m] for m in protocol.METRICS},
        expanded_precision=0.5,
        parent_curves=curves(dress),
    )


class FakeData:
    def __init__(self, root):
        self.root = root
        self.values = {}
        for i, role in enumerate(protocol.COUNTS):
            image = root / f"{role}.jpg"
            image.write_bytes(f"different image {i}".encode())
            split = "train" if role in ("train", "calibration") else "validation"
            row = dict(
                image_id=f"{split}/{i}",
                image_path=str(image),
                image_sha256=sha256_file(image),
                split=split,
                pair_id=i + 1,
            )
            self.values[role] = [row]
            self.manifest(role).write_text(json.dumps(row) + "\n")

    def manifest(self, role):
        return self.root / f"{role}.jsonl"

    def rows(self, role):
        return self.values[role]

    def close(self):
        pass


def project(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol, "COUNTS", {name: 1 for name in protocol.COUNTS})
    data = FakeData(tmp_path)
    histories = {}
    for role in protocol.COUNTS:
        if role == "train":
            continue
        folder = tmp_path / f"history_{role}"
        folder.mkdir()
        source = folder / f"{role}.json"
        atomic_json(
            source,
            dict(
                role=role,
                images=1,
                baseline=evaluated(0.5),
                identity=dict(
                    inputs={str(data.manifest(role)): sha256_file(data.manifest(role))}
                ),
                candidates={
                    "expanded_2": evaluated(0.51),
                    "ordinary": evaluated(0.52),
                    "rank_oracle": dict(
                        evaluated(0.99), curves=dict(curves(0.99), gt_assisted=True)
                    ),
                    "fake_auxiliary": dict(
                        evaluated(0.98), curves=dict(curves(0.98), gt_assisted=True)
                    ),
                },
            ),
        )
        histories[role] = [str(source)]
    marker = tmp_path / "current.json"
    marker.write_text('{"selected":"expanded_2"}')
    config_path = tmp_path / "config.json"
    atomic_json(
        config_path,
        dict(
            current_release=str(marker),
            historical_sources=histories,
            local_budget_hours=24,
            device="cpu",
        ),
    )
    monkeypatch.setattr(protocol, "_load_release", lambda _: {"selected": "expanded_2"})
    monkeypatch.setattr(protocol, "_new_data", lambda _: data)
    return data, config_path


def test_prepare_freezes_real_history_envelope_and_refuses_changed_image(
    tmp_path, monkeypatch
):
    data, config_path = project(tmp_path, monkeypatch)
    output = tmp_path / "out"
    value, config = protocol.prepare_protocol(output, config_path)
    assert value["historical_envelopes"]["formal"]["dress"]["ap"] == 0.52
    assert (
        value["historical_envelopes"]["formal"]["winners"]["ap"]["candidate"]
        == "ordinary"
    )
    assert value["actual_cuda_seconds"] == 0
    assert value["compute_scope"] == "local_cpu_or_mps_only"
    assert protocol.validate_protocol(output) == value
    assert protocol.prepare_protocol(output, config_path) == (value, config)
    Path(data.rows("formal")[0]["image_path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Image bytes"):
        protocol.validate_protocol(output)


@pytest.mark.parametrize("change", ["id", "bytes", "group", "test"])
def test_cohort_leakage_and_official_test_are_rejected(tmp_path, monkeypatch, change):
    data, _ = project(tmp_path, monkeypatch)
    cal = data.rows("calibration")[0]
    train = data.rows("train")[0]
    if change == "id":
        cal["image_id"] = train["image_id"]
    elif change == "bytes":
        cal["image_sha256"] = train["image_sha256"]
    elif change == "group":
        cal["pair_id"] = train["pair_id"]
    else:
        cal["split"] = "test"
    with pytest.raises(ValueError):
        protocol._cohorts(data, verify_images=False)


def test_history_with_another_manifest_or_control_cannot_count(tmp_path, monkeypatch):
    data, config_path = project(tmp_path, monkeypatch)
    config = read(config_path)
    source = Path(config["historical_sources"]["formal"][0])
    history = read(source)
    history["identity"]["inputs"][str(data.manifest("formal"))] = "bad"
    atomic_json(source, history)
    with pytest.raises(ValueError, match="manifest changed"):
        protocol.prepare_protocol(tmp_path / "out", config_path)


def test_budget_persists_retries_and_refuses_reset_cloud_and_overrun(tmp_path):
    ledger = protocol.BudgetLedger(tmp_path, limit_hours=1)
    ledger.charge("features", 200, "cpu", "attempt1")
    ledger.charge("features", 200, "cpu", "attempt1")
    assert ledger.snapshot()["elapsed_seconds"] == 200
    resumed = protocol.BudgetLedger(tmp_path, limit_hours=1)
    resumed.charge("features", 100, "mps", "attempt2")
    assert resumed.snapshot()["elapsed_seconds"] == 300
    assert resumed.snapshot()["actual_cuda_seconds"] == 0
    assert resumed.remaining_seconds() == 3300
    with pytest.raises(ValueError, match="overwrite"):
        resumed.charge("features", 10, "cpu", "attempt1")
    with pytest.raises(ValueError, match="change"):
        protocol.BudgetLedger(tmp_path, limit_hours=24)
    with pytest.raises(ValueError, match="CPU/MPS"):
        resumed.charge("features", 1, "cuda", "cloud")
    with pytest.raises(protocol.BudgetExceeded):
        resumed.charge("features", 1000, "cpu", "overrun")
    assert resumed.snapshot()["elapsed_seconds"] == 1300
    assert resumed.remaining_seconds("features") == 0


def test_budget_measure_rejects_invalid_device_before_entering_work(tmp_path):
    ledger = protocol.BudgetLedger(tmp_path)
    entered = False
    with pytest.raises(ValueError):
        with ledger.measure("features", "cuda", "bad"):
            entered = True
    assert entered is False


def test_threshold_selection_only_declared_calibration_and_protection():
    result = protocol.choose_threshold(
        {"0.50": evaluated(0.51), 0.7: evaluated(0.53), 0.85: evaluated(0.52)},
        reference(),
    )
    assert result["threshold"] == 0.7
    assert result["selection_role"] == "calibration"
    bad = evaluated(0.85)
    bad["curves"]["per_class"]["1"]["ap"] += 0.001
    assert (
        protocol.choose_threshold(
            {t: deepcopy(bad) for t in protocol.THRESHOLDS}, reference()
        )["threshold"]
        is None
    )
    with pytest.raises(ValueError, match="declared"):
        protocol.choose_threshold({0.9: evaluated()}, reference())


def test_candidate_checks_both_selection_roles_and_ties_prefer_simplicity():
    refs = {role: reference() for role in ("calibration", "development")}
    a = evaluated(0.52)
    b = evaluated(0.53)
    low = evaluated(0.49)
    da = dict(a, role="development", images=protocol.COUNTS["development"])
    db = dict(b, role="development", images=protocol.COUNTS["development"])
    dl = dict(low, role="development", images=protocol.COUNTS["development"])
    selection = protocol.choose_candidate(
        {"A": da, "B": db, "C": da}, {"A": a, "B": low, "C": a}, refs
    )
    assert selection["selected"] == "A"
    assert selection["regression_used_for_selection"] is False
    assert selection["default_changed"] is False
    assert (
        protocol.choose_candidate(
            {"A": dl},
            {"A": low},
            refs,
            unavailable_arms={"B": "refiner pilot failed", "C": "LoRA pilot failed"},
        )["selected"]
        is None
    )


def test_regression_requires_same_full_candidate_and_six_strict_improvements():
    results = {
        role: dict(
            evaluated(0.52, role=role),
            selected_candidate="B",
            images=protocol.COUNTS[role],
        )
        for role in ("formal", "confirmation")
    }
    refs = {role: reference() for role in results}
    assert protocol.regression_acceptance(results, refs)["passed"] is True
    results["confirmation"]["curves"] = curves(0.5)
    assert protocol.regression_acceptance(results, refs)["passed"] is False
    results["confirmation"]["selected_candidate"] = "A"
    with pytest.raises(ValueError, match="single frozen"):
        protocol.regression_acceptance(results, refs)
    results["confirmation"]["selected_candidate"] = "B"
    results["formal"]["images"] -= 1
    with pytest.raises(ValueError, match="Partial"):
        protocol.regression_acceptance(results, refs)


def test_gt_exclusion_uses_evidence_not_chosen_names():
    value = evaluated(0.7)
    assert protocol._safe_result(value, "oracle_free_model")
    bad = deepcopy(value)
    bad["curves"]["gt_assisted"] = True
    assert not protocol._safe_result(bad, "ordinary_model")
    del bad["curves"]["gt_assisted"]
    assert not protocol._safe_result(bad, "unknown_evidence")
    bad = deepcopy(value)
    bad["curves"]["purpose"] = "auxiliary_not_model_result"
    assert not protocol._safe_result(bad, "ordinary_model")


def test_v2_separate_evaluation_and_capture_provenance(tmp_path, monkeypatch):
    data, config_path = project(tmp_path, monkeypatch)
    config = read(config_path)
    path = Path(config["historical_sources"]["formal"][0])
    result = read(path)
    capture_protocol = dict(
        input_sha256={
            str(data.manifest("formal")): sha256_file(data.manifest("formal"))
        }
    )
    capture = dict(identity=protocol.digest(capture_protocol), role="formal", images=1)
    evaluation = dict(capture_identity=protocol.digest(capture_protocol))
    result["identity"] = dict(
        protocol=protocol.digest(evaluation), capture=protocol.digest(capture)
    )
    result["capture"] = capture
    atomic_json(path.parent / "protocol.json", capture_protocol)
    atomic_json(path.parent / "evaluation_identity.json", evaluation)
    atomic_json(path, result)
    cohort = protocol._cohorts(data, False)["formal"]
    envelope, files = protocol.historical_envelope(config, "formal", cohort)
    assert envelope["dress"]["ap"] == 0.52
    assert str(path.parent / "evaluation_identity.json") in files
    result["capture"]["images"] = 2
    atomic_json(path, result)
    with pytest.raises(ValueError, match="capture linkage"):
        protocol.historical_envelope(config, "formal", cohort)


def test_incomplete_or_wrong_role_selection_never_freezes():
    with pytest.raises(ValueError, match="All three"):
        protocol.choose_threshold({0.5: evaluated(0.6)}, reference())
    formal = evaluated(0.8, role="formal")
    with pytest.raises(ValueError, match="designated cohort"):
        protocol.choose_threshold({t: formal for t in protocol.THRESHOLDS}, reference())
    refs = {r: reference() for r in ("calibration", "development")}
    cal = evaluated(0.6)
    dev = evaluated(0.6, role="development")
    with pytest.raises(ValueError, match="unavailability"):
        protocol.choose_candidate({"A": dev}, {"A": cal}, refs)
    with pytest.raises(ValueError, match="both calibration"):
        protocol.choose_candidate({"A": dev}, {}, refs)
    bad = deepcopy(dev)
    bad["curves"]["gt_assisted"] = True
    with pytest.raises(ValueError, match="GT-assisted"):
        protocol.choose_candidate(
            {"A": bad},
            {"A": cal},
            refs,
            unavailable_arms={"B": "unsupported", "C": "unsupported"},
        )


@pytest.mark.parametrize(
    "change",
    [
        "cuda_flag",
        "external_flag",
        "sam_device",
        "quality_device",
        "counts",
        "thresholds",
        "test",
        "adopt",
    ],
)
def test_local_configuration_contract_is_enforced(tmp_path, monkeypatch, change):
    _, config_path = project(tmp_path, monkeypatch)
    config = read(config_path)
    if change == "cuda_flag":
        config["cuda_allowed"] = True
    elif change == "external_flag":
        config["external_gpu_allowed"] = True
    elif change == "sam_device":
        config["device_policy"] = {"sam": "cuda"}
    elif change == "quality_device":
        config["quality"] = {"device": "cuda"}
    elif change == "counts":
        config["counts"] = {"train": 1}
    elif change == "thresholds":
        config["admission_thresholds"] = [0.5, 0.6]
    elif change == "test":
        config["official_test_used"] = True
    else:
        config["automatic_adoption"] = True
    atomic_json(config_path, config)
    with pytest.raises(ValueError):
        protocol.prepare_protocol(tmp_path / "out", config_path)
