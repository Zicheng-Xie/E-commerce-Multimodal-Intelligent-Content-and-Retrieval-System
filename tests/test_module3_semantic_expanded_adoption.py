"""Default expanded adoption is exact, model-free until smoke and resumable."""

from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

import module3_semantic_expanded_adoption as adoption
from module3_selected import _save_tier_outputs
from multimodal_ecommerce.dress_hard_verifier import compact
from multimodal_ecommerce.dress_inference import atomic_json
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.regression_metrics import evaluate_curves


def prediction(hard=False):
    count = 2 if hard else 1
    return dict(
        labels=np.array([1, 3][:count]),
        scores=np.array([0.7, 0.4][:count], np.float32),
        boxes=np.tile(np.array([0, 0, 4, 4], np.float32), (count, 1)),
        masks=np.ones((count, 4, 4), bool),
        source=np.array(["native", "hard_verifier"][:count]),
        is_supplement=np.array([False, True][:count]),
        source_indices=np.array([0, 0][:count]),
        linked_baseline_indices=np.array([-1, 0][:count]),
        region_indices=np.array([0, 0][:count]),
    )


def row(image, hard=False):
    return dict(
        image_id=image,
        image_sha256=image + "-bytes",
        native_count=1,
        labels=[1],
        native_scores=[float(np.float32(0.7))],
        gt_labels=[1 if hard else 3],
        mask_ious=[[1.0]],
        candidate_ids=[0],
        targets=[1 if hard else 3],
        raw_supplement_scores=[float(np.float32(0.4))],
        old_dual_links=[],
        hard_probabilities={"0": 0.6} if hard else {},
    )


def fixture(tmp_path, monkeypatch):
    root, experiment = tmp_path / "adopt", tmp_path / "frozen"
    root.mkdir()
    experiment.mkdir()
    marker = tmp_path / "default.json"
    atomic_json(marker, {"default": "expanded_2"})
    release = {"adapter_checkpoint": "none", "policy": adoption.POLICY}
    identity = {"frozen": True}
    monkeypatch.setattr(adoption, "_inputs", lambda *_: (release, identity))
    monkeypatch.setattr(adoption, "COUNTS", {role: 2 for role in adoption.COUNTS})
    records = {
        role: [row(role + "/a"), row(role + "/b", True)] for role in adoption.COUNTS
    }

    class Data:
        def __init__(self, unused):
            pass

        def records(self, role):
            return records[role]

        def rows(self, role):
            return records[role]

        def load(self, role, record):
            return (
                None,
                None,
                prediction(bool(record["hard_probabilities"])),
                None,
                None,
                None,
                None,
            )

        def close(self):
            pass

    class Features:
        def __init__(self, data):
            pass

        def load(self, role, record):
            assert "role" not in record  # Catalog hashes must remain unchanged.
            return dict(
                ids=np.array([0]),
                margin=np.array([-0.2 if record["hard_probabilities"] else 0.2]),
            )

        def close(self):
            pass

    def teacher(data, features, role, margins):
        return {
            (record["image_id"], 0): (
                "non_dress" if record["hard_probabilities"] else "dress"
            )
            for record in records[role]
        }

    monkeypatch.setattr(adoption, "Data", Data)
    monkeypatch.setattr(adoption, "Features", Features)
    monkeypatch.setattr(adoption.TipCacheAdapter, "load", lambda _: None)
    monkeypatch.setattr(adoption, "_teacher", teacher)
    data = Data(None)
    for role, cohort in records.items():
        lines, compacts = [], []
        labels = teacher(None, None, role, None)
        for record in cohort:
            margins = {
                0: float(np.float32(-0.2 if record["hard_probabilities"] else 0.2))
            }
            current, formal, _, audit = adoption._replay_image(
                data, role, record, record, margins, labels
            )
            value = compact(adoption._item(record), adoption._supplements(formal))
            lines.append(
                dict(
                    image_id=record["image_id"],
                    record_sha256=digest(record),
                    arms={adoption.ARM: dict(compact=value, audit=audit)},
                )
            )
            compacts.append(value)
        replay = experiment / f"{role}_expanded.replay.jsonl"
        replay.write_text("".join(json.dumps(v) + "\n" for v in lines))
        atomic_json(
            experiment / f"{role}_expanded.json",
            dict(
                images=2,
                replay_sha256=adoption.sha256_file(replay),
                identity=dict(
                    arms={adoption.ARM: adoption.POLICY},
                    teacher_sha256=digest(
                        sorted((im, i, label) for (im, i), label in labels.items())
                    ),
                ),
                candidates={
                    adoption.ARM: dict(curves=evaluate_curves(compacts, "mask_ious"))
                },
            ),
        )
    return root, experiment, marker, records


def test_replay_reproduces_all_rows_curves_and_reuses_original_timing(
    tmp_path, monkeypatch
):
    root, experiment, marker, _ = fixture(tmp_path, monkeypatch)
    first = adoption.replay(root, experiment, marker)
    assert first["status"] == "passed" and first["images"] == 6
    assert first["real_large_model_calls"] == 0
    assert all(
        c["per_image_exact"] and c["protected_exact"] and c["curves_exact"]
        for c in first["cohorts"].values()
    )
    monkeypatch.setattr(
        adoption,
        "Data",
        lambda *_: pytest.fail("Complete replay should reuse verified receipt"),
    )
    assert adoption.replay(root, experiment, marker) == first
    atomic_json(root / "mining_replay.json", {"tampered": True})
    with pytest.raises(ValueError, match="Completed adoption replay identity changed"):
        adoption.replay(root, experiment, marker)


def test_replay_rejects_partial_cohort_or_changed_native_prediction(
    tmp_path, monkeypatch
):
    root, experiment, marker, _ = fixture(tmp_path, monkeypatch)
    path = experiment / "development_expanded.json"
    value = json.loads(path.read_text())
    value["images"] = 1
    atomic_json(path, value)
    with pytest.raises(ValueError, match="entire original cohort"):
        adoption.replay(root, experiment, marker)
    assert not (root / "replay.json").exists()


def test_case_selection_is_fixed_and_covers_four_branches_in_three_images():
    cases = [
        dict(
            image_id=str(i),
            image_sha256=str(i),
            new_formal=False,
            hard_demoted=False,
            has_old_dual=False,
            empty_candidates=False,
        )
        for i in range(4)
    ]
    cases[0].update(new_formal=True, has_old_dual=True)
    cases[1]["hard_demoted"] = True
    cases[2]["empty_candidates"] = True
    chosen, coverage = adoption.select_cases(list(reversed(cases)))
    assert [c["image_id"] for c in chosen] == ["0", "1", "2"]
    assert all(coverage.values())
    cases[0]["new_formal"] = False
    with pytest.raises(ValueError, match="actual new formal addition"):
        adoption.select_cases(cases)


def test_prepare_without_marker_never_constructs_model_or_data(tmp_path, monkeypatch):
    monkeypatch.setattr(
        adoption, "Data", lambda *_: pytest.fail("No data/model before marker")
    )
    assert adoption.prepare(tmp_path, tmp_path, tmp_path / "missing") == {
        "status": "waiting_for_adoption_marker",
        "real_large_model_calls": 0,
    }


def launch_fixture(tmp_path):
    folder, launches = tmp_path / "predictions", tmp_path / "launches"
    folder.mkdir()
    launches.mkdir()
    case = dict(
        image_id="validation/a", image_sha256="sha", image_path="only-image.png"
    )
    marker = tmp_path / "config.json"
    atomic_json(marker, {"policy": adoption.POLICY})
    receipt = folder / "sha.json"
    atomic_json(receipt, {"complete": True})
    log = launches / "sha_001.log"
    log.write_text("PREDICTED expanded_2\n")
    value = dict(
        status="completed",
        returncode=0,
        command=adoption.public_command(folder, case),
        image_id=case["image_id"],
        image_sha256=case["image_sha256"],
        manifest_sha256="manifest",
        config_sha256=adoption.sha256_file(marker),
        log_path=str(log),
        log_sha256=adoption.sha256_file(log),
        prediction_receipt_sha256=adoption.sha256_file(receipt),
    )
    return folder, case, marker, log, value


@pytest.mark.parametrize("change", ["explicit_config", "log", "manifest", "receipt"])
def test_default_cli_launch_cannot_be_forged_by_any_old_json(tmp_path, change):
    folder, case, marker, log, value = launch_fixture(tmp_path)
    adoption.validate_launch(value, tmp_path, folder, case, marker, "manifest")
    if change == "explicit_config":
        value["command"] += ["--config", str(marker)]
    elif change == "log":
        log.write_text("changed output")
    elif change == "manifest":
        value["manifest_sha256"] = "other"
    else:
        atomic_json(folder / "sha.json", {"different": True})
    with pytest.raises(ValueError, match="launch provenance changed"):
        adoption.validate_launch(value, tmp_path, folder, case, marker, "manifest")


def test_adoption_requires_release_declaration_and_exact_policy(tmp_path):
    marker = tmp_path / "marker.json"
    atomic_json(marker, {"new": "release"})
    config = dict(
        adoption=dict(basis="explicit_user_acceptance", user_request="use expanded_2")
    )
    receipt = dict(
        selection_sha256=adoption.sha256_file(marker),
        adoption=deepcopy(config["adoption"]),
        timing=dict(
            semantic_tiers_v3=dict(
                adoption="explicit_user_acceptance",
                policy=adoption.POLICY,
                config_sha256=adoption.sha256_file(marker),
            )
        ),
    )
    adoption.validate_adoption(receipt, config, marker)
    receipt["timing"]["semantic_tiers_v3"]["policy"] = dict(
        adoption.POLICY, allow_new=False
    )
    with pytest.raises(ValueError, match="declaration differs"):
        adoption.validate_adoption(receipt, config, marker)


def test_failed_cli_attempt_logs_are_preserved_and_retry_is_new_attempt(
    tmp_path, monkeypatch
):
    root, experiment, marker, _ = fixture(tmp_path, monkeypatch)
    replayed = adoption.replay(root, experiment, marker)
    case = dict(
        image_id="validation/new", image_sha256="image-sha", image_path="image-only.png"
    )
    manifest = dict(identity=replayed["identity"], cases=[case])
    atomic_json(root / "smoke_manifest.json", manifest)
    monkeypatch.setattr(
        adoption, "prepare", lambda *_: dict(status="prepared", manifest=manifest)
    )
    monkeypatch.setattr(
        adoption,
        "_release",
        lambda *_: dict(teacher_cache_root=str(root / "runtime_teacher")),
    )
    monkeypatch.setattr(adoption, "completed_output", lambda *_: None)
    calls = []

    def fail(command, stdout, **kwargs):
        assert "--config" not in command
        calls.append(command)
        stdout.write("first explicit engine failure\n")
        return SimpleNamespace(returncode=2)

    monkeypatch.setattr(adoption.subprocess, "run", fail)
    first = adoption.smoke(root, experiment, marker)
    launch = root / "launches/image-sha_001.json"
    original = {p: p.read_bytes() for p in (launch, launch.with_suffix(".log"))}
    assert first["status"] == "failed"
    assert adoption.smoke(root, experiment, marker)["status"] == "failed"
    assert len(calls) == 2
    for path, content in original.items():
        assert path.read_bytes() == content
    assert (root / "launches/image-sha_002.json").exists()
    assert (root / "smoke_failed_001.json").exists()
    assert (root / "smoke_failed_002.json").exists()


def test_successful_smoke_resume_is_stable_while_attempt_keeps_reuse_observation(
    tmp_path, monkeypatch
):
    root, experiment, marker, _ = fixture(tmp_path, monkeypatch)
    verified = adoption.replay(root, experiment, marker)
    image = tmp_path / "input.png"
    Image.new("RGB", (4, 4)).save(image)
    record = row("validation/new")
    data = SimpleNamespace(
        load=lambda *_: (None, None, prediction(), None, None, None, None)
    )
    current, formal, side, _ = adoption._replay_image(
        data,
        "development",
        record,
        record,
        {0: 0.2},
        {(record["image_id"], 0): "dress"},
    )
    expected = {
        name: adoption._store_prediction(
            root / "expected" / (name + ".npz"), value, (4, 4)
        )
        for name, value in (
            ("current", current),
            ("formal", formal),
            ("supplemental", side),
        )
    }
    case = dict(
        image_id=record["image_id"],
        image_sha256=adoption.sha256_file(image),
        image_path=str(image),
        expected=expected,
    )
    manifest = dict(identity=verified["identity"], cases=[case])
    atomic_json(root / "smoke_manifest.json", manifest)
    config = dict(
        policy=adoption.POLICY,
        adoption=dict(basis="explicit_user_acceptance"),
        teacher_cache_root=str(root / "runtime_teacher"),
    )
    monkeypatch.setattr(
        adoption, "prepare", lambda *_: dict(status="prepared", manifest=manifest)
    )
    monkeypatch.setattr(adoption, "_release", lambda *_: config)
    monkeypatch.setattr(
        adoption,
        "validate_receipt",
        lambda *_: dict(passed=True, teacher_prompt_receipts=2),
    )
    commands = []

    def commit(command, stdout, **kwargs):
        commands.append(command)
        folder = root / "predictions"
        folder.mkdir(exist_ok=True)
        sha = case["image_sha256"]
        receipt = dict(
            image_sha256=sha,
            selection_sha256=adoption.sha256_file(marker),
            adoption=config["adoption"],
            timing=dict(
                semantic_tiers_v3=dict(
                    policy=adoption.POLICY,
                    adoption="explicit_user_acceptance",
                    config_sha256=adoption.sha256_file(marker),
                )
            ),
        )
        _save_tier_outputs(
            folder / (sha + ".npz"),
            folder / "supplemental" / (sha + ".supplemental.npz"),
            formal,
            side,
            (4, 4),
            receipt,
        )
        stdout.write("PREDICTED expanded_2\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(adoption.subprocess, "run", commit)
    first = adoption.smoke(root, experiment, marker)
    committed = (root / "smoke.json").read_bytes()
    assert first["passed"] is True
    monkeypatch.setattr(
        adoption.subprocess,
        "run",
        lambda *a, **k: pytest.fail("Committed prediction must not rerun models"),
    )
    second = adoption.smoke(root, experiment, marker)
    assert first == second
    assert (root / "smoke.json").read_bytes() == committed
    assert len(commands) == 1 and "--config" not in commands[0]
    observations = [
        json.loads((root / f"smoke_attempt_{i:03d}.json").read_text())[
            "execution_observations"
        ]
        for i in (1, 2)
    ]
    assert observations[0][0]["reused_output"] is False
    assert observations[1][0]["reused_output"] is True
