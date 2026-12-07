from types import SimpleNamespace

import pytest

from multimodal_ecommerce import module3_conditional_release as release
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.segmentation import sha256_file


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    guard = tmp_path / "guard.json"
    config = tmp_path / "guard-config.json"
    atomic_json(guard, {"selected_candidate": "containment"})
    atomic_json(config, {"max_supplements": 2})
    study = SimpleNamespace(
        config=read(config),
        config_path=config,
        upstream={"models": {"sam": "frozen-model"}},
        base_config={"device": "cpu", "box_batch_size": 4},
    )
    selection = {"selected": release.EXPECTED_GUARD}
    monkeypatch.setattr(release, "CURRENT_GUARD", guard)
    monkeypatch.setattr(
        release, "load_guard_release", lambda _: (read(guard), study, selection)
    )
    stage, old = tmp_path / "stage4", tmp_path / "adapter"
    monkeypatch.setattr(release, "STAGE4", stage)
    monkeypatch.setattr(release, "EDGE_PILOT", old)
    manifest = {"rank": 4}
    atomic_json(old / "pilot_manifest.json", manifest)
    checkpoint = old / "decoder_lora_rank4.pt"
    checkpoint.write_bytes(b"fake frozen adapter")
    identity, adapter_sha = digest(manifest), sha256_file(checkpoint)
    old_result = dict(
        status="pilot_gate_failed", identity=identity, adapter_sha256=adapter_sha
    )
    atomic_json(old / "result.json", old_result)

    capture_folder = stage / "fresh" / "pilot"
    capture = dict(
        images=32,
        selected={"strict": 0, "loose": 1},
        receipts_sha256="frozen-receipts",
        original_payload_parity=True,
        inference_gt_used=False,
        subset_parity_mismatched_images={"loose": 0},
        adapter_training_updates=0,
    )
    atomic_json(capture_folder / "summary.json", capture)
    capture_protocol = dict(
        evidence={str(guard): sha256_file(guard)},
        upstream_identity=digest(study.upstream),
        batch_size=4,
        device="cpu",
        encoder_mode="shared_native_hq_only",
        annotation_free_inference=True,
        loose_cutoffs=[0.95, 0.95],
        logit_offset=1.0,
        adapter_sha256=adapter_sha,
        historical_adapter_status=old_result["status"],
    )
    atomic_json(capture_folder / "protocol.json", capture_protocol)
    protocol = dict(
        stage=4,
        prior_pilot=identity,
        scenes=release.SCENES,
        only_class=3,
        policies={"loose": ["and", 0.95, 0.95]},
        threshold_offset=1.0,
        adapter_retrained=False,
        trigger_reads_gt=False,
        min_edge_hem_f1_gain=0.02,
        edge_ap75_must_improve=True,
        edge_whole_iou_and_ordinary_ap75_must_not_decrease=True,
        evidence={str(checkpoint): adapter_sha},
    )
    atomic_json(stage / "protocol.json", protocol)
    edge = dict(hem_boundary_f1=0.65, whole_mask_iou=0.24, image_dress_ap75=0.0)
    ordinary = dict(hem_boundary_f1=0.0, whole_mask_iou=0.0, image_dress_ap75=0.0)
    gate = dict(
        passed=False,
        checks={
            "edge_hem_f1_gain": False,
            "edge_ap75_gain": False,
            "edge_whole_iou_maintained": True,
            "ordinary_ap75_maintained": True,
        },
        delta_pp={"edge": edge, "ordinary": ordinary},
    )
    groups = {
        name: dict(
            native={key: 0.8 for key in group},
            conditional={key: (0.8 + gain / 100) for key, gain in group.items()},
        )
        for name, group in gate["delta_pp"].items()
    }
    pilot = dict(
        images=32,
        groups=release.SCENES,
        arms={"loose": dict(conditional_gate=gate, groups=groups)},
        prior_pilot_reproduced=True,
        captured_receipt_digest=capture["receipts_sha256"],
        capture_summary_sha256=sha256_file(capture_folder / "summary.json"),
    )
    atomic_json(stage / "evaluation" / "pilot.json", pilot)
    atomic_json(
        stage / "decision.json",
        dict(
            winner=None,
            eligible=[],
            evidence={
                name: sha256_file(stage / name)
                for name in ("protocol.json", "evaluation/pilot.json")
            },
        ),
    )
    (stage / "report.md").write_text("Pilot completed. Automatic gate was missed.")
    result = dict(
        stage=4,
        status="completed_paired_pilot_gate_failed",
        adoption="experiment_only",
        images=32,
        loose=gate,
        selection=capture["selected"],
        evidence_sha256={
            name: sha256_file(stage / file)
            for name, file in {
                "protocol": "protocol.json",
                "pilot": "evaluation/pilot.json",
                "decision": "decision.json",
                "capture": "fresh/pilot/summary.json",
                "report": "report.md",
            }.items()
        },
    )
    atomic_json(stage / "result.json", result)
    return SimpleNamespace(
        guard=guard,
        study=study,
        selection=selection,
        stage=stage,
        marker=tmp_path / "conditional.json",
        adapter=checkpoint,
        result=result,
        protocol=protocol,
        pilot=pilot,
        capture=capture,
    )


def test_publish_binds_pilot_and_explicit_approval_without_changing_parent(evidence):
    guard_content = evidence.guard.read_bytes()
    with pytest.raises(ValueError, match="explicit user acceptance"):
        release.publish_conditional_release(evidence.marker)
    assert not evidence.marker.exists()
    with pytest.raises(ValueError, match="historical containment"):
        release.publish_conditional_release(
            evidence.guard, explicit_user_acceptance=True
        )
    created = release.publish_conditional_release(
        evidence.marker, explicit_user_acceptance=True
    )
    loaded, study, selection = release.load_conditional_release(evidence.marker)
    assert loaded == created
    assert study is evidence.study and selection is evidence.selection
    assert evidence.guard.read_bytes() == guard_content
    assert (
        loaded["policy"]["quality_cutoff"]
        == loaded["policy"]["stability_cutoff"]
        == 0.95
    )
    assert loaded["adoption"]["basis"] == "explicit_user_acceptance"
    assert not loaded["adoption"]["automatic_gate_passed"]
    assert loaded["adoption"]["observed_delta_pp"]["edge"]["hem_boundary_f1"] == 0.65


def test_load_rejects_policy_or_adapter_tampering(evidence):
    created = release.publish_conditional_release(
        evidence.marker, explicit_user_acceptance=True
    )
    altered = dict(created, policy=dict(created["policy"], quality_cutoff=0.85))
    atomic_json(evidence.marker, altered)
    with pytest.raises(ValueError, match="frozen evidence has changed"):
        release.load_conditional_release(evidence.marker)
    atomic_json(evidence.marker, created)
    evidence.adapter.write_bytes(b"different checkpoint")
    with pytest.raises(ValueError, match="adapter or frozen model"):
        release.load_conditional_release(evidence.marker)


def test_explicit_adoption_requires_positive_measured_pilot_gains(evidence):
    gate = evidence.pilot["arms"]["loose"]["conditional_gate"]
    gate["delta_pp"]["edge"]["hem_boundary_f1"] = 0.0
    with pytest.raises(ValueError, match="recorded shortfalls"):
        release._adoption(
            evidence.result, evidence.protocol, evidence.pilot, evidence.capture
        )
