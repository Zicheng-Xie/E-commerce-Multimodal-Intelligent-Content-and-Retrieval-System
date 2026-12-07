"""Bind the explicitly accepted dress adapter to its sealed pilot and parent."""

from math import isclose, isfinite
from pathlib import Path

from multimodal_ecommerce.dress_conditional_lora import LOGIT_OFFSET, LOOSE_CUTOFFS
from multimodal_ecommerce.dress_guard_release import CURRENT_GUARD, load_guard_release
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.segmentation import sha256_file

CURRENT_CONDITIONAL = Path("configs/module3_selected_conditional_lora.json")
CONDITIONAL_KIND = "module3_conditional_lora"
STAGE4 = Path("artifacts/module3_dress_conditional_lora_v1")
EDGE_PILOT = Path("artifacts/module3_dress_guard_edges_v1")
SCENES = {"edge": 16, "ordinary": 16}
EXPECTED_GUARD = {"contain": True, "whole": False, "prompt": None, "edge": False}
FAILED_CHECKS = ("edge_hem_f1_gain", "edge_ap75_gain")


def _verify_hashes(evidence):
    for path, checksum in evidence.items():
        if not Path(path).is_file() or sha256_file(Path(path)) != checksum:
            raise ValueError("Conditional LoRA evidence changed: " + path)


def _adoption(result, protocol, pilot, capture):
    arm = pilot["arms"]["loose"]
    gate = arm["conditional_gate"]
    observed = gate["delta_pp"]
    edge = observed["edge"]
    ordinary = observed["ordinary"]
    failed_checks = {k for k, passed in gate["checks"].items() if not passed}
    if (
        result.get("stage") != 4
        or result["status"] != "completed_paired_pilot_gate_failed"
        or result["adoption"] != "experiment_only"
        or result["images"] != 32
        or pilot["groups"] != SCENES
        or pilot["images"] != 32
        or pilot["prior_pilot_reproduced"] is not True
        or result["loose"] != gate
        or gate["passed"] is not False
        or failed_checks != set(FAILED_CHECKS)
        or result["selection"] != capture["selected"]
        or result["selection"]["loose"] <= 0
        or capture["original_payload_parity"] is not True
        or capture["inference_gt_used"] is not False
        or capture["subset_parity_mismatched_images"]["loose"] != 0
        or capture["adapter_training_updates"] != 0
        or capture["images"] != 32
        or not all(isfinite(x) for x in edge.values())
        or not 0 < edge["hem_boundary_f1"] < 100 * protocol["min_edge_hem_f1_gain"]
        or edge["whole_mask_iou"] <= 0
        or edge["image_dress_ap75"] != 0
        or ordinary["image_dress_ap75"] != 0
    ):
        raise ValueError(
            "Explicit adoption requires the sealed loose-policy pilot and its recorded shortfalls"
        )
    for name, delta in observed.items():
        for metric in ("hem_boundary_f1", "whole_mask_iou", "image_dress_ap75"):
            group = arm["groups"][name]
            measured = 100 * (group["conditional"][metric] - group["native"][metric])
            if not isclose(delta[metric], measured, rel_tol=0, abs_tol=1e-10):
                raise ValueError(
                    "Conditional LoRA pilot deltas disagree with paired measurements"
                )
    return dict(
        basis="explicit_user_acceptance",
        automatic_gate_passed=False,
        prior_adapter_pilot_status="pilot_gate_failed",
        failed_checks=list(FAILED_CHECKS),
        pilot_images=32,
        pilot_groups=dict(SCENES),
        triggered_instances=result["selection"]["loose"],
        required_edge_hem_f1_gain_pp=100 * protocol["min_edge_hem_f1_gain"],
        observed_delta_pp=observed,
    )


def _entry():
    parent, study, selection = load_guard_release(CURRENT_GUARD)
    parent_sha = sha256_file(CURRENT_GUARD)
    if (
        parent["selected_candidate"] != "containment"
        or selection["selected"] != EXPECTED_GUARD
    ):
        raise ValueError(
            "Conditional LoRA requires the original containment-only parent"
        )

    paths = dict(
        protocol=STAGE4 / "protocol.json",
        pilot=STAGE4 / "evaluation" / "pilot.json",
        decision=STAGE4 / "decision.json",
        capture=STAGE4 / "fresh" / "pilot" / "summary.json",
        report=STAGE4 / "report.md",
    )
    result_path = STAGE4 / "result.json"
    receipt_protocol_path = paths["capture"].with_name("protocol.json")
    adapter_path = EDGE_PILOT / "decoder_lora_rank4.pt"
    adapter_result_path = EDGE_PILOT / "result.json"
    adapter_manifest_path = EDGE_PILOT / "pilot_manifest.json"
    result = read(result_path)
    stage_hashes = {key: sha256_file(path) for key, path in paths.items()}
    if stage_hashes != result["evidence_sha256"]:
        raise ValueError("Conditional LoRA result evidence changed")
    protocol, pilot, decision, capture = [
        read(paths[key]) for key in ("protocol", "pilot", "decision", "capture")
    ]
    receipt_protocol = read(receipt_protocol_path)
    adapter_result = read(adapter_result_path)
    adapter_manifest = read(adapter_manifest_path)
    adapter_sha = sha256_file(adapter_path)
    adapter_identity = digest(adapter_manifest)
    if (
        protocol["stage"] != 4
        or protocol["policies"]["loose"] != ["and", *LOOSE_CUTOFFS]
        or protocol["scenes"] != SCENES
        or protocol["prior_pilot"] != adapter_identity
        or protocol["only_class"] != 3
        or protocol["threshold_offset"] != LOGIT_OFFSET
        or protocol["adapter_retrained"] is not False
        or protocol["trigger_reads_gt"] is not False
        or protocol["min_edge_hem_f1_gain"] != 0.02
        or protocol["edge_ap75_must_improve"] is not True
        or protocol["edge_whole_iou_and_ordinary_ap75_must_not_decrease"] is not True
        or decision["winner"] is not None
        or decision["eligible"]
        or decision["evidence"]
        != {
            "protocol.json": stage_hashes["protocol"],
            "evaluation/pilot.json": stage_hashes["pilot"],
        }
        or pilot["capture_summary_sha256"] != stage_hashes["capture"]
        or pilot["captured_receipt_digest"] != capture["receipts_sha256"]
    ):
        raise ValueError(
            "Conditional LoRA pilot protocol or decision differs from the sealed policy"
        )
    if (
        receipt_protocol["evidence"].get(str(CURRENT_GUARD)) != parent_sha
        or receipt_protocol["upstream_identity"] != digest(study.upstream)
        or receipt_protocol["batch_size"] != study.base_config["box_batch_size"]
        or receipt_protocol["device"] != study.base_config["device"]
        or receipt_protocol["encoder_mode"] != "shared_native_hq_only"
        or receipt_protocol["annotation_free_inference"] is not True
        or receipt_protocol["loose_cutoffs"] != list(LOOSE_CUTOFFS)
        or receipt_protocol["logit_offset"] != LOGIT_OFFSET
        or receipt_protocol["adapter_sha256"] != adapter_sha
        or receipt_protocol["historical_adapter_status"] != adapter_result["status"]
        or adapter_result["status"] != "pilot_gate_failed"
        or adapter_result["identity"] != adapter_identity
        or adapter_result["adapter_sha256"] != adapter_sha
        or adapter_manifest["rank"] != 4
    ):
        raise ValueError(
            "Conditional LoRA adapter or frozen model configuration differs from the pilot"
        )
    _verify_hashes(protocol["evidence"])
    _verify_hashes(receipt_protocol["evidence"])
    evidence_paths = [
        result_path,
        *paths.values(),
        receipt_protocol_path,
        adapter_result_path,
        adapter_manifest_path,
        adapter_path,
        study.config_path,
    ]
    entry = dict(
        schema_version=1,
        kind=CONDITIONAL_KIND,
        selected_candidate="loose",
        baseline_release=str(CURRENT_GUARD),
        baseline_release_sha256=parent_sha,
        parent_inference_identity=digest(study.upstream),
        parent_config_identity=digest(study.config),
        native_config_identity=digest(study.base_config),
        model_bundles_identity=digest(study.upstream["models"]),
        policy=dict(
            name="loose",
            mode="and",
            quality_cutoff=LOOSE_CUTOFFS[0],
            stability_cutoff=LOOSE_CUTOFFS[1],
            logit_offset=LOGIT_OFFSET,
            target_label=3,
        ),
        adapter=dict(
            path=str(adapter_path),
            sha256=adapter_sha,
            identity=adapter_identity,
            rank=4,
        ),
        adoption=_adoption(result, protocol, pilot, capture),
        evidence={str(path): sha256_file(path) for path in evidence_paths},
    )
    return entry, study, selection


def publish_conditional_release(
    path=CURRENT_CONDITIONAL, *, explicit_user_acceptance=False
):
    """Write a new default or staging marker only under explicit user acceptance."""
    if explicit_user_acceptance is not True:
        raise ValueError(
            "Publishing the pilot-gate-failed policy requires explicit user acceptance"
        )
    path = Path(path)
    if path.resolve() == CURRENT_GUARD.resolve():
        raise ValueError("The historical containment release cannot be replaced")
    entry, _, _ = _entry()
    if path.exists():
        if read(path) != entry:
            raise ValueError(
                "An existing conditional release marker differs from the sealed entry"
            )
    else:
        atomic_json(path, entry)
    return entry


def load_conditional_release(path=CURRENT_CONDITIONAL):
    """Verify a conditional release marker before constructing its runtime."""
    saved = read(path)
    if saved.get("kind") != CONDITIONAL_KIND or saved.get("schema_version") != 1:
        raise ValueError("Invalid conditional LoRA release")
    actual, study, selection = _entry()
    if saved != actual:
        raise ValueError("Conditional LoRA release or its frozen evidence has changed")
    return actual, study, selection
