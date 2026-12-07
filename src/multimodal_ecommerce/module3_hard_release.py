"""Release marker for the explicitly adopted hard-negative dress verifier."""

from pathlib import Path

from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.module3_conditional_release import CURRENT_CONDITIONAL
from multimodal_ecommerce.segmentation import sha256_file

CURRENT_HARD = Path("configs/module3_selected_hard_verifier.json")
HARD_KIND = "module3_hard_verifier"
ROOT = Path("artifacts/module3_dress_hard_verifier_v1")


def release_entry():
    protocol_path = ROOT / "followup_protocol.json"
    protocol = read(protocol_path)
    decision_path = ROOT / "decision.json"
    capture_path = ROOT / "capture_protocol.json"
    checkpoint = ROOT / protocol["checkpoint"]
    rule = {"head": "weighted_hard", "policy": {"add": 0.50, "veto": None}}
    if (protocol["arm"] != "weighted_hard_append" or protocol["rule"] != rule
            or protocol["checkpoint_sha256"] != sha256_file(checkpoint)
            or protocol["original_decision_sha256"] != sha256_file(decision_path)
            or read(decision_path)["winner"] is not None
            or protocol["capture_identity"] != digest(read(capture_path))
            or read(capture_path)["release_sha256"] != sha256_file(CURRENT_CONDITIONAL)):
        raise ValueError("Hard-verifier release differs from the frozen experiment")

    evidence = [CURRENT_CONDITIONAL, protocol_path, decision_path, capture_path, checkpoint]
    metrics = {}
    for role, count in (("formal", 5000), ("confirmation", 1000)):
        path = ROOT / f"followup_{role}_evaluation.json"
        capture = ROOT / f"{role}.json"
        result = read(path)
        if (result["rule"] != rule or result["arm"] != protocol["arm"]
                or result["images"] != count or read(capture)["images"] != count
                or result["capture_sha256"] != sha256_file(capture)
                or result["followup_protocol_sha256"] != sha256_file(protocol_path)
                or {key for key, passed in result["checks"].items() if not passed} != {"supplement_precision"}
                or not all(value > 0 for value in result["delta_pp"].values())):
            raise ValueError("Hard-verifier adoption evidence differs from the paired results")
        evidence.extend((path, capture))
        metrics[role] = dict(images=count, dress_delta_pp=result["delta_pp"],
                             supplement_precision=result["precision"], correct_added=result["added_correct"],
                             unmatched_added=result["added"] - result["added_correct"])

    return dict(schema_version=1, kind=HARD_KIND, selected_candidate=protocol["arm"],
                baseline_release=str(CURRENT_CONDITIONAL), checkpoint=str(checkpoint), rule=rule,
                adoption=dict(basis="explicit_user_acceptance", automatic_gate_passed=False,
                              failed_checks=["supplement_precision"], minimum_precision=0.80, paired_results=metrics),
                evidence={str(p): sha256_file(p) for p in evidence})


def load_hard_release(path=CURRENT_HARD):
    saved = read(path)
    if saved != release_entry():
        raise ValueError("Hard-verifier release or its frozen evidence has changed")
    return saved
