"""Verify the frozen supplemental tier policy and its evaluation evidence."""

from pathlib import Path

from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.dress_supplement_tiers import validate_policy
from multimodal_ecommerce.module3_hard_release import CURRENT_HARD, load_hard_release
from multimodal_ecommerce.segmentation import sha256_file

CURRENT_TIERS = Path("configs/module3_selected_supplement_tiers.json")
TIERS_KIND = "module3_supplement_tiers"


def load_tier_release(path=CURRENT_TIERS):
    release = read(path)
    if (
        release.get("schema_version") != 1
        or release.get("kind") != TIERS_KIND
        or not release.get("selected_candidate")
        or not isinstance(release.get("adoption"), dict)
        or not isinstance(release.get("policy"), dict)
    ):
        raise ValueError("Invalid supplemental tier release")
    validate_policy(release["policy"])

    baseline = Path(release.get("baseline_release", ""))
    selection = Path(release.get("selection_evidence", ""))
    evidence = release.get("evidence")
    if (
        baseline.resolve() != CURRENT_HARD.resolve()
        or not isinstance(evidence, dict)
        or str(baseline) not in evidence
        or str(selection) not in evidence
    ):
        raise ValueError(
            "Supplemental tier release must bind the hard verifier baseline and selection"
        )
    for filename, expected_hash in evidence.items():
        artifact = Path(filename)
        if not artifact.is_file() or sha256_file(artifact) != expected_hash:
            raise ValueError(f"Supplemental tier release evidence changed: {artifact}")

    decision = read(selection)
    if release["policy"] != decision.get("selected_policy") or release[
        "selected_candidate"
    ] != decision.get("diagnostic"):
        raise ValueError("Supplemental tier release differs from its frozen selection")
    load_hard_release(baseline)
    return release
