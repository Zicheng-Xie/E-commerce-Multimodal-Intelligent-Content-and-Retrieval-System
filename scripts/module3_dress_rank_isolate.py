"""Audit the ranking confirmation list against pre-Grounded and Stage 2 samples."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_rank_capture import (
    COUNT, OFFICIAL_VALIDATION, ROOT, SEED, _write_rows, prepare_manifests,
)
from multimodal_ecommerce.grounded_segmentation import LEAF_TO_TOP, iter_rows
from multimodal_ecommerce.segmentation import sha256_file


def isolate_confirmation(root):
    subsets = root / "subsets"
    if (root / "fresh" / "confirmation" / "protocol.json").exists():
        raise ValueError("Confirmation is already running or sealed")
    metadata = prepare_manifests(root)
    calibration = list(iter_rows(subsets / "calibration.jsonl"))
    frozen = set(metadata["historical_manifests"])
    pre_grounded = sorted(Path("artifacts").glob("module3*/**/subsets.json"))
    stage2 = sorted(Path("data").glob("stage2_fashion*/samples.jsonl"))
    excluded_ids = {r["image_id"] for r in calibration}
    excluded_hashes = {r["image_sha256"] for r in calibration}
    for name in frozen:
        path = Path(name)
        if sha256_file(path) != metadata["historical_manifests"][name]:
            raise ValueError(f"Historical manifest changed: {path}")
        for row in iter_rows(path):
            excluded_ids.add(row["image_id"])
            excluded_hashes.add(row["image_sha256"])
    for path in pre_grounded:
        for row in read(path)["validation"]:
            excluded_ids.add(row["image_id"])
            excluded_hashes.add(row["image_sha256"])
    for path in stage2:
        for row in iter_rows(path):
            if row["dataset"] == "deepfashion" and row["split"] == "validation":
                excluded_ids.add(f"validation/{row['source_id']}")

    def sample_key(row):
        image_id = row["image_id"]
        return hashlib.sha256(f"{SEED}:{image_id}".encode()).hexdigest(), image_id

    eligible = sorted((
        row for row in iter_rows(OFFICIAL_VALIDATION)
        if row["split"] == "validation" and row["eligible"]
        and row["image_id"] not in excluded_ids and row["image_sha256"] not in excluded_hashes
    ), key=sample_key)
    selected = []
    for row in eligible:
        if row["image_id"] in excluded_ids or row["image_sha256"] in excluded_hashes:
            continue
        selected.append(row)
        excluded_ids.add(row["image_id"])
        excluded_hashes.add(row["image_sha256"])
        if len(selected) == COUNT:
            break
    if len(selected) != COUNT:
        raise ValueError("Insufficient independent confirmation images")

    path = subsets / "confirmation.jsonl"
    old_ids = {r["image_id"] for r in iter_rows(path)}
    new_ids = {r["image_id"] for r in selected}
    audit = subsets / "independence_audit.json"
    additional_sources = {str(p): sha256_file(p) for p in pre_grounded + stage2}
    if audit.exists():
        prior = read(audit)
        if prior["additional_sources"] != additional_sources or old_ids != new_ids:
            raise ValueError("Previously audited independent confirmation manifest changed")
        return prior
    pending = subsets / "confirmation.audited.pending"
    _write_rows(pending, selected)
    old_sha, new_sha = sha256_file(path), sha256_file(pending)
    metadata["subsets"]["confirmation"]["sha256"] = new_sha
    audit_value = dict(
        reason="Exclude earlier Mask R-CNN development and Stage 2 presentation samples",
        additional_sources=additional_sources, seed=SEED,
        calibration_sha256=metadata["subsets"]["calibration"]["sha256"],
        confirmation_before_sha256=old_sha, confirmation_sha256=new_sha,
        removed=sorted(old_ids-new_ids), added=sorted(new_ids-old_ids),
        images=len(selected),
        ground_truth_coverage=dict(Counter(
            LEAF_TO_TOP[o["category_id"]] for row in selected for o in row["objects"]
        )),
    )
    pending.replace(path)
    atomic_json(subsets / "manifest.json", metadata)
    atomic_json(audit, audit_value)
    return audit_value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    arguments = parser.parse_args()
    print(json.dumps(isolate_confirmation(arguments.root), ensure_ascii=False, indent=2))
