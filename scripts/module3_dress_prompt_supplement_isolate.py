"""Freeze a new Stage 3 confirmation cohort by official image ID and SHA-256."""

import argparse
import hashlib
import json
from pathlib import Path

from module3_dress_admission_isolate import ROOT as ADMISSION_ROOT, _exclusions
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_rank_capture import OFFICIAL_VALIDATION, _write_rows
from multimodal_ecommerce.grounded_segmentation import iter_rows
from multimodal_ecommerce.segmentation import sha256_file


ROOT = Path("artifacts/module3_dress_prompt_supplement_v1")
COUNT = 1000
SEED = "module3_dress_prompt_supplement_v1_confirmation"


def _confirmed_stage2_inputs():
    directory = ADMISSION_ROOT / "subsets"
    path = directory / "confirmation.jsonl"
    marker = directory / "confirmation_manifest.json"
    frozen = read(marker)
    source = sha256_file(path)
    if frozen["manifest_sha256"] != source or frozen["images"] != 1000:
        raise ValueError("The sealed Stage 2 confirmation cohort changed")
    return {str(path): source, str(marker): sha256_file(marker)}


def prepare_confirmation(root=ROOT):
    """Select official validation images using stable hashes and known exposure."""
    root = Path(root)
    directory = root / "subsets"
    manifest = directory / "confirmation.jsonl"
    marker = directory / "confirmation_manifest.json"
    official_hash = sha256_file(OFFICIAL_VALIDATION)
    stage2 = _confirmed_stage2_inputs()
    if marker.is_file():
        frozen = read(marker)
        if (frozen["seed"] != SEED or frozen["images"] != COUNT
                or frozen["official_validation_sha256"] != official_hash
                or frozen["manifest_sha256"] != sha256_file(manifest)
                or frozen["stage2_confirmation_sha256"] != stage2):
            raise ValueError("Stage 3 confirmation identity changed")
        return frozen

    excluded_ids, excluded_hashes, sources, demo_assets = _exclusions(root)
    # Verify the required previous confirmation is present in the exposure
    # registry even if the previous artifact layout is refactored.
    for name, sha in stage2.items():
        sources[name] = sha
        if name.endswith(".jsonl"):
            for row in iter_rows(Path(name)):
                excluded_ids.add(row["image_id"])
                excluded_hashes.add(row["image_sha256"])
    official = [row for row in iter_rows(OFFICIAL_VALIDATION)
                if row["split"] == "validation" and row.get("eligible")]
    excluded_hashes.update(row["image_sha256"] for row in official if row["image_id"] in excluded_ids)
    eligible = [row for row in official if row["image_id"] not in excluded_ids
                and row["image_sha256"] not in excluded_hashes]

    def order(row):
        image = row["image_id"]
        return hashlib.sha256(f"{SEED}:{image}".encode()).hexdigest(), image

    selected, used_ids, used_hashes = [], set(), set()
    for row in sorted(eligible, key=order):
        image, sha = row["image_id"], row["image_sha256"]
        if image in used_ids or sha in used_hashes:
            continue
        selected.append(row)
        used_ids.add(image)
        used_hashes.add(sha)
        if len(selected) == COUNT:
            break
    if len(selected) != COUNT:
        raise ValueError("Insufficient untouched official validation images for Stage 3")
    directory.mkdir(parents=True, exist_ok=True)
    if manifest.exists() and list(iter_rows(manifest)) != selected:
        raise ValueError("Unsealed Stage 3 cohort differs from deterministic selection")
    if not manifest.exists():
        _write_rows(manifest, selected)
    frozen = dict(
        seed=SEED, images=len(selected), manifest_sha256=sha256_file(manifest),
        official_validation_sha256=official_hash, eligible_before_dedup=len(eligible),
        excluded_ids=len(excluded_ids), excluded_image_hashes=len(excluded_hashes),
        exposure_manifest_sha256=sources, demo_image_sha256=demo_assets,
        stage2_confirmation_sha256=stage2, source_script_sha256=sha256_file(Path(__file__)),
        selection_uses_annotations=False,
    )
    atomic_json(marker, frozen)
    return frozen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    receipt = prepare_confirmation(parser.parse_args().output)
    print(json.dumps({k: v for k, v in receipt.items() if not isinstance(v, dict)},
                     ensure_ascii=False, indent=2))
