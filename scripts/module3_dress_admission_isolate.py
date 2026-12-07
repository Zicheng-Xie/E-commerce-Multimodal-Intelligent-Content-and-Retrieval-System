"""Freeze disjoint official validation images for the Stage 2 confirmation."""

import argparse
import hashlib
import json
from pathlib import Path

from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_rank_capture import (
    OFFICIAL_VALIDATION, ROOT as RANK_ROOT, _historical_paths, _write_rows,
)
from multimodal_ecommerce.grounded_segmentation import iter_rows
from multimodal_ecommerce.segmentation import sha256_file


ROOT = Path("artifacts/module3_dress_admission_v1")
COUNT = 1000
SEED = "module3_dress_admission_v1_confirmation"


def _historical_rows(path):
    if path.suffix == ".jsonl":
        yield from iter_rows(path)
        return
    records = read(path)
    if isinstance(records, dict):
        records = records.get("cases", records)
        for split in ("train", "validation", "development", "ordinary"):
            yield from records.get(split, [])
    else:
        yield from records


def _exclusions(root):
    rank_manifest = RANK_ROOT / "subsets" / "manifest.json"
    rank = read(rank_manifest)
    frozen = dict(rank["historical_manifests"])
    frozen.update({str(RANK_ROOT / "subsets" / f"{role}.jsonl"): value["sha256"]
                   for role, value in rank["subsets"].items()})
    if set(rank["subsets"]) != {"calibration", "confirmation"} or any(
        record["images"] != COUNT for record in rank["subsets"].values()
    ):
        raise ValueError("Stage 1 does not have both frozen 1000-image manifests")
    paths = {Path(name) for name in frozen} | set(_historical_paths(root))
    for name in ("subsets.json", "diagnostic_subsets.json", "overfit_subset.json", "pilot_manifest.json"):
        paths.update(Path("artifacts").glob(f"module3*/**/{name}"))
    paths = {path for path in paths if not path.resolve().is_relative_to(root.resolve())}
    sources = {str(rank_manifest): sha256_file(rank_manifest)}
    ids, checksums = set(), set()
    for path in sorted(paths):
        checksum = sha256_file(path)
        if str(path) in frozen and frozen[str(path)] != checksum:
            raise ValueError(f"Stage 1 exclusion source changed: {path}")
        sources[str(path)] = checksum
        for row in _historical_rows(path):
            if row.get("image_id"):
                ids.add(row["image_id"])
            if row.get("image_sha256"):
                checksums.add(row["image_sha256"])

    demos = {*Path("data").glob("stage2_fashion*/samples.jsonl"),
             Path("data/samples/samples.jsonl"), Path("data/mentor_fashion_1000_v1/samples.jsonl")}
    demo_assets = {}
    for path in sorted(demos):
        sources[str(path)] = sha256_file(path)
        for row in iter_rows(path):
            if row.get("dataset") != "deepfashion":
                continue
            ids.add(f"{row['split']}/{row['source_id']}")
            asset = path.parent / row["image_path"]
            checksum = sha256_file(asset)
            checksums.add(checksum)
            demo_assets[str(asset)] = checksum
    return ids, checksums, sources, demo_assets


def prepare_confirmation(root=ROOT):
    """Select by image identity/hash only, before any Stage 2 model selection."""
    root = Path(root)
    directory = root / "subsets"
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / "confirmation_manifest.json"
    manifest = directory / "confirmation.jsonl"
    official_hash = sha256_file(OFFICIAL_VALIDATION)
    if marker.is_file():
        fixed = read(marker)
        if (fixed["official_validation_sha256"] != official_hash or fixed["seed"] != SEED
                or fixed["images"] != COUNT or fixed["manifest_sha256"] != sha256_file(manifest)):
            raise ValueError("Stage 2 confirmation manifest changed")
        return fixed

    excluded_ids, excluded_hashes, sources, demo_assets = _exclusions(root)
    official = [row for row in iter_rows(OFFICIAL_VALIDATION) if
                row["split"] == "validation" and row.get("eligible")]
    # Also exclude identical image bytes under another ID in the official release.
    excluded_hashes.update(row["image_sha256"] for row in official if row["image_id"] in excluded_ids)

    def order(row):
        identifier = row["image_id"]
        return hashlib.sha256(f"{SEED}:{identifier}".encode()).hexdigest(), identifier

    eligible = [row for row in official if row["image_id"] not in excluded_ids
                and row["image_sha256"] not in excluded_hashes]
    selected, seen_ids, seen_hashes = [], set(), set()
    for row in sorted(eligible, key=order):
        identifier, checksum = row["image_id"], row["image_sha256"]
        if identifier in seen_ids or checksum in seen_hashes:
            continue
        selected.append(row)
        seen_ids.add(identifier)
        seen_hashes.add(checksum)
        if len(selected) == COUNT:
            break
    if len(selected) != COUNT:
        raise ValueError("Insufficient unexposed official validation images")
    if manifest.exists() and list(iter_rows(manifest)) != selected:
        raise ValueError("Existing confirmation cohort differs from the deterministic selection")
    if not manifest.exists():
        _write_rows(manifest, selected)
    fixed = dict(
        seed=SEED, official_validation_sha256=official_hash, manifest_sha256=sha256_file(manifest),
        images=len(selected), eligible_before_dedup=len(eligible), excluded_ids=len(excluded_ids),
        excluded_image_hashes=len(excluded_hashes), exposure_manifest_sha256=sources,
        demo_image_sha256=demo_assets, source_script_sha256=sha256_file(Path(__file__)),
        selection_uses_annotations=False,
    )
    atomic_json(marker, fixed)
    return fixed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    metadata = prepare_confirmation(parser.parse_args().output)
    summary = {name: value for name, value in metadata.items() if not isinstance(value, dict)}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
