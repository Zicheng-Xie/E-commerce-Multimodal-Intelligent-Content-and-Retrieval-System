"""Freeze fresh validation subsets and capture the adopted guard's ranking inputs."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from multimodal_ecommerce.dress_guard_release import CURRENT_GUARD, load_guard_release
from multimodal_ecommerce.dress_guard_study import GuardFreshInference
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_protected_output import assert_protected_output
from multimodal_ecommerce.grounded_segmentation import digest, iter_rows, load_prediction, save_prediction
from multimodal_ecommerce.segmentation import sha256_file


ROOT = Path("artifacts/module3_dress_rank_v1")
OFFICIAL_VALIDATION = Path("data/module3_segmentation_official_v2/validation.jsonl")
ROLES = ("calibration", "confirmation")
COUNT = 1000
SEED = "module3_dress_rank_v1_fresh_20261201"
EXPECTED_RECIPE = {"contain": True, "whole": False, "prompt": None, "edge": False}


def _historical_paths(root):
    """Discover the small, previously used Module 3 data manifests."""
    candidate_files = set(Path("data/module3_grounded_official_v1").glob("*.jsonl"))
    for study in Path("artifacts").glob("module3*"):
        if study.resolve() == root.resolve():
            continue
        candidate_files.update(study.glob("subsets/*.jsonl"))
        candidate_files.update(study.glob("formal.jsonl"))
    return sorted(candidate_files)


def _write_rows(path, rows):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        temp = Path(f.name)
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def prepare_manifests(root=ROOT):
    """Sample by image ID hash, with the source and exclusion hashes recorded."""
    folder = Path(root) / "subsets"
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "manifest.json"
    if marker.is_file():
        metadata = read(marker)
        if (metadata["official_sha256"] != sha256_file(OFFICIAL_VALIDATION)
                or metadata["seed"] != SEED
                or set(metadata["subsets"]) != set(ROLES)):
            raise ValueError("Official validation split or rank manifest changed")
        for role in ROLES:
            entry = metadata["subsets"][role]
            if entry["images"] != COUNT or entry["sha256"] != sha256_file(folder / f"{role}.jsonl"):
                raise ValueError(f"The sealed {role} manifest changed")
        return metadata

    historical = _historical_paths(Path(root))
    excluded_ids, excluded_hashes = set(), set()
    for path in historical:
        for row in iter_rows(path):
            identifier = row.get("image_id")
            if isinstance(identifier, str):
                excluded_ids.add(identifier)
            checksum = row.get("image_sha256")
            if checksum:
                excluded_hashes.add(checksum)

    def sample_key(row):
        value = row["image_id"]
        return hashlib.sha256(f"{SEED}:{value}".encode()).hexdigest(), value

    eligible = [
        row for row in iter_rows(OFFICIAL_VALIDATION)
        if row.get("eligible") and row["split"] == "validation"
        and row["image_id"] not in excluded_ids and row["image_sha256"] not in excluded_hashes
    ]
    rows, used = [], set(excluded_hashes)
    seen = set(excluded_ids)
    for row in sorted(eligible, key=sample_key):
        if row["image_sha256"] in used or row["image_id"] in seen:
            continue
        rows.append(row)
        used.add(row["image_sha256"])
        seen.add(row["image_id"])
        if len(rows) == len(ROLES) * COUNT:
            break
    if len(rows) != len(ROLES) * COUNT:
        raise ValueError("Insufficient unseen validation images for the rank experiment")
    subsets = {}
    for index, role in enumerate(ROLES):
        selected = rows[index*COUNT:(index+1)*COUNT]
        path = folder / f"{role}.jsonl"
        _write_rows(path, selected)
        subsets[role] = dict(images=len(selected), sha256=sha256_file(path))
    metadata = dict(
        seed=SEED, official_sha256=sha256_file(OFFICIAL_VALIDATION),
        historical_manifests={str(p): sha256_file(p) for p in historical},
        excluded_ids=len(excluded_ids), excluded_image_hashes=len(excluded_hashes),
        eligible_after_history=len(eligible), subsets=subsets,
    )
    atomic_json(marker, metadata)
    return metadata


def retained_probabilities(candidate, local_ids, probabilities):
    """Align the two probabilities to final supplement indices by ancestry."""
    links = np.asarray(candidate["linked_baseline_indices"])[candidate["is_supplement"]]
    lookup = {int(idx): i for i, idx in enumerate(local_ids)}
    if any(int(idx) not in lookup for idx in links):
        raise ValueError("A retained supplement lacks its original dual probabilities")
    return probabilities[[lookup[int(idx)] for idx in links]]


class RankCaptureInference(GuardFreshInference):
    """Collect pre-threshold verifier probabilities without changing any prediction."""

    def __init__(self, study, selection):
        if selection.get("selected") != EXPECTED_RECIPE:
            raise ValueError("The adopted recipe is no longer the rank experiment baseline")
        super().__init__(study, selection)
        self.thresholds = np.asarray(
            [self.fusion_model.threshold, self.fg_model.threshold], dtype=np.float64,
        )
        if not np.all((0 < self.thresholds) & (self.thresholds < 1)):
            raise ValueError("Invalid frozen verifier thresholds")
        self.local_ids, self.probabilities = None, None

    def _capture(self, base, raw, geometry, ids, openclip, fg, *args):
        self.local_ids = ids
        self.probabilities = np.empty((0, 2), dtype=np.float64)
        if len(ids):
            fused = np.concatenate((geometry[ids], openclip), axis=1)
            self.probabilities = np.stack(
                (self.fusion_model.predict_proba(fused), self.fg_model.predict_proba(fg)), axis=1,
            )
        return super()._capture(base, raw, geometry, ids, openclip, fg, *args)

    def __call__(self, image_path):
        base, _, current, receipt = super().__call__(image_path)
        assert_protected_output(base, current)
        probs = retained_probabilities(current, self.local_ids, self.probabilities)
        current = dict(current, verifier_probabilities=probs, verifier_thresholds=self.thresholds)
        self.local_ids, self.probabilities = None, None
        return current, receipt


def capture_protocol(root, split, workers=3):
    if split not in ROLES:
        raise ValueError(f"Unknown rank split {split}")
    root = Path(root)
    release, study, selection = load_guard_release()
    if release["selected_candidate"] != "containment" or selection["selected"] != EXPECTED_RECIPE:
        raise ValueError("The adopted recipe is no longer the rank experiment baseline")
    manifest = prepare_manifests(root)["subsets"][split]
    return dict(
        role=split, images=manifest["images"], data_sha256=manifest["sha256"], workers=workers,
        release_sha256=sha256_file(CURRENT_GUARD), module_sha256=sha256_file(Path(__file__)),
        guard_protocol=selection["identity"],
    ), study, selection


def _paths(root, split, row):
    directory = Path(root) / "fresh" / split
    name = row["image_id"].replace("/", "_")
    return directory / f"{name}.npz", directory / f"{name}.json"


def capture_receipt(root, split, row, identity=None):
    path, receipt_path = _paths(root, split, row)
    if not receipt_path.is_file():
        return None
    receipt = read(receipt_path)
    if identity is None:
        identity = digest(read(Path(root) / "fresh" / split / "protocol.json"))
    if (receipt["capture_identity"] != identity or receipt["image_id"] != row["image_id"]
            or receipt["image_sha256"] != row["image_sha256"] or receipt["inference_gt_used"]
            or receipt["baseline_calls"]["dino"] != 1
            or receipt["candidate_supplements"] not in (0, 1, 2)
            or sha256_file(path) != receipt["prediction_sha256"]):
        raise ValueError("Capture receipt or prediction changed: " + row["image_id"])
    return receipt


def load_capture(root, split, row):
    """Load an immutable candidate capture with all retained dual probabilities."""
    receipt = capture_receipt(root, split, row)
    if receipt is None:
        raise FileNotFoundError(f"Missing rank capture on {split} for {row['image_id']}")
    candidate = load_prediction(_paths(root, split, row)[0])
    selected = candidate["is_supplement"]
    probs, thresholds = candidate["verifier_probabilities"], candidate["verifier_thresholds"]
    if (len(selected) != len(candidate["labels"]) or not np.all(candidate["labels"][selected] == 3)
            or probs.shape != (receipt["candidate_supplements"], 2)
            or len(probs) != np.count_nonzero(selected) or thresholds.shape != (2,)
            or not np.all(np.isfinite(probs) & (0 <= probs) & (probs <= 1))
            or not np.all((0 < thresholds) & (thresholds < 1))):
        raise ValueError("Invalid retained supplement confidence payload")
    return candidate, receipt


def prepare_capture(root, split, workers):
    protocol, _, _ = capture_protocol(root, split, workers)
    directory = Path(root) / "fresh" / split
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / "protocol.json"
    if not marker.is_file():
        atomic_json(marker, protocol)
    if read(marker) != protocol:
        raise ValueError("Fresh capture protocol changed")
    return protocol


def capture_split(root, split, shard, workers):
    """Run one resumable, disjoint worker lane using only original image bytes."""
    from module3_grounded_prompt import exclusive

    root = Path(root)
    if workers < 1 or not 0 <= shard < workers:
        raise ValueError("Invalid fresh capture worker lane")
    protocol, study, selection = capture_protocol(root, split, workers)
    identity = digest(protocol)
    directory = root / "fresh" / split
    lock_root = root / "locks" / split
    if read(directory / "protocol.json") != protocol:
        raise ValueError("Fresh capture protocol changed")
    assigned = list(iter_rows(root / "subsets" / f"{split}.jsonl"))[shard::workers]
    with exclusive(lock_root / f"worker_{shard}"):
        pending = [row for row in assigned if capture_receipt(root, split, row, identity) is None]
        if not pending:
            return
        inference = RankCaptureInference(study, selection)
        try:
            for index, row in enumerate(pending, 1):
                path = Path(row["image_path"])
                if sha256_file(path) != row["image_sha256"]:
                    raise ValueError("Image bytes changed: " + row["image_id"])
                candidate, receipt = inference(path)
                pred_path, receipt_path = _paths(root, split, row)
                save_prediction(pred_path, candidate, (row["height"], row["width"]))
                receipt.update(
                    capture_identity=identity, image_id=row["image_id"], role=split,
                    image_sha256=row["image_sha256"], prediction_sha256=sha256_file(pred_path),
                    candidate_supplements=len(candidate["verifier_probabilities"]),
                    inference_gt_used=False, historical_prediction_reused=False,
                )
                atomic_json(receipt_path, receipt)
                if index % 25 == 0 or index == len(pending):
                    print("DRESS_RANK_CAPTURE", split, shard, index, len(pending), flush=True)
        finally:
            inference.close()


def summarize_capture(root, split):
    root = Path(root)
    recorded = read(root / "fresh" / split / "protocol.json")
    protocol, _, _ = capture_protocol(root, split, recorded["workers"])
    if protocol != recorded:
        raise ValueError("Fresh capture protocol changed")
    identity = digest(protocol)
    records = [
        capture_receipt(root, split, row, identity)
        for row in iter_rows(root / "subsets" / f"{split}.jsonl")
    ]
    if len(records) != COUNT or any(r is None for r in records):
        raise ValueError(f"Incomplete fresh {split} capture")
    baseline_calls, visual_calls = Counter(), Counter()
    for rec in records:
        baseline_calls.update(rec["baseline_calls"])
        visual_calls.update({name: v["batches"] for name, v in rec["visual_calls"].items()})
    payload = dict(
        capture_identity=identity, images=len(records), baseline_calls=dict(baseline_calls),
        visual_batches=dict(visual_calls),
        supplements=sum(r["candidate_supplements"] for r in records),
        inference_gt_used=False, historical_prediction_reused=False,
        receipts_digest=digest(records),
    )
    atomic_json(root / "fresh" / split / "summary.json", payload)
    return payload
