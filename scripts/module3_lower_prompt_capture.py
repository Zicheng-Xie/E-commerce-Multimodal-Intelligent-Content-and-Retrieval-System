"""Capture the isolated lower prompt once per image with resumable provenance."""

import argparse
from collections import Counter
import fcntl
from pathlib import Path
import time

from module3_lower_selective import freeze
from module3_semantic_v3_data import Data
from module3_upper_lower_predict import save
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_segmentation import digest, file_bundle_identity
from multimodal_ecommerce.joint_storage import StorageGuard, StorageReserveError
from multimodal_ecommerce.lower_prompt_supplement import (
    ALIASES,
    RULES,
    LowerPromptCapture,
)
from multimodal_ecommerce.segmentation import sha256_file

ROOT = Path("artifacts/module3_lower_prompt_v1")
BASE = Path("configs/module3_selected_classwise.json")
ROLES = ("development", "formal", "confirmation")
EARLY_PAUSE = 28_000_000_000


def prepare(data, guard):
    base = read(BASE)
    for filename, checksum in base["evidence"].items():
        if sha256_file(Path(filename)) != checksum:
            raise ValueError(f"Current mainline evidence changed: {filename}")
    native = read(Path("configs/module3_grounded_v1.json"))
    settings = dict(
        detector=dict(native, box_threshold=0.25, max_detections=6),
        hq=native,
        detector_device="mps",
        sam_device="mps",
    )
    cohorts = {
        role: dict(
            images=len(data.rows(role)),
            manifest=str(data.manifest(role)),
            sha256=sha256_file(data.manifest(role)),
        )
        for role in ROLES
    }
    files = (
        Path(__file__),
        Path("src/multimodal_ecommerce/lower_prompt_supplement.py"),
        Path("src/multimodal_ecommerce/grounded_scoring.py"),
    )
    value = dict(
        baseline_sha256=sha256_file(BASE),
        captions=[list(a) for a in ALIASES],
        settings=settings,
        candidate_rules=RULES,
        cohorts=cohorts,
        official_test_used=False,
        sources={str(p): sha256_file(p) for p in files},
        weights={
            name: file_bundle_identity(native[name + "_path"])
            for name in ("dino", "sam")
        },
        early_pause_bytes=EARLY_PAUSE,
        guaranteed_reserve=guard.reserve,
    )
    freeze(ROOT / "protocol.json", value, guard)
    return value


def paths(role, row):
    stem = ROOT / "captures" / role / row["image_id"].replace("/", "_")
    return stem.with_suffix(".npz"), stem.with_suffix(".json")


def verified(role, row, protocol):
    path, marker = paths(role, row)
    if not marker.exists():
        return None
    receipt = read(marker)
    if (
        receipt["identity"] != digest(protocol)
        or receipt["role"] != role
        or receipt["image_id"] != row["image_id"]
        or receipt["image_sha256"] != row["image_sha256"]
        or sha256_file(path) != receipt["prediction_sha256"]
        or receipt["calls"]["dino"] != 1
        or receipt["calls"]["gt_used"]
    ):
        raise ValueError("Supplemental capture identity changed")
    return receipt


def capture(role, data, protocol, guard):
    if role != "development":
        selected = read(ROOT / "selected.json")
        if not selected["eligible"] or selected["protocol_id"] != digest(protocol):
            raise ValueError("Only the frozen development winner may enter regression")
    rows = data.rows(role)
    begun = time.perf_counter()
    model = None
    counts = Counter()
    resumed = 0
    for number, row in enumerate(rows, 1):
        receipt = verified(role, row, protocol)
        if receipt is not None:
            resumed += 1
        else:
            if guard.check() < EARLY_PAUSE:
                raise StorageReserveError(
                    "Early pause at 28 GB, retaining completed captures"
                )
            path, marker = paths(role, row)
            image = Path(row["image_path"])
            if sha256_file(image) != row["image_sha256"]:
                raise ValueError("Image bytes changed before capture")
            if model is None:
                model = LowerPromptCapture(protocol["settings"])
            prediction, timings = model.predict(str(image))
            if sha256_file(image) != row["image_sha256"]:
                raise ValueError("Image bytes changed during capture")
            save(path, prediction, (row["height"], row["width"]), guard)
            receipt = dict(
                role=role,
                image_id=row["image_id"],
                image_sha256=row["image_sha256"],
                identity=digest(protocol),
                prediction_sha256=sha256_file(path),
                instances=len(prediction["labels"]),
                calls=timings,
            )
            guard.atomic_json(marker, receipt)
        counts.update(
            {key: receipt["calls"][key] for key in ("dino", "sam_encode", "sam_decode")}
        )
        counts["proposals"] += receipt["instances"]
        if number % 10 == 0 or number == len(rows):
            value = dict(
                stage="real_supplement_inference",
                role=role,
                completed=number,
                total=len(rows),
                calls=dict(counts),
                resumed=resumed,
                seconds_this_run=time.perf_counter() - begun,
                free_bytes=guard.free(),
            )
            guard.atomic_json(ROOT / "progress.json", value)
            print(value, flush=True)
    freeze(
        ROOT / "captures" / role / "summary.json",
        dict(images=len(rows), calls=dict(counts), identity=digest(protocol)),
        guard,
    )
    return rows


def run(role):
    guard = StorageGuard(ROOT / "storage")
    with (ROOT / "capture.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data = Data()
        try:
            protocol = prepare(data, guard)
            capture(role, data, protocol, guard)
        finally:
            data.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=ROLES)
    run(parser.parse_args().role)
