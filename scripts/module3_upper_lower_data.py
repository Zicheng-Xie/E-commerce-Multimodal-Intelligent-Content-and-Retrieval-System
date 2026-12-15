"""Small verified ROI caches; no encoder tensors and no GT in runtime features."""

from pathlib import Path
import time

import numpy as np

from module3_joint_data import cache_paths
from module3_semantic_v3_data import Data
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_segmentation import digest, iter_rows
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.upper_lower_quality import targets


def feature_paths(root, role, image_id):
    stem = Path(root) / "features" / role / image_id.replace("/", "_")
    return stem.with_suffix(".npz"), stem.with_suffix(".json")


def collect(root, config, protocol, role, guard):
    if role not in config["counts"]:
        raise ValueError("Official test is not an experimental cohort")
    if (
        role in ("formal", "confirmation")
        and not (root / "frozen_candidate.json").exists()
    ):
        raise ValueError("Freeze one candidate before regression collection")
    data = Data()
    started = time.perf_counter()
    counts = dict(images=0, instances=0, upper=0, lower=0, hard=0, resumed=0)
    study = Path(config["source_study"])
    execution = digest(read(study / "execution_identity.json"))
    lora_sha = read(study / "frozen_candidate.json")["lora_checkpoint_sha256"]
    try:
        for record in data.records(role):
            source, marker = cache_paths(study, "C", role, record["image_id"])
            source_receipt = read(marker)
            identity = dict(
                protocol_id=digest(protocol),
                role=role,
                image_id=record["image_id"],
                image_sha256=record["image_sha256"],
                catalog_sha256=digest(record),
                source_npz=str(source),
                source_sha256=source_receipt["sha256"],
                source_receipt_sha256=sha256_file(marker),
            )
            if (
                source_receipt["protocol_id"] != execution
                or source_receipt["catalog_sha256"] != digest(record)
                or source_receipt["lora_sha256"] != lora_sha
                or sha256_file(source) != source_receipt["sha256"]
                or sha256_file(Path(record["image_path"])) != record["image_sha256"]
            ):
                raise ValueError("Frozen source or image changed")
            path, receipt_path = feature_paths(root, role, record["image_id"])
            if receipt_path.exists():
                receipt = read(receipt_path)
                if (
                    receipt["identity"] != identity
                    or sha256_file(path) != receipt["sha256"]
                ):
                    raise ValueError("Upper/lower feature cache changed")
                counts["resumed"] += 1
            else:
                with np.load(source, allow_pickle=False) as z:
                    ids, branches = z["ids"], z["branches"]
                    labels = np.asarray(record["labels"], int)
                    chosen = (branches == "G0") & np.isin(labels[ids], [1, 2])
                    selected_ids = ids[chosen]
                    expected = np.flatnonzero(np.isin(labels, [1, 2]))
                    if not np.array_equal(selected_ids, expected):
                        raise ValueError(
                            "G0 cache lacks complete native upper/lower coverage"
                        )
                    x = z["x"][chosen].astype(np.float32)
                    overlaps = z["mask_ious"][chosen]
                    selected_labels = labels[selected_ids]
                    y, hard = np.empty((len(x), 3), np.float32), np.empty(len(x), bool)
                    for cat in (1, 2):
                        part = selected_labels == cat
                        y[part], hard[part] = targets(
                            overlaps[part], z["gt_labels"], cat
                        )
                    if x.shape != (len(expected), 2596) or not np.isfinite(x).all():
                        raise ValueError("Invalid image-only region features")
                guard.atomic_npz(
                    path, ids=selected_ids, labels=selected_labels, x=x, y=y, hard=hard
                )
                receipt = dict(
                    identity=identity,
                    sha256=sha256_file(path),
                    images=1,
                    instances=len(x),
                    upper=int((selected_labels == 1).sum()),
                    lower=int((selected_labels == 2).sum()),
                    hard=int(hard.sum()),
                    real_model_calls_this_collection=0,
                    source="verified_frozen_C_G0",
                    supervision="offline_same_class_mask_IoU_only",
                )
                guard.atomic_json(receipt_path, receipt)
            counts["images"] += 1
            for key in ("instances", "upper", "lower", "hard"):
                counts[key] += receipt[key]
            if counts["images"] % 100 == 0:
                guard.check()
                print("FEATURES", role, counts, flush=True)
        if counts["images"] != config["counts"][role]:
            raise ValueError("Incomplete official cohort")
        result = dict(
            counts,
            role=role,
            seconds=time.perf_counter() - started,
            free_bytes=guard.free(),
            real_model_calls=0,
            cached_features=True,
            no_encoder_cache_created=True,
            protocol_id=digest(protocol),
        )
        guard.atomic_json(root / "features" / f"{role}.json", result)
        return result
    finally:
        data.close()


def load_arrays(root, role, protocol_id):
    parts = []
    for marker in sorted((Path(root) / "features" / role).glob("*.json")):
        receipt = read(marker)
        path = marker.with_suffix(".npz")
        if (
            receipt["identity"]["protocol_id"] != protocol_id
            or sha256_file(path) != receipt["sha256"]
        ):
            raise ValueError("Invalid prepared feature identity")
        with np.load(path, allow_pickle=False) as z:
            parts.append({k: z[k].copy() for k in ("ids", "labels", "x", "y", "hard")})
    if not parts:
        raise ValueError("No prepared feature images")
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


def compact_baseline(config, role):
    if role not in ("calibration", "development", "formal", "confirmation"):
        raise ValueError("No evaluation on training records")
    study = Path(config["source_study"])
    path = study / "evaluation" / f"C_{role}_42.replay.jsonl"
    summary = read(path.with_name(path.name.replace(".replay.jsonl", ".json")))
    if sha256_file(path) != summary["replay_sha256"]:
        raise ValueError("Frozen C evaluation replay changed")
    return [item["parts"]["0.5"]["compact"] for item in iter_rows(path)]
