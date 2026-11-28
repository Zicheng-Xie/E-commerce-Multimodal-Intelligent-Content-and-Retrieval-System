"""Fresh, image-only GroundingDINO/HQ-only execution for a fixed 6012-image study.

This module is frozen independently of downstream experimental training code so
completed model forwards remain recoverable while reporting is developed.
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from multimodal_ecommerce.ap50_head import extract_features
from multimodal_ecommerce.grounded_segmentation import (
    digest, dump, file_bundle_identity, iter_rows, load_prediction, save_prediction,
    verify_input,
)
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.segmentation_release import load_release
from multimodal_ecommerce.selected_segmentation import SelectedPredictor


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, value):
    """Write progress without sharing temporary names between workers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def paths(root, split, row):
    return Path(root) / "fresh" / split / row["image_id"].replace("/", "_")


def validate_manifests(groups, counts, reserved):
    """Require exact original splits, unique identities and no reserved leakage."""
    used_ids, used_hashes = set(), set()
    reserved_ids = {r["image_id"] for r in reserved}
    reserved_hashes = {r["image_sha256"] for r in reserved}
    for split, rows in groups.items():
        expected = "train" if split == "train" else "validation"
        ids = {r["image_id"] for r in rows}
        hashes = {r["image_sha256"] for r in rows}
        if len(rows) != counts[split] or len(ids) != len(rows):
            raise ValueError("Count/unique ID mismatch: " + split)
        if any(r["split"] != expected or not r.get("eligible", True) for r in rows):
            raise ValueError("Official split violation: " + split)
        if ids & (used_ids | reserved_ids) or hashes & (used_hashes | reserved_hashes):
            raise ValueError("Cross-manifest or reserved data overlap")
        used_ids.update(ids)
        used_hashes.update(hashes)


def prepare(root, config):
    root, config = Path(root), Path(config)
    if (root / "inference_protocol.json").exists():
        return verify(root)
    cfg = read(config)
    if (cfg["large_model_training"] or cfg["test_allowed"] or cfg["confirmation_allowed"]
            or not cfg["fresh_detector_required"] or not cfg["fresh_segmenter_required"]):
        raise ValueError("Fresh frozen train/development/formal execution required")
    release = load_release(Path(cfg["baseline_release"]))
    groups = {s: list(iter_rows(p)) for s, p in cfg["manifests"].items()}
    validate_manifests(groups, cfg["counts"], list(iter_rows(cfg["reserved_manifest"])))
    files = [config, Path(__file__), Path("src/multimodal_ecommerce/grounded_segmentation.py"),
             Path("src/multimodal_ecommerce/selected_segmentation.py"),
             Path("src/multimodal_ecommerce/mask_mode.py"),
             Path("src/multimodal_ecommerce/ap50_head.py"),
             Path(cfg["baseline_release"]), Path(cfg["reserved_manifest"])]
    files += [Path(p) for p in cfg["manifests"].values()]
    files += [Path(p) for p in release["evidence"]]
    base = release["parent"]["base"]
    protocol = dict(
        config=cfg, files={str(p): sha256_file(p) for p in files},
        models={k: file_bundle_identity(base[k + "_path"]) for k in ("dino", "sam")},
        parent_selection=release["parent"], expected_unique_images=6012,
        historical_predictions_used_as_inputs=False, gt_used_by_predictor=False,
        effective_mask_mode="hq_only", created_unix=time.time(),
    )
    root.mkdir(parents=True, exist_ok=True)
    for split, rows in groups.items():
        path = root / "subsets" / (split + ".jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(Path(cfg["manifests"][split]).read_bytes())
    dump(root / "inference_protocol.json", protocol)
    return protocol


def verify(root):
    root = Path(root)
    spec = read(root / "inference_protocol.json")
    for name, expected in spec["files"].items():
        if sha256_file(Path(name)) != expected:
            raise ValueError("Frozen inference dependency changed: " + name)
    for split, source in spec["config"]["manifests"].items():
        if sha256_file(root / "subsets" / (split + ".jsonl")) != spec["files"][source]:
            raise ValueError("Copied manifest changed")
    return spec


def completed(root, split, row, identity, decode=False):
    stem = paths(root, split, row)
    receipt = stem.with_suffix(".json")
    if not receipt.exists():
        return None
    r = read(receipt)
    if (r["identity"] != identity or r["image_sha256"] != row["image_sha256"]
            or r["annotation_sha256"] != row["annotation_sha256"]):
        raise ValueError("Fresh prediction identity changed")
    for suffix, key in [(".npz", "prediction_sha256"), (".features.npz", "features_sha256")]:
        if sha256_file(stem.with_suffix(suffix)) != r[key]:
            raise ValueError("Fresh prediction/feature hash changed")
    if r["calls"]["dino"] != 1 or r["calls"]["sam_encode"] != int(r["instances"] > 0):
        raise ValueError("Receipt lacks actual detector/segmenter forwards")
    if decode:
        load_prediction(stem.with_suffix(".npz"))
    return r


def instrument(predictor):
    """Count actual model execution sites rather than asserting flags."""
    counts = dict(dino=0, sam_encode=0, sam_decode=0)
    engine = predictor.engine
    engine.dino.requires_grad_(False)
    engine.sam.requires_grad_(False)
    for owner, method, key in [(engine.dino, "forward", "dino"),
                               (engine.sam_predictor, "set_image", "sam_encode"),
                               (engine.sam_predictor, "predict_torch", "sam_decode")]:
        original = getattr(owner, method)
        def wrapped(*args, _original=original, _key=key, **kwargs):
            counts[_key] += 1
            return _original(*args, **kwargs)
        setattr(owner, method, wrapped)
    return counts


def worker(root, split, shard, workers, start=0, stop=None):
    root = Path(root)
    spec = verify(root)
    identity = digest(spec)
    rows = list(iter_rows(root / "subsets" / (split + ".jsonl")))[start:stop]
    assigned = rows[shard::workers]
    todo = [r for r in assigned if completed(root, split, r, identity) is None]
    if not todo:
        print("ALREADY_COMPLETE", split, shard, len(assigned), flush=True)
        return
    engine = SelectedPredictor(spec["parent_selection"])
    calls = instrument(engine)
    for row in todo:
        started = time.perf_counter()
        verify_input(row)  # provenance checks outside the image-only predictor
        for key in calls:
            calls[key] = 0
        prediction, timing = engine.predict(row["image_path"])
        if calls["dino"] != 1 or calls["sam_encode"] != int(len(prediction["labels"]) > 0):
            raise ValueError("Actual model forward count differs")
        x = extract_features(row["image_path"], prediction)
        stem = paths(root, split, row)
        stem.parent.mkdir(parents=True, exist_ok=True)
        save_prediction(stem.with_suffix(".npz"), prediction, (row["height"], row["width"]))
        feature_path = stem.with_suffix(".features.npz")
        temp = stem.with_suffix(".features.tmp.npz")
        np.savez_compressed(temp, features=x)
        os.replace(temp, feature_path)
        receipt = dict(
            identity=identity, image_id=row["image_id"], image_sha256=row["image_sha256"],
            annotation_sha256=row["annotation_sha256"], calls=dict(calls),
            prediction_sha256=sha256_file(stem.with_suffix(".npz")),
            features_sha256=sha256_file(feature_path), instances=len(x), timing=timing,
            wall_seconds=time.perf_counter() - started, created_unix=time.time(),
            max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            historical_prediction_reused=False, inference_gt_used=False,
        )
        atomic_json(stem.with_suffix(".json"), receipt)
        atomic_json(root / f"worker_{split}_{shard}.json", receipt)
        print("FRESH", split, row["image_id"], f"{receipt['wall_seconds']:.2f}s", flush=True)


def run_workers(root, split, workers=2, start=0, stop=None):
    """Wait for foreground worker children and fail if any assigned input failed."""
    from module3_grounded_prompt import exclusive
    root = Path(root)
    verify(root)
    logs, processes = [], []
    with exclusive(root / ("locks/" + split)):
        try:
            for shard in range(workers):
                log = (root / f"worker_{split}_{shard}.log").open("a", encoding="utf-8")
                logs.append(log)
                cmd = [sys.executable, "scripts/module3_dress_repair.py", "worker",
                       "--output", str(root), "--split", split, "--shard", str(shard),
                       "--workers", str(workers), "--start", str(start)]
                if stop is not None:
                    cmd += ["--stop", str(stop)]
                processes.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT))
            while any(p.poll() is None for p in processes):
                time.sleep(1)
            if any(p.returncode != 0 for p in processes):
                raise RuntimeError("Inference worker failed; inspect logs before resuming")
        finally:
            for p in processes:
                if p.poll() is None:
                    p.terminate()
            for p in processes:
                p.wait()
            for log in logs:
                log.close()


def progress(root):
    root = Path(root)
    spec = verify(root)
    identity = digest(spec)
    result = {}
    for split, count in spec["config"]["counts"].items():
        rows = list(iter_rows(root / "subsets" / (split + ".jsonl")))
        done = [read(paths(root, split, r).with_suffix(".json")) for r in rows
                if paths(root, split, r).with_suffix(".json").exists()]
        result[split] = dict(done=len(done), total=count,
                             last_image=done[-1]["image_id"] if done else None,
                             identity=identity)
    return result
