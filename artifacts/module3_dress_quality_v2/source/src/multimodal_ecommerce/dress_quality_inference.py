"""Immutable upstream execution, receipts and recovery for dress-quality v2."""

from __future__ import annotations

import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np

from multimodal_ecommerce.ap50_head import extract_features
from multimodal_ecommerce.dress_inference import atomic_json, instrument, read, validate_manifests
from multimodal_ecommerce.dress_quality import BranchPredictor, FACTORS
from multimodal_ecommerce.grounded_segmentation import (
    digest, dump, file_bundle_identity, iter_rows, load_prediction, save_prediction, verify_input)
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.segmentation_release import load_release


def stem(root, split, row, branch=None):
    base = Path(root) / "fresh" / split
    if branch is not None:
        base /= branch
    return base / row["image_id"].replace("/", "_")


def prepare(root, config):
    root, config = Path(root), Path(config)
    if (root / "inference_protocol.json").exists():
        protocol = verify(root)
        if read(config) != protocol["config"]:
            raise ValueError("Requested configuration differs from frozen protocol")
        return protocol
    cfg = read(config)
    if (cfg["factors"] != FACTORS or cfg["counts"] != dict(train=512, development=500, formal=5000)
            or cfg["large_model_training"] or cfg["test_allowed"] or cfg["confirmation_allowed"]
            or cfg["github_upload"] or cfg["blend"] != .5 or cfg["workers"] != 2):
        raise ValueError("Requested fixed local-only protocol changed")
    release = load_release(Path(cfg["baseline_release"]))
    if release["schema_version"] != 3:
        raise ValueError("Current v3 baseline required")
    groups = {s: list(iter_rows(p)) for s, p in cfg["manifests"].items()}
    validate_manifests(groups, cfg["counts"], list(iter_rows(cfg["reserved_manifest"])))
    files = [config, Path(__file__), Path("src/multimodal_ecommerce/dress_quality.py"),
             Path("src/multimodal_ecommerce/dress_inference.py"),
             Path("src/multimodal_ecommerce/grounded_segmentation.py"),
             Path("src/multimodal_ecommerce/ap50_head.py"),
             Path("src/multimodal_ecommerce/dress_repair.py"),
             Path("vendor/hq_sam/segment_anything/predictor.py"),
             Path("vendor/hq_sam/segment_anything/modeling/mask_decoder_hq.py"),
             Path(cfg["baseline_release"]), Path(cfg["reserved_manifest"])]
    files += [Path(p) for p in cfg["manifests"].values()]
    files += [Path(p) for p in release["evidence"]]
    base = release["parent"]["base"]
    protocol = dict(config=cfg, parent_selection=release["parent"],
                    files={str(p): sha256_file(p) for p in files},
                    models={k: file_bundle_identity(base[k+"_path"]) for k in ("dino", "sam")},
                    expected_unique_images=6012, historical_prediction_inputs=False,
                    gt_at_prediction=False, created_unix=time.time())
    root.mkdir(parents=True, exist_ok=True)
    for split in groups:
        out = root / "subsets" / (split + ".jsonl")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(Path(cfg["manifests"][split]).read_bytes())
    dump(root / "inference_protocol.json", protocol)
    return protocol


def verify(root):
    root = Path(root)
    p = read(root / "inference_protocol.json")
    for name, expected in p["files"].items():
        if sha256_file(Path(name)) != expected:
            raise ValueError("Frozen inference dependency changed: " + name)
    for split, source in p["config"]["manifests"].items():
        if sha256_file(root / "subsets" / (split+".jsonl")) != p["files"][source]:
            raise ValueError("Frozen copied manifest changed")
    return p


def branches_for(root, split):
    if split != "formal":
        return list(FACTORS)
    decision = read(Path(root) / "decision.json")
    return list(dict.fromkeys(["G0", decision["branch"]]))


def completed(root, split, row, identity, branches):
    receipt_path = stem(root, split, row).with_suffix(".json")
    if not receipt_path.exists():
        return None
    r = read(receipt_path)
    if (r["identity"] != identity or r["branches"] != branches
            or r["image_sha256"] != row["image_sha256"]
            or r["annotation_sha256"] != row["annotation_sha256"]):
        raise ValueError("Fresh receipt provenance/branch mismatch")
    for name, expected in r["files"].items():
        if sha256_file(Path(name)) != expected:
            raise ValueError("Committed prediction/feature changed: " + name)
    n, dress = r["instances"], r["dress_instances"]
    expected_decode = (n+3)//4 + (len(branches)-1)*((dress+3)//4)
    if r["calls"] != dict(dino=1, sam_encode=int(n > 0), sam_decode=expected_decode):
        raise ValueError("Missing real detector/encoder/branch decoder calls")
    return r


def load_fresh(root, split, row, identity, branches, branch):
    if branch not in branches or completed(root, split, row, identity, branches) is None:
        raise ValueError("Missing real fresh forward: " + row["image_id"])
    path = stem(root, split, row, branch)
    raw = load_prediction(path.with_suffix(".npz"))
    with np.load(path.with_suffix(".features.npz"), allow_pickle=False) as data:
        features = data["features"].copy()
    return raw, features


def worker(root, split, shard, workers, start=0, stop=None):
    root = Path(root)
    p = verify(root)
    identity, branches = digest(p), branches_for(root, split)
    rows = list(iter_rows(root / "subsets" / (split+".jsonl")))[start:stop][shard::workers]
    todo = [r for r in rows if completed(root, split, r, identity, branches) is None]
    if not todo:
        print("ALREADY_COMPLETE", split, shard, len(rows), flush=True)
        return
    model = BranchPredictor(p["parent_selection"])
    calls = instrument(model)
    for row in todo:
        t = time.perf_counter()
        verify_input(row)
        for key in calls:
            calls[key] = 0
        predictions, timing = model.predict(row["image_path"], branches)
        files = {}
        for branch, pred in predictions.items():
            path = stem(root, split, row, branch)
            path.parent.mkdir(parents=True, exist_ok=True)
            save_prediction(path.with_suffix(".npz"), pred, (row["height"], row["width"]))
            features = extract_features(row["image_path"], pred)
            temp = path.with_suffix(".features.tmp.npz")
            np.savez_compressed(temp, features=features)
            os.replace(temp, path.with_suffix(".features.npz"))
            for suffix in (".npz", ".features.npz"):
                files[str(path.with_suffix(suffix))] = sha256_file(path.with_suffix(suffix))
        raw = predictions["G0"]
        record = dict(identity=identity, branches=branches, image_id=row["image_id"],
                      image_sha256=row["image_sha256"], annotation_sha256=row["annotation_sha256"],
                      files=files, instances=len(raw["labels"]),
                      dress_instances=int((raw["labels"] == 3).sum()), calls=dict(calls),
                      historical_prediction_reused=False, inference_gt_used=False,
                      timing=timing, wall_seconds=time.perf_counter()-t,
                      max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      created_unix=time.time())
        atomic_json(stem(root, split, row).with_suffix(".json"), record)
        completed(root, split, row, identity, branches)
        atomic_json(root / f"worker_{split}_{shard}.json", record)
        print("FRESH", split, row["image_id"], f"{record['wall_seconds']:.2f}s", flush=True)


def run_workers(root, split, workers=2, start=0, stop=None):
    from module3_grounded_prompt import exclusive
    root = Path(root)
    verify(root)
    if workers != 2:
        raise ValueError("Two workers required by fixed memory budget")
    logs, children = [], []
    with exclusive(root / ("locks/"+split)):
        started = time.time()
        try:
            for shard in range(workers):
                log = (root / f"worker_{split}_{shard}.log").open("a", encoding="utf-8")
                logs.append(log)
                cmd = [sys.executable, "scripts/module3_dress_quality.py", "worker",
                       "--output", str(root), "--split", split, "--workers", str(workers),
                       "--shard", str(shard), "--start", str(start)]
                if stop is not None:
                    cmd += ["--stop", str(stop)]
                children.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT))
            while any(p.poll() is None for p in children):
                if any(p.poll() not in (None, 0) for p in children):
                    raise RuntimeError("Inference worker failed; see logs")
                time.sleep(1)
            if any(p.returncode for p in children):
                raise RuntimeError("Inference worker failed; see logs")
            atomic_json(root / f"last_batch_{split}.json", dict(
                start=start, stop=stop, workers=workers, wall_seconds=time.time()-started))
        except Exception as exc:
            atomic_json(root / ("failed_"+split+".json"),
                        dict(error=repr(exc), status="incomplete_execution", created_unix=time.time()))
            raise
        finally:
            for p in children:
                if p.poll() is None:
                    p.terminate()
            for p in children:
                p.wait()
            for log in logs:
                log.close()


def progress(root):
    root = Path(root)
    p = read(root / "inference_protocol.json")
    return {s: dict(done=len(list((root / "fresh" / s).glob("*.json"))), total=n)
            for s, n in p["config"]["counts"].items()}
