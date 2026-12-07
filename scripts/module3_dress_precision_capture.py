"""Resumable image-only model capture for the precision verifier experiment."""

import argparse
from collections import Counter
from pathlib import Path
import resource
import subprocess
import sys
import time

from module3_dress_hard_capture import Forward, features, paths, receipt
from module3_dress_precision_data import ROOT, prepare, rows
from module3_grounded_prompt import exclusive
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_protected_study import atomic_npz
from multimodal_ecommerce.grounded_segmentation import digest, save_prediction
from multimodal_ecommerce.module3_hard_release import CURRENT_HARD, load_hard_release
from multimodal_ecommerce.segmentation import sha256_file

FRESH_ROLES = ("mining", "image_confirmation", "group_confirmation")


def protocol(root):
    release = load_hard_release()
    manifest = prepare(root)
    source = [Path(__file__), Path(__file__).with_name("module3_dress_precision_data.py"),
              Path(__file__).with_name("module3_dress_hard_capture.py"),
              Path("src/multimodal_ecommerce/module3_conditional_runtime.py"),
              Path("src/multimodal_ecommerce/module3_hard_runtime.py")]
    value = dict(active_release_sha256=sha256_file(CURRENT_HARD),
                 active_evidence=release["evidence"], manifests=digest(manifest),
                 source_sha256={p.name: sha256_file(p) for p in source}, gt_at_inference=False)
    marker = root / "capture_protocol.json"
    if marker.exists():
        if read(marker) != value:
            raise ValueError("Precision capture protocol changed")
    else:
        atomic_json(marker, value)
    return digest(value)


def capture_rows(root, role, limit=None):
    all_rows = rows(root, role)
    if role == "mining":
        if limit not in range(1024, 3073, 512) or limit > len(all_rows):
            raise ValueError("Mining limit must match a complete frozen batch")
        return all_rows[:limit]
    if limit is not None:
        raise ValueError("Confirmation uses its entire frozen manifest")
    decision = read(root / "decision.json")
    gate = read(root / "historical_gate.json")
    if (not decision["winner"] or gate["passed"] is not True
            or gate["decision_sha256"] != sha256_file(root / "decision.json")
            or any(sha256_file(root / name) != checksum for name, checksum in gate["evidence"].items())):
        raise ValueError("Fresh confirmation requires passing both historical sets")
    return all_rows


def worker(root, role, workers, shard, limit):
    identity = protocol(root)
    selected = capture_rows(root, role, limit)[shard::workers]
    with exclusive(root / "locks" / role / str(shard)):
        pending = [row for row in selected if receipt(root, role, row, identity) is None]
        if not pending:
            return
        forward = Forward()
        try:
            infer = forward.predictor.infer
            thresholds = [infer.fusion_model.threshold, infer.fg_model.threshold]
            for index, row in enumerate(pending, 1):
                started = time.perf_counter()
                if sha256_file(Path(row["image_path"])) != row["image_sha256"]:
                    raise ValueError("Input image bytes changed: " + row["image_id"])
                # Do not pass any annotations, split or product fields to the model.
                item, embeddings, prediction, record = forward.predict({"image_path": row["image_path"]})
                calls = dict(record["baseline_calls"], lora_decode=record["conditional_lora"]["decoder_batches"])
                if calls["dino"] != 1:
                    raise ValueError("A fresh capture requires one real detector call per image")
                pred_path, vec_path, marker = paths(root, role, row)
                pred_path.parent.mkdir(parents=True, exist_ok=True)
                save_prediction(pred_path, prediction, (row["height"], row["width"]))
                atomic_npz(vec_path, ids=item.indices, scores=item.scores, x=features(item, embeddings),
                           probabilities=item.probabilities, thresholds=thresholds)
                atomic_json(marker, dict(identity=identity, role=role, image_id=row["image_id"],
                    image_sha256=row["image_sha256"], gt_at_inference=False, reused=False, calls=calls,
                    prediction_sha256=sha256_file(pred_path), features_sha256=sha256_file(vec_path),
                    seconds=time.perf_counter()-started,
                    max_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
                if index % 25 == 0 or index == len(pending):
                    print(role, shard, index, len(pending), flush=True)
        finally:
            forward.close()


def summary_path(root, role, limit):
    return root / (f"mining_{limit}.json" if role == "mining" else f"{role}_capture.json")


def capture(root, role, limit=None, workers=3):
    identity = protocol(root)
    selected = capture_rows(root, role, limit)
    summary = summary_path(root, role, limit)
    log = root / "logs"
    log.mkdir(exist_ok=True)
    started = time.perf_counter()
    with exclusive(root / "locks" / role / "coordinator"):
        records = [receipt(root, role, row, identity) for row in selected]
        if any(record is None for record in records):
            workers_with_jobs = [i for i in range(workers) if any(r is None for r in records[i::workers])]
            children = []
            try:
                for shard in workers_with_jobs:
                    arguments = [sys.executable, __file__, "worker", role, "--root", str(root),
                                 "--workers", str(workers), "--shard", str(shard)]
                    if limit is not None:
                        arguments.extend(("--limit", str(limit)))
                    with (log / f"{role}_{shard}.log").open("a") as stream:
                        children.append(subprocess.Popen(arguments, stdout=stream, stderr=subprocess.STDOUT))
                while not all(child.poll() == 0 for child in children):
                    if any(child.poll() not in (None, 0) for child in children):
                        raise RuntimeError(f"Model capture failed for {role}. Inspect {log}")
                    time.sleep(1)
            finally:
                for child in children:
                    if child.poll() is None:
                        child.terminate()
                for child in children:
                    child.wait()
            records = [receipt(root, role, row, identity) for row in selected]
        if any(r is None or r["reused"] or r["calls"]["dino"] != 1 for r in records):
            raise ValueError("Incomplete fresh model capture")
        content = dict(role=role, images=len(selected), receipt_sha256=digest(records), identity=identity)
        if summary.exists():
            if any(read(summary)[key] != value for key, value in content.items()):
                raise ValueError("Capture receipt summary differs from frozen output")
            return read(summary)
        calls = Counter()
        for record in records:
            calls.update(record["calls"])
        result = dict(content, run_wall_seconds=time.perf_counter()-started,
                      summed_image_seconds=sum(r["seconds"] for r in records), calls=dict(calls),
                      max_worker_rss=max(r["max_rss"] for r in records), workers=workers)
        atomic_json(summary, result)
        print("CAPTURED", result, flush=True)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("capture", "worker"))
    parser.add_argument("role", choices=FRESH_ROLES)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not 0 <= args.shard < args.workers:
        parser.error("Invalid worker count or shard")
    if args.command == "worker":
        worker(args.root, args.role, args.workers, args.shard, args.limit)
    else:
        capture(args.root, args.role, args.limit, args.workers)
