"""Collect image-only inputs for the Module 3 supplement score experiment."""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from module3_grounded_prompt import exclusive
from multimodal_ecommerce.dress_guard_fresh import _verify_calls
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_rank_capture import (
    EXPECTED_RECIPE, ROLES, ROOT, _paths, capture_protocol, capture_split,
    load_capture, prepare_capture, prepare_manifests, summarize_capture,
)
from multimodal_ecommerce.grounded_segmentation import digest, iter_rows


def require_confirmation(root, split):
    if split != "confirmation":
        return
    from module3_dress_rank import confirmation_eligible

    if not (root / "replay.json").is_file() or not confirmation_eligible(root):
        raise ValueError("Independent confirmation requires a frozen candidate that passed historical replay")


def run_workers(root, split, workers):
    require_confirmation(root, split)
    with exclusive(root / "locks" / split / "coordinator"):
        prepare_capture(root, split, workers)
        logs = root / "worker_logs"
        logs.mkdir(parents=True, exist_ok=True)
        children = []
        with ExitStack() as handles:
            try:
                for shard in range(workers):
                    log = handles.enter_context((logs / f"capture_{split}_{shard}.log").open("a", encoding="utf-8"))
                    children.append(subprocess.Popen([
                        sys.executable, __file__, "worker", "--root", str(root),
                        "--split", split, "--workers", str(workers), "--shard", str(shard),
                    ], stdout=log, stderr=subprocess.STDOUT))
                while True:
                    codes = [proc.poll() for proc in children]
                    if any(code not in (None, 0) for code in codes):
                        raise RuntimeError(f"Capture worker failed: {codes}. See {logs}")
                    if all(code == 0 for code in codes):
                        break
                    time.sleep(1)
            finally:
                for proc in children:
                    if proc.poll() is None:
                        proc.terminate()
                for proc in children:
                    proc.wait()
        return audit_capture(root, split)


def audit_capture(root, split, *, partial=False):
    folder = root / "fresh" / split
    record = read(folder / "protocol.json")
    protocol, study, _ = capture_protocol(root, split, record["workers"])
    if record != protocol:
        raise ValueError("Fresh capture protocol changed")
    stage = dict(recipe=EXPECTED_RECIPE, visual_batch_size=16)
    counts, times = Counter(), []
    thresholds = None
    peak_rss = 0
    for row in iter_rows(root / "subsets" / f"{split}.jsonl"):
        _, receipt_path = _paths(root, split, row)
        if not receipt_path.exists():
            if partial:
                continue
            raise ValueError(f"Missing rank capture: {row['image_id']}")
        candidate, receipt = load_capture(root, split, row)
        _verify_calls(study, stage, receipt)
        if receipt["role"] != split or receipt["historical_prediction_reused"]:
            raise ValueError(f"Unexpected capture origin: {row['image_id']}")
        is_added = candidate["is_supplement"]
        native = receipt["instances"]
        links = candidate["linked_baseline_indices"][is_added]
        if (native != np.count_nonzero(~is_added) or np.any(links < 0)
                or np.any(links >= native) or not np.array_equal(candidate["source"][~is_added], np.full(native, "v4"))):
            raise ValueError(f"Prediction lineage changed: {row['image_id']}")
        limits = candidate["verifier_thresholds"]
        if thresholds is None:
            thresholds = limits
        if not np.array_equal(limits, thresholds) or np.any(candidate["verifier_probabilities"] < limits):
            raise ValueError(f"A supplement bypassed one of the frozen verifiers: {row['image_id']}")
        times.append(receipt_path.stat().st_mtime)
        counts.update(receipt["baseline_calls"])
        counts["supplements"] += len(links)
        peak_rss = max(peak_rss, receipt["max_rss_bytes"])
    elapsed = max(times) - min(times) if len(times) > 1 else 0.0
    rate = (len(times)-1) / elapsed if elapsed else 0.0
    result = dict(counts=counts, images=len(times), expected=record["images"], capture_identity=digest(protocol),
                  thresholds=None if thresholds is None else thresholds.tolist(), peak_worker_rss=peak_rss,
                  images_per_minute=rate*60, remaining_minutes=(record["images"]-len(times))/rate/60 if rate else None)
    if not partial:
        result["summary"] = summarize_capture(root, split)
        atomic_json(folder / "audit.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "worker", "summarize", "progress"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--split", choices=ROLES, default="calibration")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.mode == "worker":
        require_confirmation(args.root, args.split)
        capture_split(args.root, args.split, args.shard, args.workers)
        return
    if args.mode == "prepare":
        result = prepare_manifests(args.root)
    elif args.mode == "summarize":
        result = audit_capture(args.root, args.split)
    elif args.mode == "progress":
        result = audit_capture(args.root, args.split, partial=True)
    else:
        result = run_workers(args.root, args.split, args.workers)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
