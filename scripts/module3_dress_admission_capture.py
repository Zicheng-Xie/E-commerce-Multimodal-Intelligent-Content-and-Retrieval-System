"""Run frozen models for the complete, pre-admission calibration pools."""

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
from multimodal_ecommerce import dress_admission_study as source
from multimodal_ecommerce.dress_guard_release import CURRENT_GUARD, load_guard_release
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_protected_study import atomic_npz
from multimodal_ecommerce.dress_rank_capture import load_capture
from multimodal_ecommerce.grounded_segmentation import digest, iter_rows
from multimodal_ecommerce.segmentation import sha256_file


def frozen_protocol(workers):
    release, study, selected = load_guard_release()
    if release["selected_candidate"] != "containment":
        raise ValueError("Admission starts from the adopted containment baseline")
    rank = source.RANK_ROOT
    manifest = rank / "subsets" / "calibration.jsonl"
    rows = list(iter_rows(manifest))
    receipt_file = rank / "fresh" / "calibration" / "summary.json"
    receipt = read(receipt_file)
    if len(rows) != 1000 or receipt["images"] != len(rows) or receipt["baseline_calls"]["dino"] != len(rows):
        raise ValueError("The previously frozen calibration set is incomplete")
    protocol = dict(images=len(rows), manifest_sha256=sha256_file(manifest),
                    release_sha256=sha256_file(CURRENT_GUARD), guard_identity=selected["identity"],
                    prior_capture_sha256=sha256_file(receipt_file), workers=workers,
                    sources={str(p): sha256_file(p) for p in (Path(__file__), Path(source.__file__))})
    return protocol, rows, study, selected


def complete(root, row, identity):
    path, mark = source.capture_paths(root, "calibration", row)
    if not mark.is_file():
        return None
    receipt = read(mark)
    if (receipt["identity"] != identity or receipt["image_id"] != row["image_id"]
            or receipt["image_sha256"] != row["image_sha256"] or receipt["baseline_calls"]["dino"] != 1
            or receipt["inference_gt_used"] or sha256_file(path) != receipt["sha256"]):
        raise ValueError("Stored pre-admission capture changed: " + row["image_id"])
    return receipt


def worker(root, workers, shard):
    protocol, rows, study, selected = frozen_protocol(workers)
    identity = digest(protocol)
    if read(root / "inputs/calibration/protocol.json") != protocol:
        raise ValueError("The pre-admission capture protocol changed")
    with exclusive(root / "locks/calibration" / str(shard)):
        missing = [row for row in rows[shard::workers] if complete(root, row, identity) is None]
        if not missing:
            return
        inference = source.AdmissionFreshInference(study, selected)
        try:
            for index, row in enumerate(missing, 1):
                image = Path(row["image_path"])
                if sha256_file(image) != row["image_sha256"]:
                    raise ValueError("Calibration image bytes changed")
                data, receipt = inference(image)
                existing, prior = load_capture(source.RANK_ROOT, "calibration", row)
                if (any(data.legacy[k].dtype != existing[k].dtype or not np.array_equal(data.legacy[k], existing[k])
                        for k in data.legacy) or receipt["visual_calls"] != prior["visual_calls"]
                        or receipt["baseline_calls"] != prior["baseline_calls"]):
                    raise ValueError("Stage 1 calibration output not reproduced: " + row["image_id"])
                locations = {int(k): j for j, k in enumerate(data.indices)}
                links = data.legacy["linked_baseline_indices"][data.legacy["is_supplement"]]
                if not np.array_equal(data.probabilities[[locations[i] for i in links]],
                                      existing["verifier_probabilities"]):
                    raise ValueError("Stage 1 supplement probabilities changed: " + row["image_id"])
                path, mark = source.capture_paths(root, "calibration", row)
                arrays = {k: getattr(data, k) for k in
                          ("indices", "probabilities", "geometry", "shape_features", "head_pass", "head_allow", "scores")}
                arrays.update(raw_scores=data.raw["scores"])
                arrays.update({k: data.raw[k] for k in source.RAW_FIELDS if k in data.raw})
                atomic_npz(path, **arrays)
                receipt.update(identity=identity, image_id=row["image_id"], image_sha256=row["image_sha256"],
                               rank_prediction_sha256=prior["prediction_sha256"], sha256=sha256_file(path),
                               candidates=len(data.indices), inference_gt_used=False, parity_exact=True)
                atomic_json(mark, receipt)
                if index % 25 == 0 or index == len(missing):
                    print("ADMISSION_CAPTURE", shard, index, len(missing), flush=True)
        finally:
            inference.close()


def summary(root, workers):
    protocol, rows, _, _ = frozen_protocol(workers)
    runner = root / "inputs/calibration"
    if read(runner / "protocol.json") != protocol:
        raise ValueError("The pre-admission capture protocol changed")
    identity = digest(protocol)
    records = [complete(root, row, identity) for row in rows]
    if any(r is None for r in records):
        raise ValueError("The admission calibration capture is incomplete")
    calls = Counter()
    for r in records:
        calls.update(r["baseline_calls"])
    result = dict(identity=identity, images=len(records), model_calls=dict(calls), parity_exact=True,
                  candidates=sum(r["candidates"] for r in records), receipts_sha256=digest(records),
                  inference_gt_used=False)
    atomic_json(runner / "summary.json", result)
    return result


def run(root, workers):
    protocol, *_ = frozen_protocol(workers)
    out = root / "inputs/calibration"
    logs = root / "worker_logs"
    with exclusive(root / "locks/calibration/coordinator"):
        out.mkdir(parents=True, exist_ok=True)
        logs.mkdir(parents=True, exist_ok=True)
        marker = out / "protocol.json"
        if not marker.exists():
            atomic_json(marker, protocol)
        if read(marker) != protocol:
            raise ValueError("The pre-admission capture protocol changed")
        processes = []
        with ExitStack() as handles:
            try:
                for lane in range(workers):
                    log = handles.enter_context((logs / f"calibration_{lane}.log").open("a", encoding="utf-8"))
                    processes.append(subprocess.Popen(
                        [sys.executable, __file__, "worker", "--root", str(root),
                         "--workers", str(workers), "--shard", str(lane)],
                        stdout=log, stderr=subprocess.STDOUT,
                    ))
                while any(p.poll() is None for p in processes):
                    if any(p.poll() not in (0, None) for p in processes):
                        raise RuntimeError(f"One or more calibration workers failed. See {logs}")
                    time.sleep(1)
                if any(p.returncode for p in processes):
                    raise RuntimeError(f"One or more calibration workers failed. See {logs}")
            finally:
                for p in processes:
                    if p.poll() is None:
                        p.terminate()
                for p in processes:
                    p.wait()
        return summary(root, workers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "worker", "summary"))
    parser.add_argument("--root", type=Path, default=source.ROOT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if args.workers < 1 or not 0 <= args.shard < args.workers:
        parser.error("Invalid worker lane")
    if args.mode == "worker":
        worker(args.root, args.workers, args.shard)
    else:
        result = run(args.root, args.workers) if args.mode == "run" else summary(args.root, args.workers)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
