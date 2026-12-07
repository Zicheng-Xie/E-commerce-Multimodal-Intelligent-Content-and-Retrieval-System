"""Run the frozen, approved Stage 2 policy's independent validation inputs."""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys
import time

from module3_dress_admission import _protocol, confirmation_eligible
from module3_dress_admission_isolate import prepare_confirmation
from module3_grounded_prompt import exclusive
from multimodal_ecommerce.dress_admission_confirmation import confirmation_receipt, save_confirmation
from multimodal_ecommerce.dress_admission_study import AdmissionFreshInference, ROOT
from multimodal_ecommerce.dress_guard_release import load_guard_release
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import digest, iter_rows
from multimodal_ecommerce.segmentation import sha256_file


def frozen(root, workers):
    replay = root / "replay.json"
    if not replay.is_file() or not confirmation_eligible(root):
        raise ValueError("Independent inference requires the frozen formal regression result")
    _protocol(root)
    metadata = prepare_confirmation(root)
    manifest = root / "subsets" / "confirmation.jsonl"
    rows = list(iter_rows(manifest))
    if (len(rows) != 1000 or len({r["image_id"] for r in rows}) != len(rows)
            or len({r["image_sha256"] for r in rows}) != len(rows)
            or any(r["split"] != "validation" or not r.get("eligible") for r in rows)):
        raise ValueError("Independent subset must be 1000 disjoint eligible validation images")
    release, study, selection = load_guard_release()
    if release["selected_candidate"] != "containment":
        raise ValueError("Independent inference requires the original containment baseline")
    protocol = dict(
        images=len(rows), workers=workers, manifest_sha256=metadata["manifest_sha256"],
        decision_sha256=sha256_file(root / "decision.json"), replay_sha256=sha256_file(replay),
        guard_recipe=selection["selected"], guard_identity=selection["identity"], image_only=True,
        capture_sha256=sha256_file(Path(__file__)),
    )
    return protocol, rows, study, selection


def worker(root, workers, lane):
    protocol, rows, study, selection = frozen(root, workers)
    if read(root / "inputs/confirmation/protocol.json") != protocol:
        raise ValueError("Independent inference protocol changed")
    with exclusive(root / "locks/confirmation" / str(lane)):
        missing = [r for r in rows[lane::workers] if confirmation_receipt(root, r, protocol, study) is None]
        if not missing:
            return
        inference = AdmissionFreshInference(study, selection)
        try:
            for number, row in enumerate(missing, 1):
                image = Path(row["image_path"])
                if sha256_file(image) != row["image_sha256"]:
                    raise ValueError("Independent image changed: " + row["image_id"])
                item, receipt = inference(image)
                save_confirmation(root, row, item, receipt, protocol, study)
                if number % 25 == 0 or number == len(missing):
                    print("ADMISSION_INDEPENDENT", lane, number, len(missing), flush=True)
        finally:
            inference.close()


def summarize(root, workers):
    protocol, rows, study, _ = frozen(root, workers)
    folder = root / "inputs" / "confirmation"
    if read(folder / "protocol.json") != protocol:
        raise ValueError("Independent inference protocol changed")
    receipts = [confirmation_receipt(root, r, protocol, study) for r in rows]
    if any(r is None for r in receipts):
        raise ValueError("Independent inference is incomplete")
    detector, visual = Counter(), Counter()
    for receipt in receipts:
        detector.update(receipt["baseline_calls"])
        visual.update({k: value["batches"] for k, value in receipt["visual_calls"].items()})
    result = dict(images=len(rows), identity=digest(protocol), baseline_calls=dict(detector),
                  visual_batches=dict(visual), receipts_sha256=digest(receipts),
                  original_candidates=sum(r["original_candidates"] for r in receipts),
                  retained_supplements=sum(r["retained_supplements"] for r in receipts),
                  inference_gt_used=False, historical_prediction_reused=False)
    atomic_json(folder / "summary.json", result)
    return result


def run(root, workers):
    protocol, *_ = frozen(root, workers)
    with exclusive(root / "locks/confirmation/coordinator"), ExitStack() as handles:
        folder = root / "inputs" / "confirmation"
        folder.mkdir(parents=True, exist_ok=True)
        marker = folder / "protocol.json"
        if not marker.exists():
            atomic_json(marker, protocol)
        if read(marker) != protocol:
            raise ValueError("Independent inference protocol changed")
        logs = root / "worker_logs"
        logs.mkdir(parents=True, exist_ok=True)
        children = []
        try:
            for lane in range(workers):
                handle = handles.enter_context((logs / f"independent_{lane}.log").open("a", encoding="utf-8"))
                children.append(subprocess.Popen(
                    [sys.executable, __file__, "worker", "--root", str(root), "--workers", str(workers),
                     "--lane", str(lane)], stdout=handle, stderr=subprocess.STDOUT,
                ))
            while True:
                codes = [p.poll() for p in children]
                if any(code not in (0, None) for code in codes):
                    raise RuntimeError(f"Independent inference worker failed. See {logs}")
                if all(code == 0 for code in codes):
                    break
                time.sleep(1)
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
            for child in children:
                child.wait()
    return summarize(root, workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "worker", "summary"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--lane", type=int, default=0)
    args = parser.parse_args()
    if args.workers < 1 or not 0 <= args.lane < args.workers:
        parser.error("Invalid worker lane")
    if args.mode == "worker":
        worker(args.root, args.workers, args.lane)
    else:
        result = run(args.root, args.workers) if args.mode == "run" else summarize(args.root, args.workers)
        print(json.dumps(result, ensure_ascii=False, indent=2))
