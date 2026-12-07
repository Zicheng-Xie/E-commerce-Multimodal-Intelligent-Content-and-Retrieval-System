"""Run or resume a frozen three-phrase supplemental detector pass."""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys
import time

from module3_grounded_prompt import exclusive
from multimodal_ecommerce.dress_guard_release import CURRENT_GUARD
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_prompt_supplement_capture import (
    CAPTION, COUNTS, ROOT, capture_protocol, capture_receipt, capture_rows, load_capture,
)
from multimodal_ecommerce.grounded_segmentation import digest, iter_rows
from multimodal_ecommerce.segmentation import sha256_file


ROLES = (*COUNTS, "independent")


def cohort(root, split, workers):
    if split in ("development", "formal"):
        return capture_protocol(root, split, workers)
    if split == "independent":
        protocol, rows = capture_protocol(root, "confirmation", workers)
    elif split == "confirmation":
        protocol, _ = capture_protocol(root, "formal", workers)
        release = read(CURRENT_GUARD)
        dual = read(read(release["config"])["dual_config"])
        reserved = Path(dual["reserved_manifest"])
        rows = sorted(iter_rows(reserved), key=lambda row: row["image_id"])
        protocol.update(data_sha256=sha256_file(reserved), images=len(rows))
    else:
        raise ValueError("Unknown supplemental validation role")
    if (len(rows) != 1000 or len({r["image_id"] for r in rows}) != len(rows)
            or len({r["image_sha256"] for r in rows}) != len(rows)
            or any(r["split"] != "validation" or not r.get("eligible", True) for r in rows)):
        raise ValueError("Supplemental confirmation requires the frozen official validation cohort")
    return dict(protocol, split=split), rows


def summarize(root, split, workers, *, partial=False):
    protocol, rows = cohort(root, split, workers)
    folder = root / "fresh" / split
    if read(folder / "protocol.json") != protocol:
        raise ValueError("Supplemental capture protocol changed")
    receipts, calls = [], Counter()
    for row in rows:
        record = capture_receipt(root, split, row, protocol)
        if record is None:
            if not partial:
                raise ValueError("Incomplete supplemental capture: " + row["image_id"])
            continue
        receipts.append(record)
        calls.update(record["calls"])
    result = dict(
        split=split, images=len(receipts), expected=len(rows),
        instances=sum(r["instances"] for r in receipts), calls=dict(calls), caption=CAPTION,
        baseline_model_calls=0, inference_gt_used=False, historical_prediction_reused=False,
        receipts_sha256=digest(receipts),
    )
    if not partial:
        atomic_json(folder / "summary.json", result)
    return result


def require_selection(root, split):
    if split == "development":
        return
    from module3_dress_prompt_supplement import capture_eligible

    if not capture_eligible(root, split):
        raise ValueError("The frozen candidate does not qualify for supplemental " + split)


def worker(root, split, workers, lane):
    require_selection(root, split)
    protocol, rows = cohort(root, split, workers)
    if read(root / "fresh" / split / "protocol.json") != protocol:
        raise ValueError("Supplemental capture protocol changed")
    with exclusive(root / "locks" / split / str(lane)):
        capture_rows(root, split, rows[lane::workers], protocol)


def run(root, split, workers, smoke=0):
    require_selection(root, split)
    with exclusive(root / "locks" / split / "coordinator"), ExitStack() as handles:
        protocol, rows = cohort(root, split, workers)
        marker = root / "fresh" / split / "protocol.json"
        marker.parent.mkdir(parents=True, exist_ok=True)
        if not marker.exists():
            atomic_json(marker, protocol)
        if read(marker) != protocol:
            raise ValueError("Supplemental capture protocol changed")
        if smoke:
            capture_rows(root, split, rows[:smoke], protocol)
            return {"smoke": smoke, "caption": protocol["caption"],
                    "instances": [len(load_capture(root, split, r)[0]["labels"]) for r in rows[:smoke]]}
        logs = root / "worker_logs"
        logs.mkdir(parents=True, exist_ok=True)
        children = []
        try:
            for lane in range(workers):
                log = handles.enter_context((logs / f"{split}_{lane}.log").open("a", encoding="utf-8"))
                children.append(subprocess.Popen(
                    [sys.executable, __file__, "worker", "--root", str(root), "--split", split,
                     "--workers", str(workers), "--lane", str(lane)],
                    stdout=log, stderr=subprocess.STDOUT,
                ))
            while True:
                codes = [proc.poll() for proc in children]
                if any(code not in (None, 0) for code in codes):
                    raise RuntimeError(f"A supplemental inference worker failed. See {logs}")
                if all(code == 0 for code in codes):
                    break
                time.sleep(1)
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
            for child in children:
                child.wait()
        return summarize(root, split, workers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "worker", "smoke", "summary", "progress"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--split", choices=ROLES, default="development")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--smoke-images", type=int, default=3)
    args = parser.parse_args()
    if not 0 <= args.lane < args.workers or not 1 <= args.smoke_images <= 5:
        parser.error("Invalid worker lane or smoke size")
    if args.mode == "worker":
        worker(args.root, args.split, args.workers, args.lane)
        return
    if args.mode in ("summary", "progress"):
        result = summarize(args.root, args.split, args.workers, partial=args.mode == "progress")
    elif args.mode == "smoke":
        if args.split != "development":
            parser.error("Smoke only uses the original development images")
        result = run(args.root, args.split, args.workers, smoke=args.smoke_images)
    else:
        result = run(args.root, args.split, args.workers)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
