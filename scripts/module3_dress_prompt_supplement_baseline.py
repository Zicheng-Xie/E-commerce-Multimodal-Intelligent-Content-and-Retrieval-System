"""Run or resume Stage 3's frozen Stage 1 baseline on independent images."""

import argparse
import json
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from module3_dress_prompt_supplement_capture import require_selection
from module3_grounded_prompt import exclusive
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_prompt_supplement_baseline import (
    ROLE,
    baseline_context,
    baseline_folder,
    capture_baseline,
    summarize_baseline,
)
from multimodal_ecommerce.dress_prompt_supplement_capture import ROOT


def _protocol_file(root):
    return baseline_folder(root) / "protocol.json"


def worker(root, workers, lane):
    require_selection(root, "independent")
    protocol, rows, study, selection = baseline_context(root, workers)
    if read(_protocol_file(root)) != protocol:
        raise ValueError("Independent baseline protocol changed")
    with exclusive(root / "locks" / ROLE / str(lane)):
        capture_baseline(root, rows[lane::workers], protocol, study, selection)


def summarize(root, workers, *, partial=False):
    protocol, rows, _, _ = baseline_context(root, workers)
    if read(_protocol_file(root)) != protocol:
        raise ValueError("Independent baseline protocol changed")
    return summarize_baseline(root, rows, protocol, partial=partial)


def run(root, workers):
    require_selection(root, "independent")
    with exclusive(root / "locks" / ROLE / "coordinator"), ExitStack() as handles:
        protocol, *_ = baseline_context(root, workers)
        marker = _protocol_file(root)
        marker.parent.mkdir(parents=True, exist_ok=True)
        if not marker.exists():
            atomic_json(marker, protocol)
        if read(marker) != protocol:
            raise ValueError("Independent baseline protocol changed")
        logs = root / "worker_logs"
        logs.mkdir(parents=True, exist_ok=True)
        children = []
        try:
            for lane in range(workers):
                log = handles.enter_context(
                    (logs / f"{ROLE}_{lane}.log").open("a", encoding="utf-8")
                )
                children.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            __file__,
                            "worker",
                            "--root",
                            str(root),
                            "--workers",
                            str(workers),
                            "--lane",
                            str(lane),
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
            while True:
                codes = [proc.poll() for proc in children]
                if any(code not in (None, 0) for code in codes):
                    raise RuntimeError(
                        f"An independent baseline worker failed. See {logs}"
                    )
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "worker", "summary", "progress"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--lane", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.lane < args.workers:
        parser.error("Worker lane must be in range")
    if args.command == "worker":
        worker(args.root, args.workers, args.lane)
        return
    if args.command == "run":
        result = run(args.root, args.workers)
    else:
        result = summarize(args.root, args.workers, partial=args.command == "progress")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
