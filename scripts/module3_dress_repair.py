"""Fresh full-scale dress study; resumable image-only inference and experiments."""

import argparse
from pathlib import Path

from multimodal_ecommerce.dress_inference import (
    prepare,
    progress,
    run_workers,
    worker,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command",
        choices=[
            "prepare",
            "infer",
            "worker",
            "status",
            "run",
            "diagnose",
            "train",
            "evaluate",
            "report",
            "resume",
        ],
    )
    p.add_argument(
        "--config", type=Path, default=Path("configs/module3_dress_repair_v1.json")
    )
    p.add_argument(
        "--output", type=Path, default=Path("artifacts/module3_dress_repair_v1")
    )
    p.add_argument(
        "--split", choices=["train", "development", "formal"], default="development"
    )
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int)
    args = p.parse_args()
    if args.command == "prepare":
        prepare(args.output, args.config)
    elif args.command == "worker":
        worker(args.output, args.split, args.shard, args.workers, args.start, args.stop)
    elif args.command == "infer":
        run_workers(args.output, args.split, args.workers, args.start, args.stop)
    elif args.command == "status":
        print(progress(args.output), flush=True)
    else:
        from multimodal_ecommerce.dress_study import dispatch

        dispatch(args)


if __name__ == "__main__":
    main()
