"""Apply the adopted score release to the unchanged 5000-image diagnostic set."""

from __future__ import annotations

import argparse
from pathlib import Path

from module3_grounded_prompt import exclusive
from multimodal_ecommerce.ap50_batch import FormalApplication


def main() -> None:
    """Dispatch resumable application without training or holdout inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("prepare", "run", "worker", "verify", "report")
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/module3_ap50_formal_v1.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/module3_ap50_formal_v1")
    )
    parser.add_argument("--shard", type=int)
    args = parser.parse_args()
    job = FormalApplication(args.output, args.config)
    if args.command == "worker":
        if args.shard is None:
            raise ValueError("Worker shard required")
        with exclusive(args.output / f"worker_{args.shard}_lock"):
            job.worker(args.shard)
        return
    with exclusive(args.output):
        if args.command == "prepare":
            job.prepare()
        elif args.command == "run":
            job.run()
        elif args.command == "report":
            job.verify()
            job.report()
        else:
            job.verify()
            print("VERIFIED 5000 application", flush=True)


if __name__ == "__main__":
    main()
