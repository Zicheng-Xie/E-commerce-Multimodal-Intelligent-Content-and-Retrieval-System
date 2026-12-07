"""Run the fixed v4 dress prompt and one-way binary correction comparisons."""

import argparse
from pathlib import Path

from multimodal_ecommerce.dress_class_inference import prepare, progress, worker
from multimodal_ecommerce.dress_class_workers import run_on_host


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "infer", "worker", "status", "run", "resume", "report", "edges"))
    parser.add_argument("--config", type=Path, default=Path("configs/module3_dress_class_v1.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/module3_dress_class_v1"))
    parser.add_argument("--split", choices=("train", "development", "formal"), default="development")
    parser.add_argument("--arm", choices=("v4", "one_piece", "long_one_piece"), default="v4")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--workers", choices=(2, 3), type=int, default=2)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.output, args.config)
    elif args.command == "worker":
        worker(args.output, args.split, args.arm, args.shard, args.workers, args.start, args.stop)
    elif args.command == "infer":
        prepare(args.output, args.config)
        run_on_host(args.output, args.split, args.arm, args.workers, args.start, args.stop)
    elif args.command == "status":
        print(progress(args.output))
    else:
        from multimodal_ecommerce.dress_class_study import dispatch
        dispatch(args)


if __name__ == "__main__":
    main()
