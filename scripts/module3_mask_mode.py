"""Prepare, run, report or verify the isolated B0/HQ-only experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

from module3_grounded_prompt import exclusive
from multimodal_ecommerce.mask_mode_run import MaskModeStudy


def main() -> None:
    """Dispatch a locked experiment without changing the historical baseline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "report", "verify"))
    parser.add_argument(
        "--config", type=Path, default=Path("configs/module3_mask_mode_v1.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/module3_mask_mode_v1")
    )
    args = parser.parse_args()
    study = MaskModeStudy(args.output, args.config)
    with exclusive(args.output):
        if args.command == "prepare":
            study.prepare()
            study.report()
        elif args.command == "run":
            study.run()
        elif args.command == "report":
            study.verify()
            study.report()
        else:
            spec = study.verify()
            print("VERIFIED", spec["purpose"], flush=True)


if __name__ == "__main__":
    main()
