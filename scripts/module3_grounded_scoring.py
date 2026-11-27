"""Prepare, run or report the bounded module-three phrase scoring study."""

from __future__ import annotations

import argparse
from pathlib import Path

from module3_grounded_prompt import exclusive
from multimodal_ecommerce.grounded_scoring_run import ScoringStudy


def main() -> None:
    """Dispatch a locked scoring job without modifying any historical release."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "run", "report"])
    parser.add_argument(
        "--config", type=Path, default=Path("configs/module3_grounded_scoring_v1.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/module3_grounded_scoring_v1")
    )
    args = parser.parse_args()
    study = ScoringStudy(args.output, args.config)
    with exclusive(args.output):
        if args.command == "prepare":
            study.prepare()
            study.report()
        elif args.command == "report":
            study.verify()
            study.report()
        else:
            study.run()


if __name__ == "__main__":
    main()
