"""Plan or acquire a separate development e-commerce batch; never activate it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import run  # noqa: F401  # pylint: disable=unused-import
from multimodal_ecommerce.catalog_acquisition import acquire, prepare


def main() -> None:
    """Run the bounded acquisition stage and print a compact receipt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "acquire"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = prepare(args.output) if args.action == "prepare" else acquire(args.output)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "candidates"},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
