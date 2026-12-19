"""Build and exercise an inactive gallery expansion with the unchanged web engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import run  # noqa: F401  # pylint: disable=unused-import
from multimodal_ecommerce.catalog_publication import reviewed_gallery
from multimodal_ecommerce.catalog_trial import prepare_trial, run_smoke


def main() -> None:
    """Run an explicitly requested development stage, never change the default UI."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    merge = commands.add_parser("merge")
    merge.add_argument("--baseline", required=True, type=Path)
    merge.add_argument("--candidate-index", required=True, type=Path)
    merge.add_argument("--output", required=True, type=Path)
    smoke = commands.add_parser("smoke")
    smoke.add_argument("--showcase", required=True, type=Path)
    smoke.add_argument("--queries", required=True, type=Path)
    smoke.add_argument("--output", required=True, type=Path)
    publish = commands.add_parser("publish")
    for name in ("trial", "review", "catalog", "output"):
        publish.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if args.action == "merge":
        result = prepare_trial(args.baseline, args.candidate_index, args.output)
    elif args.action == "publish":
        result = reviewed_gallery(args.trial, args.review, args.catalog, args.output)
    else:
        result = run_smoke(args.showcase, args.queries, args.output)
    print(
        json.dumps(
            {
                "action": args.action,
                "products": (
                    len(result["products"])
                    if args.action == "merge"
                    else result["products"]
                ),
                "formal_metrics": None,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
