"""Prepare or score human-only expanded-gallery relevance comparisons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import run  # noqa: F401  # pylint: disable=unused-import
from multimodal_ecommerce.expansion_relevance import prepare, score
from multimodal_ecommerce.safety import PROJECT_ROOT


def main() -> None:
    """Keep evaluation and manual answers outside inference workers."""
    base = (
        PROJECT_ROOT
        / "artifacts/module2_selected_runtime_20261110/ecommerce_expansion_20261213"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "score"])
    parser.add_argument(
        "--output", type=Path, default=base / "relevance_assessment/paired_precision"
    )
    args = parser.parse_args()
    result = (
        prepare(
            base,
            PROJECT_ROOT / "data/module2_ecommerce_expansion_20261213/queries.json",
            args.output,
        )
        if args.action == "prepare"
        else score(args.output)
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
