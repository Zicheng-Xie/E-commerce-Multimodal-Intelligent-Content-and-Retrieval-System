"""Default module-three entry with the measured upper-only scoring update."""

import argparse
from pathlib import Path
import sys

from module3_classwise_predict import main as predict
from multimodal_ecommerce.dress_inference import read

DEFAULT = Path("configs/module3_selected_classwise.json")
MEASURED = Path("artifacts/module3_classwise_quality_v1/candidate_upper.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.config.resolve() == DEFAULT.resolve():
        selected = read(DEFAULT)
        measured = read(MEASURED)
        if selected["branches"] != measured["branches"]:
            raise ValueError(
                "Default scores differ from the evaluated upper-only configuration"
            )
    original = sys.argv
    try:
        sys.argv = [
            original[0],
            "--config",
            str(args.config),
            "--output",
            str(args.output),
            *map(str, args.images),
        ]
        predict()
    finally:
        sys.argv = original


if __name__ == "__main__":
    main()
