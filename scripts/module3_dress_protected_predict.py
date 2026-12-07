"""Opt in to the confirmed dual candidate for one or more original images."""

import argparse
from pathlib import Path

from multimodal_ecommerce.dress_protected_dual_release import (
    ConfirmedDualPredictor,
    save_confirmed_prediction,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--study", type=Path, default=Path("artifacts/module3_dress_protected_dual_v3"))
    parser.add_argument("--config", type=Path, default=Path("configs/module3_dress_protected_dual_v3.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/module3_dress_protected_predict"))
    args = parser.parse_args()
    with ConfirmedDualPredictor(args.study, args.config) as predictor:
        for image in args.images:
            prediction, receipt = predictor.predict(image)
            destination = args.output / (receipt["image_sha256"] + ".npz")
            save_confirmed_prediction(destination, prediction, receipt)
            print("PREDICTED", receipt["candidate"], image, destination, flush=True)


if __name__ == "__main__":
    main()
