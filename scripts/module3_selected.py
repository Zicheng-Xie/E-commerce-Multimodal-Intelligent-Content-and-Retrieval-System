"""Run current adopted module-three segmentation on supplied images."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from multimodal_ecommerce.grounded_segmentation import dump, save_prediction
from multimodal_ecommerce.mask_mode_run import MaskModeStudy
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.quality_adoption_release import (
    CurrentPredictor as AdoptedPredictor,
    load_current_release as load_release,
)


def main() -> None:
    """Verify provenance and save lossless predictions for one or more images."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/module3_selected_v4.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/module3_selected_v4/predictions")
    )
    args = parser.parse_args()
    selection = load_release(args.config)
    MaskModeStudy(
        Path("artifacts/module3_mask_mode_v1"),
        Path("configs/module3_mask_mode_v1.json"),
    ).verify()
    predictor = AdoptedPredictor(selection)
    for path in args.images:
        image_sha = sha256_file(path)
        destination = args.output / (image_sha + ".npz")
        if destination.exists() or destination.with_suffix(".json").exists():
            raise ValueError("Refusing to overwrite an existing selected prediction")
        result, timing = predictor.predict(str(path))
        with Image.open(path) as image:
            hw = (image.height, image.width)
        destination.parent.mkdir(parents=True, exist_ok=True)
        save_prediction(destination, result, hw)
        dump(
            destination.with_suffix(".json"),
            dict(
                image_path=str(path),
                image_sha256=image_sha,
                selection_sha256=sha256_file(args.config),
                prediction_sha256=sha256_file(destination),
                predictions=int(np.size(result["labels"])),
                timing=timing,
                adoption=selection["adoption"],
                gt_used=False,
            ),
        )
        print(
            "PREDICTED", selection["selected_candidate"], str(destination), flush=True
        )


if __name__ == "__main__":
    main()
