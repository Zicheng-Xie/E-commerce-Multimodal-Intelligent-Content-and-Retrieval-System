"""Run the frozen upper/lower experiment on images without changing the default."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from module3_upper_lower_runtime import UpperLowerPredictor
from multimodal_ecommerce.grounded_segmentation import validate_prediction
from multimodal_ecommerce.joint_storage import StorageGuard
from multimodal_ecommerce.segmentation import sha256_file


def save(path, prediction, hw, guard):
    validate_prediction(prediction, hw)
    extra = {k: v for k, v in prediction.items() if k != "masks"}
    guard.atomic_npz(
        path,
        **extra,
        mask_shape=np.asarray(prediction["masks"].shape, np.int64),
        mask_bits=np.packbits(prediction["masks"].reshape(-1)),
        format_version=np.asarray(1),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument(
        "--study", type=Path, default=Path("artifacts/module3_upper_lower_v1")
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.study / "predictions"
    guard = StorageGuard(output / "storage")
    model = UpperLowerPredictor(args.study)
    try:
        for image in args.images:
            checksum = sha256_file(image)
            path = output / (checksum + ".npz")
            marker = path.with_suffix(".json")
            side = output / (checksum + ".supplemental.npz")
            if any(p.exists() for p in (path, marker, side)):
                raise ValueError("Refusing to overwrite an experimental prediction")
            guard.check()
            result, receipt = model.predict(str(image))
            if sha256_file(image) != checksum:
                raise ValueError("Input bytes changed during prediction")
            with Image.open(image) as im:
                hw = im.height, im.width
            save(path, result, hw, guard)
            save(side, model.last_supplemental, hw, guard)
            guard.atomic_json(
                marker,
                dict(
                    image_path=str(image),
                    image_sha256=checksum,
                    experiment_only=True,
                    default_mainline_changed=False,
                    prediction_sha256=sha256_file(path),
                    supplemental_sha256=sha256_file(side),
                    prediction_gt_used=False,
                    receipt=receipt,
                ),
            )
            print("PREDICTED UPPER_LOWER", path, flush=True)
    finally:
        model.close()


if __name__ == "__main__":
    main()
