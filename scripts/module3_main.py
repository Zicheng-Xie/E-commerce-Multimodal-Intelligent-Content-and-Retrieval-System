"""Current module-three entry; frozen C and historical CLIs remain unchanged."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from module3_upper_lower_predict import save
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.joint_storage import StorageGuard
from multimodal_ecommerce.module3_upper_lower_release import (
    CURRENT_MAINLINE,
    KIND,
    CurrentUpperLowerPredictor,
)
from multimodal_ecommerce.segmentation import sha256_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    config = args.config or CURRENT_MAINLINE
    if args.config and read(config).get("kind") != KIND:
        import module3_current

        return module3_current.main()
    predictor = CurrentUpperLowerPredictor(config)
    output = args.output or Path(predictor.release["artifact_root"]) / "predictions"
    guard = StorageGuard(output / "storage")
    try:
        for image in args.images:
            checksum = sha256_file(image)
            path = output / (checksum + ".npz")
            side = output / (checksum + ".supplemental.npz")
            marker = path.with_suffix(".json")
            if any(p.exists() for p in (path, side, marker)):
                raise ValueError("Refusing to overwrite a current prediction")
            guard.check()
            result, receipt = predictor.predict(str(image))
            if sha256_file(image) != checksum:
                raise ValueError("Input changed during mainline inference")
            with Image.open(image) as im:
                hw = im.height, im.width
            save(path, result, hw, guard)
            save(side, predictor.last_supplemental, hw, guard)
            guard.atomic_json(
                marker,
                dict(
                    image_path=str(image),
                    image_sha256=checksum,
                    prediction_sha256=sha256_file(path),
                    supplemental_sha256=sha256_file(side),
                    selected_candidate="U2",
                    selection_sha256=predictor.sha256,
                    predictions=int(np.size(result["labels"])),
                    gt_used=False,
                    adoption=predictor.release["adoption"],
                    timing=receipt,
                ),
            )
            print("PREDICTED U2", path, flush=True)
    finally:
        predictor.close()


if __name__ == "__main__":
    main()
