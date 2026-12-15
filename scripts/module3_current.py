"""Current module-three mainline; historical frozen CLI remains reproducible."""

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.module3_joint_release import (
    CURRENT_JOINT,
    JOINT_KIND,
    CurrentJointPredictor,
)
from multimodal_ecommerce.segmentation import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = args.config or CURRENT_JOINT
    if not config.exists() or read(config).get("kind") != JOINT_KIND:
        # Historical implementation and its source hashes are never rewritten.
        import module3_selected as legacy

        saved = sys.argv
        try:
            sys.argv = [saved[0], *map(str, args.images)]
            if args.config:
                sys.argv += ["--config", str(args.config)]
            if args.output:
                sys.argv += ["--output", str(args.output)]
            return legacy.main()
        finally:
            sys.argv = saved
    from module3_selected import _save_tier_outputs

    predictor = CurrentJointPredictor(config)
    output = args.output or Path(predictor.release["artifact_root"]) / "predictions"
    try:
        for image_path in args.images:
            checksum = sha256_file(image_path)
            path = output / (checksum + ".npz")
            side = output / "supplemental" / (checksum + ".supplemental.npz")
            if any(p.exists() for p in (path, path.with_suffix(".json"), side)):
                raise ValueError("Refusing to overwrite an existing current prediction")
            prediction, timing = predictor.predict(str(image_path))
            if sha256_file(image_path) != checksum:
                raise ValueError("Input changed during current prediction")
            with Image.open(image_path) as im:
                hw = im.height, im.width
            path.parent.mkdir(parents=True, exist_ok=True)
            receipt = dict(
                image_path=str(image_path),
                image_sha256=checksum,
                selection_sha256=predictor.sha256,
                selected_candidate="C",
                predictions=int(np.size(prediction["labels"])),
                timing=timing,
                adoption=predictor.release["adoption"],
                gt_used=False,
            )
            _save_tier_outputs(
                path, side, prediction, predictor.last_supplemental, hw, receipt
            )
            print("PREDICTED C", path, flush=True)
    finally:
        predictor.close()


if __name__ == "__main__":
    main()
