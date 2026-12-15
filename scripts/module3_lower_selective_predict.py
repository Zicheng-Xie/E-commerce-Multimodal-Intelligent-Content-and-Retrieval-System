"""Infer one frozen experiment from pixels; the adopted U2 default is unchanged."""

from pathlib import Path
import argparse

from PIL import Image

from module3_lower_selective_runtime import LowerSelectivePredictor
from module3_upper_lower_predict import save
from multimodal_ecommerce.joint_storage import StorageGuard
from multimodal_ecommerce.segmentation import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument(
        "--study",
        type=Path,
        default=Path("artifacts/module3_lower_selective_refinement_v1"),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not (args.study / "frozen_candidate.json").exists():
        raise ValueError(
            "No candidate passed calibration and development; U2 remains the default"
        )
    output = args.output or args.study / "predictions"
    guard = StorageGuard(output / "storage")
    model = LowerSelectivePredictor(args.study)
    try:
        for image in args.images:
            checksum = sha256_file(image)
            stem = output / checksum
            original = stem.with_name(stem.name + ".U2.npz")
            predicted = stem.with_suffix(".npz")
            supplemental = stem.with_name(stem.name + ".supplemental.npz")
            marker = stem.with_suffix(".json")
            if any(p.exists() for p in (original, predicted, supplemental, marker)):
                raise ValueError("Refusing to overwrite an experimental prediction")
            guard.check()
            result, receipt = model.predict(str(image))
            if sha256_file(image) != checksum:
                raise ValueError("Input changed during inference")
            with Image.open(image) as im:
                hw = im.height, im.width
            save(original, model.last_baseline, hw, guard)
            save(predicted, result, hw, guard)
            save(supplemental, model.last_supplemental, hw, guard)
            guard.atomic_json(
                marker,
                dict(
                    image_sha256=checksum,
                    experiment_only=True,
                    default_mainline_changed=False,
                    prediction_GT_used=False,
                    receipt=receipt,
                    hashes={
                        str(p): sha256_file(p)
                        for p in (original, predicted, supplemental)
                    },
                ),
            )
            print("LOWER_SELECTIVE_PREDICTED", predicted, flush=True)
    finally:
        model.close()


if __name__ == "__main__":
    main()
