"""Run the explicit experimental V2 branch on supplied images."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from module3_selected import _save_tier_outputs
from multimodal_ecommerce.module3_tier_v2_runtime import TierV2Predictor
from multimodal_ecommerce.segmentation import sha256_file


def main() -> None:
    """Save separate formal and supplemental outputs for an explicit V2 config."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/module3_supplement_tiers_v2/predictions"),
    )
    args = parser.parse_args()
    config_sha256 = sha256_file(args.config)
    requests = []
    seen = set()
    for path in args.images:
        image_sha256 = sha256_file(path)
        if image_sha256 in seen:
            raise ValueError("Duplicate image content in one V2 prediction request")
        seen.add(image_sha256)
        destination = args.output / (image_sha256 + ".npz")
        sidecar = args.output / "supplemental" / (image_sha256 + ".supplemental.npz")
        if any(
            p.exists() for p in (destination, destination.with_suffix(".json"), sidecar)
        ):
            raise ValueError(
                "Refusing to overwrite an existing experimental prediction"
            )
        requests.append((path, image_sha256, destination, sidecar))

    predictor = TierV2Predictor(args.config)
    try:
        for path, image_sha256, destination, sidecar in requests:
            formal, timing = predictor.predict(str(path))
            if (
                sha256_file(args.config) != config_sha256
                or sha256_file(path) != image_sha256
            ):
                raise ValueError(
                    "Experimental config or image changed during inference"
                )
            with Image.open(path) as image:
                hw = (image.height, image.width)
            destination.parent.mkdir(parents=True, exist_ok=True)
            receipt = dict(
                image_path=str(path),
                image_sha256=image_sha256,
                selection_sha256=config_sha256,
                selected_candidate=predictor.release.get("selected_candidate"),
                policy=predictor.policy,
                predictions=int(np.size(formal["labels"])),
                timing=timing,
                adoption="experiment_only",
                gt_used=False,
            )
            _save_tier_outputs(
                destination,
                sidecar,
                formal,
                predictor.last_supplemental,
                hw,
                receipt,
            )
            print("EXPERIMENTAL_V2", str(destination), flush=True)
    finally:
        predictor.close()


if __name__ == "__main__":
    main()
