"""Run the explicit experimental semantic V3 branch on supplied images."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from module3_selected import _save_tier_outputs
from multimodal_ecommerce.semantic_tier_runtime import V3Predictor
from multimodal_ecommerce.segmentation import sha256_file


def main() -> None:
    """Save image-only formal, supplemental and provenance outputs for explicit V3."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/module3_semantic_tiers_v3/predictions"),
    )
    args = parser.parse_args()
    identity = sha256_file(args.config)
    requests, seen = [], set()
    for image in args.images:
        image_sha = sha256_file(image)
        if image_sha in seen:
            raise ValueError("Duplicate image content in one semantic V3 request")
        seen.add(image_sha)
        destination = args.output / (image_sha + ".npz")
        sidecar = args.output / "supplemental" / (image_sha + ".supplemental.npz")
        if any(
            p.exists() for p in (destination, destination.with_suffix(".json"), sidecar)
        ):
            raise ValueError("Refusing to overwrite an existing semantic V3 prediction")
        requests.append((image, image_sha, destination, sidecar))
    predictor = V3Predictor(args.config)
    try:
        for image, image_sha, destination, sidecar in requests:
            formal, timing = predictor.predict(image)
            if sha256_file(args.config) != identity or sha256_file(image) != image_sha:
                raise ValueError(
                    "Semantic V3 configuration or image changed during inference"
                )
            with Image.open(image) as pixels:
                hw = (pixels.height, pixels.width)
            destination.parent.mkdir(parents=True, exist_ok=True)
            receipt = dict(
                image_path=str(image),
                image_sha256=image_sha,
                selection_sha256=identity,
                policy=predictor.policy,
                predictions=int(np.size(formal["labels"])),
                timing=timing,
                adoption="experiment_only",
                gt_used=False,
            )
            _save_tier_outputs(
                destination, sidecar, formal, predictor.last_supplemental, hw, receipt
            )
            print("EXPERIMENTAL_SEMANTIC_V3", str(destination), flush=True)
    finally:
        predictor.close()


if __name__ == "__main__":
    main()
