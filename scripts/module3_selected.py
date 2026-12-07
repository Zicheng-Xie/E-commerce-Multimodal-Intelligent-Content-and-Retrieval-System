"""Run current adopted module-three segmentation on supplied images."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_segmentation import dump, save_prediction
from multimodal_ecommerce.mask_mode_run import MaskModeStudy
from multimodal_ecommerce.quality_adoption_release import (
    CurrentPredictor as AdoptedPredictor,
)
from multimodal_ecommerce.quality_adoption_release import (
    load_current_release as load_release,
)
from multimodal_ecommerce.segmentation import sha256_file


def _save_tier_outputs(destination, sidecar, formal, supplemental, hw, receipt):
    from module3_grounded_prompt import exclusive

    receipt_path = destination.with_suffix(".json")
    with exclusive(destination.parent / ".locks" / destination.stem):
        if any(path.exists() for path in (destination, receipt_path, sidecar)):
            raise ValueError("Refusing to overwrite an existing selected prediction")
        with TemporaryDirectory(dir=destination.parent) as folder:
            scratch = Path(folder)
            formal_file = scratch / "formal.npz"
            supplemental_file = scratch / "supplemental.npz"
            receipt_file = scratch / "receipt.json"
            save_prediction(formal_file, formal, hw)
            save_prediction(supplemental_file, supplemental, hw)
            receipt["prediction_sha256"] = sha256_file(formal_file)
            receipt["supplemental"] = dict(
                path=str(sidecar.relative_to(destination.parent)),
                prediction_sha256=sha256_file(supplemental_file),
                predictions=int(np.size(supplemental["labels"])),
            )
            dump(receipt_file, receipt)
            sidecar.parent.mkdir(parents=True, exist_ok=True)
            supplemental_file.replace(sidecar)
            formal_file.replace(destination)
            receipt_file.replace(receipt_path)


def main() -> None:
    """Verify provenance and save lossless predictions for one or more images."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    from multimodal_ecommerce.dress_guard_release import (
        CURRENT_GUARD,
        CurrentGuardPredictor,
    )
    from multimodal_ecommerce.module3_conditional_release import (
        CONDITIONAL_KIND,
        CURRENT_CONDITIONAL,
        load_conditional_release,
    )
    from multimodal_ecommerce.module3_hard_release import CURRENT_HARD, HARD_KIND
    from multimodal_ecommerce.module3_semantic_release import (
        CURRENT_SEMANTIC,
        SEMANTIC_KIND,
        CurrentSemanticPredictor,
    )
    from multimodal_ecommerce.module3_tier_release import CURRENT_TIERS, TIERS_KIND

    config = args.config or next(
        (
            path
            for path in (
                CURRENT_SEMANTIC,
                CURRENT_TIERS,
                CURRENT_HARD,
                CURRENT_CONDITIONAL,
                CURRENT_GUARD,
            )
            if path.is_file()
        ),
        Path("configs/module3_selected_v4.json"),
    )
    kind = read(config).get("kind")
    semantic = kind == SEMANTIC_KIND
    semantic_config_sha256 = sha256_file(config) if semantic else None
    tiered = semantic or kind == TIERS_KIND
    conditional = kind == CONDITIONAL_KIND
    guard = config.resolve() == CURRENT_GUARD.resolve()
    if semantic:
        predictor = CurrentSemanticPredictor(config)
        selection = predictor.release
        output = args.output or Path(selection["artifact_root"]) / "predictions"
    elif tiered:
        from multimodal_ecommerce.module3_tier_runtime import TieredSupplementPredictor

        predictor = TieredSupplementPredictor(config)
        selection = predictor.release
        output = args.output or Path(
            "artifacts/module3_selected_supplement_tiers/predictions"
        )
    elif kind == HARD_KIND:
        from multimodal_ecommerce.module3_hard_runtime import HardVerifierPredictor

        predictor = HardVerifierPredictor(config)
        selection = predictor.release
        output = args.output or Path(
            "artifacts/module3_selected_hard_verifier/predictions"
        )
    elif conditional:
        from multimodal_ecommerce.module3_conditional_runtime import (
            ConditionalGuardPredictor,
        )

        selection, _, _ = load_conditional_release(config)
        predictor = ConditionalGuardPredictor(Path(selection["baseline_release"]))
        output = args.output or Path(
            "artifacts/module3_selected_conditional_lora/predictions"
        )
    elif guard:
        predictor = CurrentGuardPredictor(config)
        selection = predictor.release
        output = args.output or Path("artifacts/module3_selected_guard/predictions")
    else:
        selection = load_release(config)
        MaskModeStudy(
            Path("artifacts/module3_mask_mode_v1"),
            Path("configs/module3_mask_mode_v1.json"),
        ).verify()
        predictor = AdoptedPredictor(selection)
        output = args.output or Path("artifacts/module3_selected_v4/predictions")
    try:
        for path in args.images:
            image_sha = sha256_file(path)
            destination = output / (image_sha + ".npz")
            sidecar = output / "supplemental" / (image_sha + ".supplemental.npz")
            if (
                destination.exists()
                or destination.with_suffix(".json").exists()
                or (tiered and sidecar.exists())
            ):
                raise ValueError(
                    "Refusing to overwrite an existing selected prediction"
                )
            result, timing = predictor.predict(str(path))
            if semantic and (
                sha256_file(config) != semantic_config_sha256
                or sha256_file(path) != image_sha
            ):
                raise ValueError(
                    "Adopted semantic configuration or image changed during inference"
                )
            with Image.open(path) as image:
                hw = (image.height, image.width)
            destination.parent.mkdir(parents=True, exist_ok=True)
            receipt = dict(
                image_path=str(path),
                image_sha256=image_sha,
                selection_sha256=(
                    semantic_config_sha256 if semantic else sha256_file(config)
                ),
                predictions=int(np.size(result["labels"])),
                timing=timing,
                adoption=selection["adoption"],
                gt_used=False,
            )
            if tiered:
                _save_tier_outputs(
                    destination,
                    sidecar,
                    result,
                    predictor.last_supplemental,
                    hw,
                    receipt,
                )
            else:
                save_prediction(destination, result, hw)
                receipt["prediction_sha256"] = sha256_file(destination)
                dump(destination.with_suffix(".json"), receipt)
            print(
                "PREDICTED",
                selection["selected_candidate"],
                str(destination),
                flush=True,
            )
    finally:
        if tiered or kind == HARD_KIND or conditional or guard:
            predictor.close()


if __name__ == "__main__":
    main()
