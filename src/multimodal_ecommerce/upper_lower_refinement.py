"""Image-only, original-box native HQ refinement after a protected U2 output."""

from pathlib import Path
import time

import numpy as np
from PIL import Image

from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.dress_joint_refinement import refine
from multimodal_ecommerce.grounded_scoring import NativeSegmenter
from multimodal_ecommerce.segmentation import sha256_file


def apply_masks(prediction, ids, refined):
    """Scores, boxes, labels, order, count and every dress byte stay unchanged."""
    ids = np.asarray(ids)
    masks = np.asarray(refined)
    labels = np.asarray(prediction["labels"])
    if (
        ids.ndim != 1
        or not np.issubdtype(ids.dtype, np.integer)
        or len(np.unique(ids)) != len(ids)
        or np.any(ids < 0)
        or np.any(ids >= len(labels))
        or not np.isin(labels[ids], [1, 2]).all()
        or masks.shape != prediction["masks"][ids].shape
        or masks.dtype != bool
    ):
        raise ValueError("Only aligned upper/lower masks may be replaced")
    output = dict(prediction, masks=prediction["masks"].copy())
    nonempty = masks.any(axis=(1, 2))
    output["masks"][ids[nonempty]] = masks[nonempty]
    if not np.array_equal(
        output["masks"][labels == 3], prediction["masks"][labels == 3]
    ):
        raise AssertionError("Dress masks changed")
    return output, ids[~nonempty].tolist()


class NativeUpperLowerRefiner:
    def __init__(self, config):
        self.config = config
        self.segmenter = None
        if (
            config["categories"] != [1, 2]
            or config["protected_category"] != 3
            or config["refiner"]
            != {
                "iterations": [1],
                "gamma": 4.0,
                "strength": 30.0,
                "original_box": True,
                "native_hq_only": True,
                "lora": False,
            }
            or config["device"] not in ("cpu", "mps")
        ):
            raise ValueError("Unapproved refinement or device policy")

    def native(self):
        import torch

        if self.segmenter is None:
            if self.config["device"] == "mps" and not torch.backends.mps.is_available():
                raise RuntimeError("MPS is unavailable in this process")
            native = read(self.config["native_config"])
            native.update(hq_token_only=True, threads=self.config["threads"])
            self.segmenter = NativeSegmenter(native)
            self.segmenter.sam.to(self.config["device"])
            if any("LowRank" in type(m).__name__ for m in self.segmenter.sam.modules()):
                raise ValueError("Upper/lower refinement cannot use the dress adapter")
        return self.segmenter.sam_predictor

    def predict(self, image_path, prediction):
        import torch

        started = time.perf_counter()
        checksum = sha256_file(Path(image_path))
        with Image.open(image_path) as im:
            image = np.asarray(im.convert("RGB"))
        if prediction["masks"].shape[1:] != image.shape[:2]:
            raise ValueError("Masks and original image do not align")
        ids = np.flatnonzero(np.isin(prediction["labels"], [1, 2]))
        if not len(ids):
            return dict(prediction), dict(
                image_sha256=checksum,
                actual_calls={"sam_encode": 0, "sam_decode": 0},
                ids=[],
                abstentions=[],
                prediction_gt_used=False,
                seconds=time.perf_counter() - started,
            )
        predictor = self.native()
        try:
            with torch.inference_mode():
                branches = refine(
                    predictor,
                    image,
                    prediction["masks"][ids],
                    prediction["boxes"][ids],
                    iterations=(1,),
                )
            output, abstain = apply_masks(prediction, ids, branches["R1"]["masks"])
            if sha256_file(Path(image_path)) != checksum:
                raise ValueError("Input bytes changed during refinement")
            return output, dict(
                image_sha256=checksum,
                ids=ids.tolist(),
                abstentions=abstain,
                actual_calls={
                    "sam_encode": branches["receipt"]["image_encoder_calls"],
                    "sam_decode": branches["receipt"]["mask_decoder_calls"],
                },
                original_boxes_unchanged=True,
                scores_unchanged=True,
                classes_unchanged=True,
                prediction_gt_used=False,
                native_HQ_only=True,
                adapter_loaded=False,
                device=self.config["device"],
                prompts=branches["receipt"],
                native_quality=branches["R1"]["quality"].tolist(),
                native_quality_is_not_HQ_mask_IoU=True,
                seconds=time.perf_counter() - started,
            )
        finally:
            predictor.reset_image()

    def close(self):
        self.segmenter = None
        import gc

        gc.collect()


def pilot_acceptance(summary):
    before, after = summary["R0"], summary["R1"]
    lower = all(
        after["2"][k] > before["2"][k] for k in ("best_mask_iou", "dice", "boundary_f1")
    )
    upper = all(after["1"][k] >= before["1"][k] for k in ("best_mask_iou", "dice"))
    return dict(
        passed=lower and upper and summary["protected_exact"],
        lower_all_geometry_metrics_improve=lower,
        upper_geometry_protected=upper,
        protected_exact=summary["protected_exact"],
        development_required_before_regression=True,
        large_scale_started=False,
    )
