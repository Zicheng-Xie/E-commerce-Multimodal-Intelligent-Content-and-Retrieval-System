"""User-adopted module-three runtime, distinct from frozen experiment decisions."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from multimodal_ecommerce.grounded_segmentation import (
    GroundedPredictor,
    validate_prediction,
)
from multimodal_ecommerce.mask_mode import MODES, segment_modes
from multimodal_ecommerce.segmentation import sha256_file


def load_selection(path: Path) -> dict:
    """Verify adopted settings and their unchanged experimental evidence.

    Args:
        path: Current selection configuration, separate from historical B0.

    Returns:
        Adopted settings and the frozen original detector/weight configuration.
    """
    selection = json.loads(path.read_text(encoding="utf-8"))
    candidate = selection["selected_candidate"]
    if candidate not in MODES or selection["effective_mask_mode"] != MODES[candidate]:
        raise ValueError("Selected candidate and effective mask mode disagree")
    files = dict(selection["evidence"])
    files[selection["base_config"]] = selection["base_config_sha256"]
    for name, expected in files.items():
        if sha256_file(Path(name)) != expected:
            raise ValueError("Selection evidence changed: " + name)
    selection["base"] = json.loads(Path(selection["base_config"]).read_text())
    return selection


class SelectedPredictor:
    """Current image-only inference using the explicitly adopted native mask mode."""

    def __init__(self, selection: dict) -> None:
        """Load original frozen models and retain the selected output mode.

        Args:
            selection: Verified adopted settings returned by load_selection.
        """
        self.selection = selection
        self.engine = GroundedPredictor(selection["base"])

    def predict(self, image_path: str) -> tuple:
        """Run one adopted output without computing an unused baseline mask.

        Args:
            image_path: Original image pixels, with no annotation input.

        Returns:
            Standard instance prediction arrays and actual standalone timing.
        """
        started = time.perf_counter()
        with Image.open(image_path) as im:
            image = im.convert("RGB")
        detection = self.engine.detect(image)
        detection_seconds = detection.pop("detection_seconds")
        mode = self.selection["effective_mask_mode"]
        values, timing = segment_modes(self.engine, image, detection["boxes"], [mode])
        masks, quality = values[mode]
        result = dict(
            detection,
            masks=masks,
            sam_quality=quality,
            leaf_category_ids=np.full(len(masks), -1, np.int64),
            mask_mode_code=np.array(int(mode == "hq_only")),
        )
        validate_prediction(result, (image.height, image.width))
        return result, dict(
            total_seconds=time.perf_counter() - started,
            detection_seconds=detection_seconds,
            encoding_seconds=timing["encoding_seconds"],
            decoding_seconds=timing["decode_seconds"][mode],
            selected_candidate=self.selection["selected_candidate"],
            effective_mask_mode=mode,
            inference_scope="standalone selected scheme; not a shared comparison",
        )
