"""Deferred SAM 3 image adapter: preparation is never reported as real inference."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from multimodal_ecommerce.grounded_segmentation import (
    clean_detections,
    validate_prediction,
)


def probe_sam3(config: dict) -> dict:
    """Check local prerequisites without installing, authenticating or downloading.

    Args:
        config: SAM 3 checkout revision and expected local checkpoint.

    Returns:
        Explicit environment readiness and not-run model validation status.
    """
    import torch

    reasons = []
    cuda = torch.cuda.is_available()
    installed = importlib.util.find_spec("sam3") is not None
    weights = Path(config["checkpoint_path"]).is_file()
    source = Path(config.get("source_path", ".cache/module3_grounded/sam3_source"))
    revision = None
    clean = False
    if installed and source.is_dir():
        result = subprocess.run(
            ["git", "-C", str(source), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            revision = result.stdout.strip()
            clean = (
                subprocess.run(
                    ["git", "-C", str(source), "diff", "HEAD", "--quiet", "--"],
                    capture_output=True,
                    check=False,
                ).returncode
                == 0
            )
    code_ok = bool(revision == config["revision"] and clean)
    weight_ok = False
    if weights and config.get("checkpoint_sha256"):
        from multimodal_ecommerce.segmentation import sha256_file

        weight_ok = (
            sha256_file(Path(config["checkpoint_path"])) == config["checkpoint_sha256"]
        )
    if not cuda:
        reasons.append("cuda_unavailable")
    if not installed:
        reasons.append("sam3_not_installed")
    if not weights:
        reasons.append("weights_not_available")
    if not code_ok:
        reasons.append("source_revision_unverified")
    if not weight_ok:
        reasons.append("weight_hash_unverified")
    if not config.get("enabled", False):
        reasons.append("disabled_this_round")
    return dict(
        status="prerequisites_present" if not reasons else "not_ready",
        real_model_validation="not_run",
        cuda_available=cuda,
        installed=installed,
        weights_available=weights,
        reasons=reasons,
        source_revision_verified=code_ok,
        weight_hash_verified=weight_ok,
        target_repository=config["repository"],
        target_revision=config["revision"],
        automatic_download=False,
    )


def merge_sam3(outputs: list[dict], hw: tuple[int, int], threshold: float) -> dict:
    """Convert official processor outputs to the shared original-image contract.

    Args:
        outputs: One already-copied prediction dictionary per concept prompt.
        hw: Original height and width.
        threshold: Native confidence threshold, separate from DINO's scale.

    Returns:
        Lossless instance masks, xyxy boxes, scores and coarse categories.
    """
    height, width = hw
    boxes: list[Any] = []
    scores: list[Any] = []
    labels = []
    masks: list[Any] = []
    phrases = []
    for output in outputs:
        b = np.asarray(output["boxes"], dtype=np.float32).reshape(-1, 4)
        s = np.asarray(output["scores"], dtype=np.float32).reshape(-1)
        m = np.asarray(output["masks"])
        if m.shape == (len(s), 1, height, width):
            m = m[:, 0]
        if m.shape != (len(s), height, width) or len(b) != len(s) or m.dtype != bool:
            raise ValueError("SAM 3 masks must be native bool at original dimensions")
        category = output["category_id"]
        if type(category) is not int or category not in (1, 2, 3):
            raise ValueError("Invalid SAM 3 category mapping")
        if (
            not np.isfinite(b).all()
            or not np.isfinite(s).all()
            or np.any((s < 0) | (s > 1))
        ):
            raise ValueError("Invalid native SAM 3 values")
        boxes.extend(b)
        scores.extend(s)
        masks.extend(m)
        labels.extend([category] * len(s))
        phrases.extend([output["phrase"]] * len(s))
    b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    s = np.asarray(scores, dtype=np.float32)
    c = np.asarray(labels, dtype=np.int64)
    b, s, c, keep = clean_detections(b, s, c, width, height, threshold, 0.5, 20)
    mask_array = np.asarray(masks, dtype=np.bool_).reshape(-1, height, width)
    result = dict(
        boxes=b,
        scores=s,
        labels=c,
        masks=mask_array[keep],
        leaf_category_ids=np.full(len(keep), -1, np.int64),
        trigger_phrases=np.array(phrases, dtype=str)[keep],
    )
    validate_prediction(result, hw)
    return result


class Sam3Adapter:
    """Lazy image-only adapter requiring explicit enablement and local weights."""

    def __init__(self, config: dict, aliases: list) -> None:
        """Retain setup without importing the optional model package.

        Args:
            config: Separate future GPU environment settings.
            aliases: Ordered short concept prompts and coarse categories.
        """
        self.config, self.aliases = config, aliases
        self.processor: Any = None

    def _load(self) -> None:
        status = probe_sam3(self.config)
        if status["status"] != "prerequisites_present":
            raise RuntimeError("SAM 3 not ready: " + ", ".join(status["reasons"]))
        # Imports occur only after readiness; load_from_HF=False forbids downloads.
        import torch

        builder = importlib.import_module("sam3.model_builder").build_sam3_image_model
        processor_type = importlib.import_module(
            "sam3.model.sam3_image_processor"
        ).Sam3Processor

        model = builder(
            device="cuda",
            eval_mode=True,
            checkpoint_path=self.config["checkpoint_path"],
            load_from_HF=False,
            compile=False,
        )
        model.eval().requires_grad_(False)
        self.processor = processor_type(
            model,
            device="cuda",
            confidence_threshold=self.config["confidence_threshold"],
        )
        torch.cuda.synchronize()

    def predict(self, image_path: str) -> dict:
        """Run independent short concept prompts on image pixels only.

        Args:
            image_path: RGB input image without any annotation argument.

        Returns:
            Shared coarse instance prediction arrays, after actual GPU inference.
        """
        import torch

        if self.processor is None:
            self._load()
        with Image.open(image_path) as im:
            image = im.convert("RGB")
        outputs = []
        with torch.inference_mode():
            state = self.processor.set_image(image)
            for phrase, category in self.aliases:
                self.processor.reset_all_prompts(state)
                pred = self.processor.set_text_prompt(prompt=phrase, state=state)
                outputs.append(
                    dict(
                        boxes=pred["boxes"].cpu().numpy().copy(),
                        scores=pred["scores"].cpu().numpy().copy(),
                        masks=pred["masks"].cpu().numpy().copy(),
                        category_id=category,
                        phrase=phrase,
                    )
                )
        return merge_sam3(
            outputs, (image.height, image.width), self.config["confidence_threshold"]
        )
