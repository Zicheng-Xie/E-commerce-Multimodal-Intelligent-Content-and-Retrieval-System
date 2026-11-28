"""Current module-three release with immutable H1 and train-only score heads."""

from __future__ import annotations

import json
from pathlib import Path

from multimodal_ecommerce.ap50_head import FocusedPredictor
from multimodal_ecommerce.ap50_run import AP50Study
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.selected_segmentation import SelectedPredictor, load_selection


def read_json(path: Path | str) -> dict:
    """Read a UTF-8 JSON object from a local file.

    Args:
        path: Local JSON path.

    Returns:
        Parsed object.
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_release(path: Path) -> dict:
    """Verify either the original H1 release or the explicitly adopted score release.

    Args:
        path: Selected runtime configuration, never an evaluation manifest.

    Returns:
        Verified runtime metadata and immutable parent selection.
    """
    raw = read_json(path)
    if raw.get("schema_version") == 3:
        from multimodal_ecommerce.dress_runtime import verify_v3

        return verify_v3(raw, load_release)
    if raw.get("schema_version") == 1:
        return dict(raw, parent=load_selection(path), scoring=None)
    if (
        raw.get("schema_version") != 2
        or raw.get("selected_candidate") != "H1_AP50"
        or raw.get("effective_mask_mode") != "hq_only"
        or raw["adoption"]["basis"] != "explicit_user_acceptance"
        or raw["adoption"]["confirmation_status"] != "waived_by_user_not_run"
    ):
        raise ValueError("Invalid explicitly adopted scoring release")
    for name, expected in raw["evidence"].items():
        if sha256_file(Path(name)) != expected:
            raise ValueError("Release evidence changed: " + name)
    parent = load_selection(Path(raw["parent_selection"]))
    if parent["selected_candidate"] != "H1":
        raise ValueError("HQ-only parent required")
    bundle = read_json(raw["head_bundle"])
    spec = AP50Study(
        Path(raw["training_artifacts"]), Path(raw["training_config"])
    ).verify()
    if (
        bundle["study_sha256"] != digest(spec)
        or bundle["selection_config"] != raw["parent_selection"]
        or bundle["selection_sha256"] != sha256_file(Path(raw["parent_selection"]))
        or bundle["blend"] != 0.5
        or set(bundle["heads"]) != {"1", "2"}
        or bundle["gt_required_at_inference"]
    ):
        raise ValueError("Score bundle differs from trained H1 candidate")
    for record in bundle["heads"].values():
        if sha256_file(Path(record["path"])) != record["sha256"]:
            raise ValueError("Scoring checkpoint changed")
    return dict(raw, parent=parent, scoring=bundle)


def load_heads(release: dict) -> dict:
    """Load checked class-specific trained heads on CPU, with no fitting.

    Args:
        release: Verified runtime metadata.

    Returns:
        Category-keyed trained checkpoints.
    """
    import torch

    if not release["scoring"]:
        return {}
    heads = {}
    for category, record in release["scoring"]["heads"].items():
        path = Path(record["path"])
        if sha256_file(path) != record["sha256"]:
            raise ValueError("Scoring checkpoint changed before loading")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        settings = checkpoint["settings"]
        if (
            str(settings["category"]) != category
            or settings["seed"] != 42
            or settings["architecture"] != "mlp16"
        ):
            raise ValueError("Wrong category, architecture or fixed export seed")
        heads[category] = checkpoint
    return heads


class AdoptedPredictor:
    """Default image-only inference for the user-adopted module-three release."""

    def __init__(self, release: dict) -> None:
        """Construct the frozen segmentation chain and optional score adaptation.

        Args:
            release: Verified runtime metadata.
        """
        self.release = release
        if release.get("schema_version") == 3:
            from multimodal_ecommerce.dress_runtime import DressPredictor

            self.predictor = DressPredictor(release, load_heads(release))
            return
        self.predictor = (
            FocusedPredictor(release["parent"], load_heads(release), 0.5)
            if release["scoring"]
            else SelectedPredictor(release["parent"])
        )

    def predict(self, image_path: str) -> tuple:
        """Predict from pixels only; labels, masks and dress scores retain H1 behavior.

        Args:
            image_path: Original image pixels only.

        Returns:
            Standard prediction arrays and release-aware timing metadata.
        """
        result, timing = self.predictor.predict(image_path)
        return result, dict(
            timing,
            selected_candidate=self.release["selected_candidate"],
            scoring_applied=bool(self.release["scoring"]),
            scoring_categories=(
                [1, 2, 3]
                if self.release.get("schema_version") == 3
                else [1, 2] if self.release["scoring"] else []
            ),
        )
