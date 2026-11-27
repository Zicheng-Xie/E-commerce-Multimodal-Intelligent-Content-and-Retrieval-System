"""Mask-mode isolation, strict gates, held-out data and real cache recovery."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from multimodal_ecommerce.mask_mode import (
    HistoricalModePredictor,
    PairedModePredictor,
    nine_gate,
    segment_modes,
    select_development,
)
from multimodal_ecommerce.mask_mode_analysis import paired_bootstrap
from multimodal_ecommerce.mask_mode_pairs import _same_detection, paired_run
from multimodal_ecommerce.segmentation import sha256_file


def _row(index=0, category=1):
    return dict(
        image_id=f"validation/{index}",
        split="validation",
        image_sha256=str(index),
        eligible=True,
        objects=[dict(category_id=category)],
    )


def _settings(count=3):
    return dict(
        selection_namespace="module3-mask-mode-v1:",
        new_development_images=count,
        minimum_gt_per_class=0,
    )


def _metrics(value=0.4):
    return dict(
        mean_ap=value,
        per_class={
            str(c): {k: value for k in ("ap", "ap50", "ap75")} for c in (1, 2, 3)
        },
    )


def test_hash_selection_and_excluded_pixel_duplicates() -> None:
    """Selection is stable and excludes known IDs plus identical image hashes."""
    rows = [_row(i) for i in range(12)]
    rows[1]["image_sha256"] = rows[0]["image_sha256"]
    a = select_development(rows, [rows[0]], _settings())
    b = select_development(list(reversed(rows)), [rows[0]], _settings())
    assert a == b
    assert not {r["image_id"] for r in a} & {rows[0]["image_id"], rows[1]["image_id"]}
    assert all(
        r["objects"] == rows[int(r["image_id"].split("/")[1])]["objects"] for r in a
    )


def test_test_split_and_insufficient_coverage_rejected() -> None:
    """Official test and category-poor selections never enter the experiment."""
    rows = [_row(i) for i in range(6)]
    rows[0]["split"] = "test"
    with pytest.raises(ValueError):
        select_development(rows, [], _settings())
    rows[0]["split"] = "validation"
    cfg = dict(_settings(), minimum_gt_per_class=1)
    with pytest.raises(ValueError):
        select_development(rows, [], cfg)


def test_nine_gate_uses_unrounded_strict_deltas() -> None:
    """Equal or slightly negative metrics cannot pass a rounded winner table."""
    baseline = _metrics()
    assert not nine_gate(baseline, _metrics())["quick_continue"]
    candidate = _metrics(0.42)
    assert nine_gate(baseline, candidate)["passed"]
    candidate["per_class"]["2"]["ap75"] = 0.4 - 1e-12
    assert nine_gate(baseline, candidate)["status"] == "partial_gain"
    assert not nine_gate(baseline, candidate)["passed"]
    assert not nine_gate(baseline, _metrics(0.401))["passed"]


def test_explicit_mode_reaches_native_decoder_and_shares_encoding() -> None:
    """Changing the mode changes the decoder flag without an extra image encode."""
    import torch

    class Predictor:
        """Record native decoder flags with deterministic synthetic masks."""

        def __init__(self) -> None:
            """Initialize counters and a geometry-preserving transform."""
            self.flags: list[bool] = []
            self.encodes, self.resets = 0, 0
            self.transform = SimpleNamespace(apply_boxes_torch=lambda boxes, hw: boxes)

        def set_image(self, image: np.ndarray) -> None:
            """Record one image encoding.

            Args:
                image: Synthetic RGB pixels.
            """
            self.encodes += 1

        def reset_image(self) -> None:
            """Record release of image features."""
            self.resets += 1

        def predict_torch(self, **kwargs: Any) -> tuple:
            """Return masks selected by the explicit native flag.

            Args:
                kwargs: Native decoder inputs with boxes and mode.

            Returns:
                Synthetic masks, quality and unused low-resolution output.
            """
            flag = kwargs["hq_token_only"]
            self.flags.append(flag)
            assert kwargs["multimask_output"] is False
            return (
                torch.full((len(kwargs["boxes"]), 1, 8, 12), flag, dtype=torch.bool),
                torch.ones((len(kwargs["boxes"]), 1)),
                None,
            )

    predictor = Predictor()
    engine = SimpleNamespace(config=dict(box_batch_size=4), sam_predictor=predictor)
    boxes = np.array([[0, 0, 12, 8]], np.float32)
    values, _ = segment_modes(
        engine, Image.new("RGB", (12, 8)), boxes, ["sam_hq_sum", "hq_only"]
    )
    assert (
        predictor.flags == [False, True] and predictor.encodes == predictor.resets == 1
    )
    assert not values["sam_hq_sum"][0].any() and values["hq_only"][0].all()
    before = predictor.encodes
    empty, _ = segment_modes(engine, Image.new("RGB", (12, 8)), boxes[:0], ["hq_only"])
    assert empty["hq_only"][0].shape == (0, 8, 12) and predictor.encodes == before
    with pytest.raises(ValueError):
        segment_modes(engine, Image.new("RGB", (12, 8)), boxes, ["unknown"])


def test_pixel_only_api_and_geometry_drift() -> None:
    """Prediction APIs have no target input and reject altered detection arrays."""
    for cls in (HistoricalModePredictor, PairedModePredictor):
        assert list(inspect.signature(cls.predict).parameters) == ["self", "image_path"]
    a = {
        k: np.array([1])
        for k in ("boxes", "scores", "labels", "alias_indices", "alias_scores")
    }
    _same_detection(a, dict(a))
    with pytest.raises(ValueError):
        _same_detection(a, dict(a, scores=np.array([0.9])))


def test_paired_bootstrap_order_and_reproducibility() -> None:
    """Repeated paired sampling gives exact zero for identical predictions."""
    rows = [
        dict(image_id=str(c), gt_labels=[c], labels=[c], scores=[0.9], mask_ious=[[1]])
        for c in (1, 2, 3)
    ]
    cfg = dict(bootstrap_repetitions=4, bootstrap_seed=42)
    result = paired_bootstrap(rows, rows, cfg)
    assert result == paired_bootstrap(rows, rows, cfg)
    assert all(r["interval95"] == [0.0, 0.0] for r in result["intervals"].values())
    with pytest.raises(ValueError):
        paired_bootstrap(rows, list(reversed(rows)), cfg)


def test_committed_pairs_resume_and_partial_pair_preserves_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Complete pairs skip models; partial pairs retain the existing byte stream.

    Args:
        tmp_path: Isolated temporary artifact directory.
        monkeypatch: Overrides model identity to use synthetic fixtures only.
    """
    import multimodal_ecommerce.mask_mode_pairs as module

    monkeypatch.setattr(
        module,
        "run_identity",
        lambda cfg, manifest, backend: dict(subset_sha256=sha256_file(manifest)),
    )
    image, annotation = tmp_path / "image.png", tmp_path / "annotation.json"
    Image.new("RGB", (8, 8)).save(image)
    annotation.write_text("{}")
    row = dict(
        _row(),
        image_path=str(image),
        annotation_path=str(annotation),
        image_sha256=sha256_file(image),
        annotation_sha256=sha256_file(annotation),
        width=8,
        height=8,
    )
    subset = tmp_path / "subsets/development.jsonl"
    subset.parent.mkdir()
    subset.write_text(json.dumps(row) + "\n")
    spec = dict(
        base_config={}, config=dict(mask_modes={"B0": "sam_hq_sum", "H1": "hq_only"})
    )

    class Fake:
        """Paired pixel-only fixture that never receives targets."""

        def predict(self, path: str) -> tuple:
            """Return committed-pair fixtures.

            Args:
                path: Expected source image.

            Returns:
                Mode-specific masks and shared timing metadata.
            """
            assert path == str(image)
            pred = dict(
                boxes=np.array([[0, 0, 8, 8]], np.float32),
                labels=np.array([1]),
                scores=np.array([0.9], np.float32),
                alias_indices=np.array([0]),
                alias_scores=np.ones((1, 10), np.float32),
                sam_quality=np.ones(1, np.float32),
                leaf_category_ids=np.array([-1]),
            )
            results = {
                c: dict(
                    pred, masks=np.full((1, 8, 8), bool(i)), mask_mode_code=np.array(i)
                )
                for i, c in enumerate(("B0", "H1"))
            }
            return results, dict(
                shared_detection_seconds=1.0,
                encoding_seconds=1.0,
                decode_seconds=dict(sam_hq_sum=1.0, hq_only=1.0),
                pair_total_seconds=4.0,
            )

    paired_run(tmp_path, spec, lambda config: Fake())
    b0 = tmp_path / "development/B0/predictions/validation_0.npz"
    fingerprint = sha256_file(b0)

    def forbidden(config: dict) -> None:
        """Fail if complete-cache resumption constructs a model.

        Args:
            config: Unused frozen model settings.
        """
        raise AssertionError("Complete-cache resume instantiated a model")

    paired_run(tmp_path, spec, forbidden)
    h1 = tmp_path / "development/H1/predictions/validation_0.npz"
    h1.unlink()
    h1.with_suffix(".json").unlink()
    paired_run(tmp_path, spec, lambda config: Fake())
    assert sha256_file(b0) == fingerprint
    with pytest.raises(ValueError):
        paired_run(tmp_path, dict(spec, config=dict(mode="changed")), forbidden)
    h1.write_bytes(b"broken")
    with pytest.raises(ValueError):
        paired_run(tmp_path, spec, forbidden)
