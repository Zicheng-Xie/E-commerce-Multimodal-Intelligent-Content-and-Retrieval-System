"""Regression coverage for raw replay, isolated labels and deferred SAM 3."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

import multimodal_ecommerce.grounded_scoring as scoring
from multimodal_ecommerce.grounded_scoring import (
    CachedScoringPredictor,
    RawDetector,
    aggregate,
    detections,
    validate_raw,
)
from multimodal_ecommerce.grounded_scoring_run import ScoringStudy, _immutable
from multimodal_ecommerce.grounded_segmentation import save_prediction
from multimodal_ecommerce.sam3_adapter import Sam3Adapter, merge_sam3, probe_sam3
from multimodal_ecommerce.segmentation import sha256_file

ALIASES = [["tank top", 1], ["pants", 2], ["dress", 3]]
SLOTS = [[1, 2], [4], [6]]
BASE = dict(box_threshold=0.25, nms_threshold=0.5, max_detections=20)


def _raw() -> dict:
    logits = np.full((900, 256), -np.inf, np.float32)
    logits[:, :8] = -20
    logits[0, [1, 2, 4]] = [3, -6, 1]
    logits[1, 6] = 3
    boxes = np.tile([0, 0, 3, 4], (900, 1)).astype(np.float32)
    boxes[1] = [1, 0, 4, 4]
    return dict(
        logits=logits,
        boxes=boxes,
        query_ids=np.arange(900),
        input_ids=np.arange(8),
        offsets=np.zeros((8, 2), np.int64),
        width=np.array(7),
        height=np.array(5),
    )


def test_normalized_positive_map_matches_official_matrix_formula() -> None:
    """The whole-phrase aggregation preserves normalization and epsilon."""
    raw = _raw()
    observed = aggregate(raw["logits"], SLOTS, ALIASES, "span_normalized")
    weights = torch.zeros((3, 256), dtype=torch.float32)
    for i, ids in enumerate(SLOTS):
        weights[i, ids] = 1
    weights = weights / (weights.sum(-1)[:, None] + 1e-6)
    expected = (weights @ torch.from_numpy(raw["logits"]).sigmoid().T).T
    np.testing.assert_array_equal(observed[3], expected.numpy())
    assert aggregate(raw["logits"], SLOTS, ALIASES, "max_token")[1][0] == 1
    assert observed[1][0] == 2


@pytest.mark.parametrize("policy", ["max_token", "span_normalized"])
def test_single_token_scores_and_no_padding_leak(policy: str) -> None:
    """Only complete phrase tokens participate; padding negative infinity is valid.

    Args:
        policy: A supported scoring control.
    """
    raw = _raw()
    validate_raw(raw, SLOTS)
    result = aggregate(raw["logits"], [[4], [6]], ALIASES[1:], policy)
    expected = torch.from_numpy(raw["logits"][:, [4, 6]]).sigmoid().numpy()
    if policy == "span_normalized":
        expected = expected / np.float32(1 + 1e-6)
    np.testing.assert_array_equal(result[3], expected)


@pytest.mark.parametrize(
    "kind", ["missing", "truncated", "nonfinite", "shape", "query_ids"]
)
def test_bad_raw_and_spans_are_rejected(kind: str) -> None:
    """Corrupt or incomplete detector inputs cannot become empty predictions.

    Args:
        kind: Corruption to inject.
    """
    raw = _raw()
    if kind == "missing":
        with pytest.raises(ValueError):
            aggregate(raw["logits"], [[], [4], [6]], ALIASES, "span_normalized")
    elif kind == "truncated":
        with pytest.raises(ValueError):
            aggregate(raw["logits"], [[256], [4], [6]], ALIASES, "span_normalized")
    else:
        if kind == "nonfinite":
            raw["logits"][0, 1] = np.nan
        elif kind == "shape":
            raw["boxes"] = raw["boxes"][:1]
        else:
            raw["query_ids"][0] = 8
        with pytest.raises(ValueError):
            validate_raw(raw, SLOTS)


def _predictor(tmp_path: Path, empty_reference: bool = False) -> CachedScoringPredictor:
    raw = _raw()
    image = tmp_path / "image.png"
    Image.new("RGB", (7, 5), "white").save(image)
    raw_dir = tmp_path / "raw"
    ref_dir = tmp_path / "reference"
    raw_dir.mkdir()
    ref_dir.mkdir()
    np.savez_compressed(raw_dir / "validation_1.npz", **raw)
    pred = detections(raw, ALIASES, SLOTS, BASE, "max_token")
    n = 0 if empty_reference else len(pred["labels"])
    reference = {k: v[:n] for k, v in pred.items()}
    reference.update(
        masks=np.ones((n, 5, 7), bool),
        sam_quality=np.full(n, 0.9, np.float32),
        leaf_category_ids=np.full(n, -1, np.int64),
    )
    save_prediction(ref_dir / "validation_1.npz", reference, (5, 7))
    row = dict(
        image_id="validation/1",
        image_sha256=sha256_file(image),
        raw_sha256=sha256_file(raw_dir / "validation_1.npz"),
        reference_sha256=sha256_file(ref_dir / "validation_1.npz"),
    )
    return CachedScoringPredictor(
        dict(base=BASE, raw=str(raw_dir), reference=str(ref_dir), slots=SLOTS),
        {str(image): row},
        ALIASES,
    )


def test_exact_mask_reuse_allows_changed_class_without_new_sam(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Identical boxes reuse masks even if the corrected class is different.

    Args:
        tmp_path: Test storage.
        monkeypatch: Constructor interception.
    """
    predictor = _predictor(tmp_path)

    def _forbidden(*args: object) -> None:
        raise AssertionError("Unexpected segmentation")

    monkeypatch.setattr(scoring, "NativeSegmenter", _forbidden)
    pred, timing = predictor.predict(str(tmp_path / "image.png"))
    assert timing["new_mask_count"] == 0 and pred["mask_reused"].all()
    assert 2 in pred["labels"] and np.all(pred["masks"])


def test_new_boxes_require_actual_segmenter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing reference regions are generated rather than silently fabricated.

    Args:
        tmp_path: Test storage.
        monkeypatch: Test-only native segmenter injection.
    """
    predictor = _predictor(tmp_path, True)
    calls = []

    class Fake:
        """Test-only native segmenter output fixture."""

        def __init__(self, *args: object) -> None:
            """Accept the loader's settings.

            Args:
                args: Ignored test configuration.
            """
            pass

        def segment(self, image: Image.Image, boxes: np.ndarray) -> tuple:
            """Return fixture masks for the requested boxes.

            Args:
                image: Input pixel dimensions.
                boxes: New original-image boxes.

            Returns:
                Fixture masks, quality and timing.
            """
            calls.append(len(boxes))
            return (
                np.zeros((len(boxes), image.height, image.width), bool),
                np.ones(len(boxes), np.float32),
                0.1,
            )

    monkeypatch.setattr(scoring, "NativeSegmenter", Fake)
    pred, timing = predictor.predict(str(tmp_path / "image.png"))
    assert (
        calls == [2] and timing["new_mask_count"] == 2 and not pred["mask_reused"].any()
    )


@pytest.mark.parametrize(
    "file", ["image.png", "raw/validation_1.npz", "reference/validation_1.npz"]
)
def test_changed_reuse_inputs_fail(tmp_path: Path, file: str) -> None:
    """Every reused image, raw score file and mask is checksum-bound.

    Args:
        tmp_path: Test storage.
        file: Input to corrupt.
    """
    predictor = _predictor(tmp_path)
    (tmp_path / file).write_bytes(b"changed")
    with pytest.raises(ValueError):
        predictor.predict(str(tmp_path / "image.png"))


def test_real_prediction_signatures_accept_only_pixels() -> None:
    """Neither predictor API accepts ground-truth annotations."""
    for cls in (RawDetector, CachedScoringPredictor, Sam3Adapter):
        assert list(inspect.signature(cls.predict).parameters) == ["self", "image_path"]


def test_sam3_contract_empty_and_multi_instance() -> None:
    """The optional backend preserves original coordinates and native bool masks."""
    empty = merge_sam3([], (5, 7), 0.5)
    assert empty["masks"].shape == (0, 5, 7)
    outputs: list[dict[str, Any]] = [
        dict(
            boxes=np.array([[0, 0, 3, 4], [3, 0, 6, 4]]),
            scores=np.array([0.8, 0.9]),
            masks=np.ones((2, 1, 5, 7), bool),
            category_id=1,
            phrase="shirt",
        )
    ]
    result = merge_sam3(outputs, (5, 7), 0.5)
    assert len(result["labels"]) == 2 and np.all(result["leaf_category_ids"] == -1)
    outputs[0]["masks"] = outputs[0]["masks"].astype(float)
    with pytest.raises(ValueError):
        merge_sam3(outputs, (5, 7), 0.5)


def test_sam3_probe_and_disabled_prediction_never_claim_model_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unavailable GPU and weights are explicit; model imports/downloads do not run.

    Args:
        tmp_path: Missing checkpoint location.
        monkeypatch: Deterministic CPU-only probe.
    """
    cfg = dict(
        repository="official",
        revision="pinned",
        checkpoint_path=str(tmp_path / "missing.pt"),
        confidence_threshold=0.5,
        enabled=False,
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    readiness = probe_sam3(cfg)
    assert (
        readiness["status"] == "not_ready"
        and readiness["real_model_validation"] == "not_run"
    )
    with pytest.raises(RuntimeError, match="not ready"):
        Sam3Adapter(cfg, ALIASES).predict("not-opened.jpg")


def test_frozen_protocol_change_is_refused(tmp_path: Path) -> None:
    """Changing a policy cannot reuse a cache under its old identity.

    Args:
        tmp_path: Test storage.
    """
    path = tmp_path / "protocol.json"
    _immutable(path, {"policy": "max"})
    with pytest.raises(ValueError):
        _immutable(path, {"policy": "normalized"})


def test_raw_resume_validates_history_without_reloading_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A completed raw extraction is replayed without another detector forward.

    Args:
        tmp_path: Test storage.
        monkeypatch: Test-only detector and input integrity fixture.
    """
    import multimodal_ecommerce.grounded_scoring_run as runner
    import multimodal_ecommerce.grounded_segmentation as historical

    study = ScoringStudy(tmp_path, Path("unused"))
    spec = dict(base_config=BASE)
    rows = [
        dict(
            image_id=f"validation/{i}",
            image_path=str(i),
            image_sha256=f"image{i}",
            annotation_sha256=f"ann{i}",
        )
        for i in range(6)
    ]
    raw = _raw()
    calls = []

    class Fake:
        """Test-only detector that records image calls."""

        def __init__(self, *args: object) -> None:
            """Accept the loader's settings.

            Args:
                args: Ignored test configuration.
            """
            pass

        def predict(self, path: str) -> tuple:
            """Return raw fixture output without reading labels.

            Args:
                path: Input image identifier.

            Returns:
                Raw detector arrays and fixture timing.
            """
            calls.append(path)
            return raw, 0.1

    monkeypatch.setattr(
        study, "_tokens", lambda family: (ALIASES, "text", SLOTS, list(range(8)))
    )
    monkeypatch.setattr(
        study,
        "_reference",
        lambda *args: detections(raw, ALIASES, SLOTS, BASE, "max_token"),
    )
    monkeypatch.setattr(historical, "verify_input", lambda row: None)
    monkeypatch.setattr(runner, "RawDetector", Fake)
    study._extract(spec, "B0", rows)
    study._extract(spec, "B0", rows)
    assert calls == [str(i) for i in range(6)]
    assert (
        json.loads((tmp_path / "raw/B0/parity_first5.json").read_text())["status"]
        == "passed"
    )
    p = tmp_path / "raw/B0/predictions/validation_0.npz"
    p.write_bytes(b"bad")
    with pytest.raises(ValueError, match="corrupted"):
        study._extract(spec, "B0", rows)
