"""Adoption overrides policy, not historical evidence or native mask semantics."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.selected_segmentation import SelectedPredictor, load_selection


def _selection(tmp_path):
    base, evidence, config = (
        tmp_path / n for n in ("base.json", "evidence.json", "selection.json")
    )
    base.write_text(json.dumps(dict(hq_token_only=False)))
    evidence.write_text("{}")
    config.write_text(
        json.dumps(
            dict(
                selected_candidate="H1",
                effective_mask_mode="hq_only",
                base_config=str(base),
                base_config_sha256=sha256_file(base),
                evidence={str(evidence): sha256_file(evidence)},
                adoption=dict(
                    basis="explicit_user_acceptance", nine_metric_gate_passed=False
                ),
            )
        )
    )
    return config, evidence


def test_selection_preserves_failed_gate_and_original_base(tmp_path: Path) -> None:
    """Current adoption does not rewrite the failed historical nine-metric gate.

    Args:
        tmp_path: Temporary configuration and evidence directory.
    """
    config, _ = _selection(tmp_path)
    result = load_selection(config)
    assert (
        result["selected_candidate"] == "H1"
        and result["effective_mask_mode"] == "hq_only"
    )
    assert result["base"]["hq_token_only"] is False
    assert result["adoption"]["nine_metric_gate_passed"] is False


def test_changed_evidence_rejected(tmp_path: Path) -> None:
    """Changed results cannot silently remain referenced by the current selection.

    Args:
        tmp_path: Temporary configuration and evidence directory.
    """
    config, evidence = _selection(tmp_path)
    evidence.write_text('{"changed":true}')
    with pytest.raises(ValueError):
        load_selection(config)


def test_inconsistent_selected_mode_rejected(tmp_path: Path) -> None:
    """The selected name and effective native decoder mode must agree.

    Args:
        tmp_path: Temporary configuration and evidence directory.
    """
    config, _ = _selection(tmp_path)
    value = json.loads(config.read_text())
    value["effective_mask_mode"] = "sam_hq_sum"
    config.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        load_selection(config)


def test_adopted_predictor_dispatches_only_hq_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The new current runtime actually selects H1 and accepts only pixels.

    Args:
        tmp_path: Temporary image directory.
        monkeypatch: Model-free detector and decoder fixtures.
    """
    import multimodal_ecommerce.selected_segmentation as module

    image = tmp_path / "input.png"
    Image.new("RGB", (12, 8)).save(image)
    detection = dict(
        boxes=np.array([[0, 0, 12, 8]], np.float32),
        labels=np.array([1]),
        scores=np.array([0.9], np.float32),
        alias_indices=np.array([0]),
        alias_scores=np.ones((1, 10), np.float32),
        detection_seconds=1.0,
    )
    monkeypatch.setattr(
        module,
        "GroundedPredictor",
        lambda cfg: SimpleNamespace(detect=lambda im: dict(detection)),
    )

    def _segment(engine, pixels, boxes, modes):
        assert modes == ["hq_only"] and pixels.size == (12, 8)
        return {"hq_only": (np.ones((1, 8, 12), bool), np.ones(1, np.float32))}, dict(
            encoding_seconds=1.0, decode_seconds=dict(hq_only=1.0)
        )

    monkeypatch.setattr(module, "segment_modes", _segment)
    predictor = SelectedPredictor(
        dict(
            base=dict(hq_token_only=False),
            effective_mask_mode="hq_only",
            selected_candidate="H1",
        )
    )
    pred, timing = predictor.predict(str(image))
    assert pred["mask_mode_code"].item() == 1
    assert timing["selected_candidate"] == "H1"
    assert list(inspect.signature(SelectedPredictor.predict).parameters) == [
        "self",
        "image_path",
    ]
