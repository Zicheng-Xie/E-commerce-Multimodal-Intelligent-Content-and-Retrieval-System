"""Explicit score adoption, image-only runtime and unchanged historical membership."""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from multimodal_ecommerce.ap50_batch import validate_formal
from multimodal_ecommerce.ap50_batch_report import base_scores, supporting
from multimodal_ecommerce.grounded_segmentation import digest, dump
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.segmentation_release import AdoptedPredictor, load_release


def _fixture(tmp_path, monkeypatch):
    import multimodal_ecommerce.segmentation_release as module

    parent = tmp_path / "H1.json"
    parent.write_text("{}")
    checkpoint = tmp_path / "head.pt"
    checkpoint.write_bytes(b"fixed-weights")
    spec = dict(fixed="train-only")
    bundle = tmp_path / "bundle.json"
    dump(
        bundle,
        dict(
            study_sha256=digest(spec),
            selection_config=str(parent),
            selection_sha256=sha256_file(parent),
            blend=0.5,
            heads={
                c: dict(path=str(checkpoint), sha256=sha256_file(checkpoint))
                for c in ("1", "2")
            },
            gt_required_at_inference=False,
        ),
    )
    config = tmp_path / "release.json"
    dump(
        config,
        dict(
            schema_version=2,
            selected_candidate="H1_AP50",
            effective_mask_mode="hq_only",
            adoption=dict(
                basis="explicit_user_acceptance",
                confirmation_status="waived_by_user_not_run",
            ),
            evidence={
                str(parent): sha256_file(parent),
                str(bundle): sha256_file(bundle),
            },
            parent_selection=str(parent),
            head_bundle=str(bundle),
            training_artifacts="frozen-training",
            training_config="frozen-config",
        ),
    )
    monkeypatch.setattr(
        module, "load_selection", lambda p: dict(selected_candidate="H1")
    )
    monkeypatch.setattr(
        module, "AP50Study", lambda *args: SimpleNamespace(verify=lambda: spec)
    )
    return config, checkpoint


def test_explicit_adoption_keeps_confirmation_unrun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """User adoption remains distinct from unrun confirmation.

    Args:
        tmp_path: Temporary verified evidence files.
        monkeypatch: Model-free provenance fixtures.
    """
    config, _ = _fixture(tmp_path, monkeypatch)
    result = load_release(config)
    assert result["selected_candidate"] == "H1_AP50"
    assert result["adoption"]["confirmation_status"] == "waived_by_user_not_run"
    assert set(result["scoring"]["heads"]) == {"1", "2"}


def test_adopted_head_tampering_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Modified checkpoint bytes cannot remain adopted silently.

    Args:
        tmp_path: Temporary checkpoint and release files.
        monkeypatch: Model-free provenance fixtures.
    """
    config, checkpoint = _fixture(tmp_path, monkeypatch)
    checkpoint.write_bytes(b"changed-weights")
    with pytest.raises(ValueError, match="checkpoint changed"):
        load_release(config)


def test_default_predictor_applies_heads_with_image_only_interface(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default wrapper dispatches real scoring without annotation arguments.

    Args:
        monkeypatch: Pixel-only predictor stub and trained-head loader.
    """
    import multimodal_ecommerce.segmentation_release as module

    seen = []

    def _factory(parent, heads, blend):
        assert (
            parent == {"selected_candidate": "H1"}
            and blend == 0.5
            and heads == {"1": "upper", "2": "lower"}
        )

        def _predict(image):
            seen.append(image)
            return {"scores": np.array([0.7])}, {}

        return SimpleNamespace(predict=_predict)

    monkeypatch.setattr(module, "FocusedPredictor", _factory)
    monkeypatch.setattr(
        module, "load_heads", lambda release: {"1": "upper", "2": "lower"}
    )
    predictor = AdoptedPredictor(
        dict(
            parent={"selected_candidate": "H1"},
            scoring={"blend": 0.5},
            selected_candidate="H1_AP50",
        )
    )
    _, timing = predictor.predict("image.jpg")
    assert seen == ["image.jpg"] and timing["scoring_applied"]
    assert timing["selected_candidate"] == "H1_AP50"
    assert list(inspect.signature(AdoptedPredictor.predict).parameters) == [
        "self",
        "image_path",
    ]


def test_historical_membership_rejects_test_overlap_and_duplicates() -> None:
    """Historical application rejects test and altered or overlapping records."""
    row = dict(image_id="validation/1", image_sha256="one", split="validation")
    validate_formal([row], [], [], 1)
    for rows, reserved, train in (
        ([dict(row, split="test")], [], []),
        ([row, row], [], []),
        ([row], [row], []),
        ([row], [], [dict(row, image_id="train/1")]),
    ):
        with pytest.raises(ValueError):
            validate_formal(rows, reserved, train, len(rows))


def test_h1_recovery_and_geometry_metrics_ignore_global_score_scale() -> None:
    """Original-score comparison preserves the same class-local geometry."""
    row = dict(
        image_id="validation/1",
        gt_labels=[1, 3],
        labels=[1, 3],
        scores=[0.8, 0.4],
        original_scores=[0.3, 0.4],
        mask_ious=[[0.8, 0], [0, 0.9]],
        box_ious=[[0.9, 0], [0, 0.9]],
    )
    original = base_scores(row)
    assert original["scores"] == [0.3, 0.4] and row["scores"] == [0.8, 0.4]
    assert original["mask_ious"] is row["mask_ious"]
    assert supporting([row]) == supporting([original])
