"""Frozen cohort validation, cached feature identity and train-only GT pairing."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import module3_semantic_v3_data as cohorts
import module3_semantic_v3_features as features
from multimodal_ecommerce.dress_inference import atomic_json
from multimodal_ecommerce.segmentation import sha256_file


def data_object(tmp_path):
    value = cohorts.Data.__new__(cohorts.Data)
    value.root = tmp_path
    value._rows = {}
    return value


def write_rows(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in values))


@pytest.mark.parametrize(
    "role,split",
    [
        ("train", "train"),
        ("calibration", "train"),
        ("mining", "train"),
        ("development", "validation"),
        ("image_confirmation", "validation"),
    ],
)
def test_cohort_split_and_image_identity_are_checked(
    tmp_path, monkeypatch, role, split
):
    monkeypatch.setitem(cohorts.COUNTS, role, 2)
    data = data_object(tmp_path)
    manifest = tmp_path / f"{role}.jsonl"
    rows = [
        dict(image_id="a", image_sha256="sha-a", split=split),
        dict(image_id="b", image_sha256="sha-b", split=split),
    ]
    write_rows(manifest, rows)
    data.manifest = lambda _: manifest
    assert data.rows(role) == rows
    # A new Data object must verify bytes even when an earlier object cached rows.
    for replacement in (
        [rows[0]],
        [rows[0], dict(rows[1], image_id="a")],
        [rows[0], dict(rows[1], image_sha256="sha-a")],
        [rows[0], dict(rows[1], split="test")],
    ):
        write_rows(manifest, replacement)
        data._rows = {}
        with pytest.raises(ValueError, match="Frozen semantic cohort changed"):
            data.rows(role)


def test_official_test_cannot_be_loaded_as_an_experiment_role(tmp_path):
    data = data_object(tmp_path)
    with pytest.raises(ValueError, match="Unsupported semantic study role"):
        data.rows("test")


def test_explicit_product_group_never_opens_annotation():
    assert (
        cohorts.product_group({"pair_id": 73, "annotation_path": "nonexistent"}) == 73
    )


def test_legacy_product_group_is_loaded_only_after_annotation_hash_verification(
    tmp_path,
):
    annotation = tmp_path / "annotation.json"
    atomic_json(annotation, {"pair_id": 73, "item1": {"category_id": 10}})
    row = dict(
        annotation_path=str(annotation), annotation_sha256=sha256_file(annotation)
    )
    assert cohorts.product_group(row) == 73
    atomic_json(annotation, {"pair_id": 99})
    with pytest.raises(ValueError, match="annotation bytes changed"):
        cohorts.product_group(row)


class FakeEncoder:
    identity = {"model": "frozen-fake", "weights_sha256": "weights"}

    def __init__(self):
        self.calls = []

    def text_bank(self):
        return dict(
            text_sha256="text-bank",
            groups=["a"] * 6,
            texts=["dress"],
            short=np.ones((6, 2)),
            box=np.ones((6, 2)),
            long=np.ones((6, 2)),
        )

    def encode(self, image_path, masks, boxes, cached_fg=None):
        self.calls.append(
            dict(
                image_path=image_path,
                masks=masks.copy(),
                boxes=boxes.copy(),
                cached_fg=None if cached_fg is None else cached_fg.copy(),
            )
        )
        count = len(masks)
        scores = np.tile(
            np.array([0.1, 0.2, 0.7, 0.3, 0.0, 0.1], np.float32), (count, 1)
        )
        return dict(
            features=np.ones((count, 2304), np.float32),
            scores=scores,
            margin=np.full(count, 0.4, np.float32),
            roi_boxes=boxes.copy(),
            cached_fg_reused=cached_fg is not None,
            cache_parity={"verified": True},
        )

    def close(self):
        pass


def feature_fixture(tmp_path, monkeypatch, role="train"):
    config = tmp_path / "configuration.json"
    atomic_json(config, {"frozen": True})
    monkeypatch.setattr(features, "CONFIG", config)
    row = dict(image_id=f"{role}/1", image_path="image-only.png")
    record = dict(
        image_id=row["image_id"],
        candidate_ids=[0, 1, 2],
        targets=[3, 1, 3],
        mask_ious=[[0.8], [0.74], [0.9]],
    )
    vectors = {"x": np.ones((3, 2596), np.float32)}
    prediction = {
        "masks": np.ones((3, 4, 4), bool),
        "boxes": np.tile(np.array([0, 0, 4, 4], np.float32), (3, 1)),
    }
    data = SimpleNamespace(
        root=tmp_path,
        catalog=lambda _: None,
        records=lambda _: [record],
        rows=lambda _: [row],
        load=lambda *_: (prediction, vectors, None, None, None, None, None),
    )
    collector = features.Features(data)
    encoder = FakeEncoder()
    collector.encoder = encoder
    monkeypatch.setattr(features, "mapped_row", lambda value: value)
    monkeypatch.setattr(
        features,
        "gt_arrays",
        lambda _: (
            np.array([3]),
            np.ones((1, 4, 4), bool),
            np.array([[0, 0, 4, 4]], np.float32),
        ),
    )
    return collector, encoder, record


def test_only_train_candidates_above_iou_threshold_receive_paired_gt_features(
    tmp_path, monkeypatch
):
    collector, encoder, row = feature_fixture(tmp_path, monkeypatch)
    summary = collector.collect("train")
    value = collector.load("train", row)
    assert summary["paired_rows"] == 2
    assert len(encoder.calls) == 2
    assert encoder.calls[0]["cached_fg"].shape == (3, 1536)
    assert encoder.calls[1]["cached_fg"] is None
    assert np.isfinite(value["paired_gt_features"][[0, 2]]).all()
    assert np.isnan(value["paired_gt_features"][1]).all()
    assert np.isnan(value["paired_gt_logits"][1]).all()
    assert value["paired_gt_logits"].shape == (3, 2)
    before = len(encoder.calls)
    assert collector.collect("train") == summary
    assert len(encoder.calls) == before


@pytest.mark.parametrize("role", ["train", "development"])
def test_empty_candidate_legacy_vectors_collect_and_resume_without_gt(
    tmp_path, monkeypatch, role
):
    """Legacy captures store no feature columns when no regions were detected."""
    collector, encoder, row = feature_fixture(tmp_path, monkeypatch, role)
    row.update(candidate_ids=[], targets=[], mask_ious=[])
    prediction = dict(
        masks=np.empty((0, 4, 4), bool), boxes=np.empty((0, 4), np.float32)
    )
    legacy_vectors = {"x": np.empty((0, 0), np.float32)}
    collector.data.load = lambda *_: (
        prediction,
        legacy_vectors,
        None,
        None,
        None,
        None,
        None,
    )
    monkeypatch.setattr(
        features,
        "gt_arrays",
        lambda _: pytest.fail("Empty candidates must not trigger GT encoding"),
    )
    result = collector.collect(role)
    stored = collector.load(role, row)
    assert result["images"] == 1
    assert result["regions"] == result["paired_rows"] == result["cached_regions"] == 0
    assert len(encoder.calls) == 1
    assert encoder.calls[0]["cached_fg"].shape == (0, 1536)
    assert stored["ids"].shape == (0,)
    assert stored["features"].shape == stored["paired_gt_features"].shape == (0, 2304)
    assert stored["scores"].shape == (0, 6)
    assert stored["margin"].shape == (0,)
    assert stored["base_logits"].shape == stored["paired_gt_logits"].shape == (0, 2)
    assert stored["roi_boxes"].shape == (0, 4)
    assert collector.collect(role) == result
    assert len(encoder.calls) == 1


@pytest.mark.parametrize(
    "role", ["calibration", "development", "formal", "image_confirmation"]
)
def test_nontraining_features_never_encode_gt_even_with_high_overlap(
    tmp_path, monkeypatch, role
):
    collector, encoder, row = feature_fixture(tmp_path, monkeypatch, role)
    monkeypatch.setattr(
        features,
        "gt_arrays",
        lambda _: pytest.fail("GT must not enter nontraining encoder calls"),
    )
    summary = collector.collect(role)
    value = collector.load(role, row)
    assert summary["paired_rows"] == 0
    assert len(encoder.calls) == 1
    assert np.isnan(value["paired_gt_features"]).all()
    assert np.isnan(value["paired_gt_logits"]).all()


@pytest.mark.parametrize("change", ["record", "file", "protocol"])
def test_feature_load_refuses_rebound_record_bytes_or_protocol(
    tmp_path, monkeypatch, change
):
    collector, _, row = feature_fixture(tmp_path, monkeypatch)
    collector.collect("train")
    changed = deepcopy(row)
    if change == "record":
        changed["candidate_ids"] = [2, 1, 0]
    elif change == "file":
        path, _ = collector.paths("train", row["image_id"])
        path.write_bytes(path.read_bytes() + b"altered")
    else:
        atomic_json(tmp_path / "feature_protocol.json", {"different": "encoder"})
    with pytest.raises(ValueError, match="Semantic feature evidence changed"):
        collector.load("train", changed)


def test_feature_protocol_rejects_config_or_text_bank_drift(tmp_path, monkeypatch):
    collector, encoder, _ = feature_fixture(tmp_path, monkeypatch)
    collector.prepare()
    encoder.identity = {"model": "different-model"}
    with pytest.raises(ValueError, match="encoder protocol changed"):
        collector.prepare()


def test_base_logits_keep_dress_column_and_compete_against_all_five_negatives():
    scores = np.array(
        [[0.1, 0.2, 0.6, 0.8, 0.3, 0.4], [0.7, 0.2, 0.9, 0.1, 0.3, 0.4]], np.float32
    )
    np.testing.assert_allclose(
        features.base_logits(scores), np.array([[60, 80], [90, 70]], np.float32)
    )
    assert features.base_logits(np.empty((0, 6), np.float32)).shape == (0, 2)
    with pytest.raises(ValueError, match="six aligned semantic groups"):
        features.base_logits(scores[:, :5])


def test_catalog_reuse_checks_frozen_release_and_output_bytes(tmp_path, monkeypatch):
    data = data_object(tmp_path)
    config, manifest, baseline = [
        tmp_path / name for name in ("config.json", "manifest.jsonl", "baseline.json")
    ]
    for path in (config, manifest, baseline):
        path.write_text("{}")
    monkeypatch.setattr(cohorts, "CONFIG", config)
    data.params = {"baseline_release": str(baseline)}
    data.manifest = lambda _: manifest
    directory = tmp_path / "catalog"
    directory.mkdir()
    output = directory / "development.jsonl"
    output.write_text("{}\n")
    identity = dict(
        config_sha256=sha256_file(config),
        manifest_sha256=sha256_file(manifest),
        source_sha256=sha256_file(Path(cohorts.__file__)),
        baseline_sha256=sha256_file(baseline),
    )
    saved = dict(identity=identity, sha256=sha256_file(output))
    atomic_json(directory / "development.json", saved)
    assert data.catalog("development") == saved
    baseline.write_text('{"release":"changed"}')
    with pytest.raises(ValueError, match="catalog identity changed"):
        data.catalog("development")
