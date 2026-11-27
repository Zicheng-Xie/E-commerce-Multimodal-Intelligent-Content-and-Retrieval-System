import inspect
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from multimodal_ecommerce.grounded_segmentation import (
    LEAF_TO_TOP,
    TOP_NAMES,
    ALIASES,
    PROMPT,
    mapped_row,
    select_validation,
    save_prediction,
    load_prediction,
    clean_detections,
    choose_alias_scores,
    alias_token_indices,
    GroundedPredictor,
    resume_record,
    digest,
    dump,
    file_bundle_identity,
    run_identity,
)
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.instance_accumulator import InstanceAccumulator
from module3_grounded import same_class_matches, bbox_overlaps


def pred(n=2):
    return dict(
        labels=np.array([1, 2][:n], dtype=np.int64),
        boxes=np.tile([0, 0, 3, 4], (n, 1)).astype("float32"),
        scores=np.full(n, 0.8, dtype="float32"),
        masks=np.ones((n, 5, 7), dtype=bool),
        leaf_category_ids=np.full(n, -1),
    )


def test_taxonomy_complete_and_does_not_merge_same_top_instances():
    assert set(LEAF_TO_TOP) == set(range(1, 14))
    row = dict(split="validation", objects=[dict(category_id=c) for c in range(1, 14)])
    result = mapped_row(row)
    assert len(result["objects"]) == 13
    assert [r["category_id"] for r in result["objects"]] == [1] * 6 + [2] * 3 + [3] * 4
    assert [r["category_id"] for r in row["objects"]] == list(range(1, 14))
    with pytest.raises(ValueError):
        mapped_row(dict(row, split="test"))


def test_fixed_selection_uses_only_validation_and_excludes_old_development():
    rows = [
        dict(
            image_id=f"validation/{i}",
            split="validation",
            objects=[dict(category_id=i + 1)],
        )
        for i in range(13)
    ]
    other = [dict(r, image_id=r["image_id"] + "-old") for r in rows]
    excluded = {r["image_id"] for r in other}
    a = select_validation(rows + other, excluded, 13)
    assert a == select_validation(list(reversed(rows + other)), excluded, 13)
    assert not ({r["image_id"] for r in a} & excluded)
    with pytest.raises(ValueError):
        select_validation(rows, excluded, 14)


@pytest.mark.parametrize("n", [0, 1, 2])
def test_bitpacked_masks_roundtrip_native_shape(tmp_path, n):
    p = pred(n)
    p["masks"] = np.arange(n * 5 * 7).reshape(n, 5, 7) % 3 == 0
    path = tmp_path / "p.npz"
    save_prediction(path, p, (5, 7))
    r = load_prediction(path)
    for key in p:
        assert np.array_equal(p[key], r[key])
    assert r["masks"].dtype == np.bool_


def test_prediction_invalid_coordinates_and_sizes_are_rejected(tmp_path):
    p = pred()
    p["boxes"][0, 2] = 8
    with pytest.raises(ValueError, match="box"):
        save_prediction(tmp_path / "p.npz", p, (5, 7))
    p = pred()
    p["masks"] = np.ones((2, 3, 3), bool)
    with pytest.raises(ValueError, match="shape"):
        save_prediction(tmp_path / "p.npz", p, (5, 7))


def test_nms_preserves_cross_class_conflicts_and_stable_score_order():
    b = np.array(
        [
            [-1, -1, 20, 20],
            [0, 0, 10, 10],
            [0, 0, 10, 10],
            [0, 0, 0, 0],
            [0, 0, np.nan, 1],
        ]
    )
    _, scores, labels, keep = clean_detections(
        b, np.array([0.9, 0.8, 0.7, 0.99, 0.99]), np.array([1, 1, 2, 1, 1]), 10, 10
    )
    assert keep.tolist() == [0, 2] and labels.tolist() == [1, 2]
    assert list(scores) == [0.9, 0.7]
    assert clean_detections(np.empty((0, 4)), np.array([]), np.array([]), 10, 10)[
        0
    ].shape == (0, 4)


def test_alias_scores_ignore_special_and_punctuation_logits():
    logits = torch.full((2, 30), -20.0)
    slots = [[i + 2] for i in range(10)]
    logits[:, 0] = 100  # special token must not determine a class
    logits[0, slots[1]] = 3
    logits[1, slots[9]] = 4
    score, labels, alias, _ = choose_alias_scores(logits, slots)
    assert labels.tolist() == [1, 3] and alias.tolist() == [1, 9]
    assert torch.all(score > 0.9)


def test_public_predictor_does_not_accept_annotations_or_gt():
    assert list(inspect.signature(GroundedPredictor.predict).parameters) == [
        "self",
        "image_path",
    ]
    assert len(ALIASES) == 10 and PROMPT.endswith(".")


def test_resume_rejects_protocol_and_corrupted_predictions(tmp_path):
    row = dict(
        image_id="validation/1", image_sha256="image", annotation_sha256="annotation"
    )
    path = tmp_path / "validation_1.npz"
    save_prediction(path, pred(), (5, 7))
    receipt = dict(
        identity_sha256="cfg",
        image_sha256="image",
        annotation_sha256="annotation",
        prediction_sha256=sha256_file(path),
    )
    dump(path.with_suffix(".json"), receipt)
    assert resume_record(tmp_path, row, "cfg") == receipt
    with pytest.raises(ValueError, match="identity"):
        resume_record(tmp_path, row, "changed")
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="corrupt"):
        resume_record(tmp_path, row, "cfg")


def test_top_level_perfect_replay_and_negative_cases():
    masks = np.eye(3, dtype=bool).reshape(3, 1, 3)
    gt = np.array([1, 2, 3])
    a = InstanceAccumulator()
    a.update(
        dict(
            gt_labels=gt,
            gt_masks=masks,
            labels=gt,
            masks=masks,
            scores=np.array([0.9, 0.8, 0.7]),
        )
    )
    assert a.compute()["mask_map"] == a.compute()["mask_ap50"] == 1
    assert np.array_equal(same_class_matches(a.images[0]), np.ones(3))
    a = InstanceAccumulator()
    a.update(
        dict(
            gt_labels=gt,
            gt_masks=masks,
            labels=np.array([2, 1]),
            masks=masks[:2],
            scores=np.array([0.9, 0.8]),
        )
    )
    assert a.compute()["mask_map"] == 0
    assert not same_class_matches(a.images[0]).any()
    assert bbox_overlaps(np.empty((0, 4)), np.ones((3, 4))).shape == (0, 3)


def test_identity_roundtrip_can_resume_after_json_serialization(tmp_path, monkeypatch):
    import multimodal_ecommerce.grounded_segmentation as g

    manifest = tmp_path / "rows.jsonl"
    manifest.write_text("example")
    monkeypatch.setattr(
        g, "file_bundle_identity", lambda _: {"files": {}, "revision": "pinned"}
    )
    identity = run_identity(dict(dino_path="d", sam_path="s"), manifest, "grounded")
    path = tmp_path / "protocol.json"
    dump(path, dict(identity=identity))
    decoded = json.loads(path.read_text())["identity"]
    assert decoded == identity
    assert digest(decoded) == digest(identity)


def test_asset_identity_rejects_changed_source_and_weight(tmp_path):
    import hashlib

    source = tmp_path / "source.py"
    source.write_bytes(b"original source")
    value = source.read_bytes()
    weight = tmp_path / "weights.bin"
    weight.write_bytes(b"weight bytes")
    metadata = dict(
        files={weight.name: sha256_file(weight)},
        source_dir=str(tmp_path),
        source_files={
            source.name: hashlib.sha1(
                b"blob " + str(len(value)).encode() + b"\0" + value
            ).hexdigest()
        },
    )
    dump(tmp_path / "assets.json", metadata)
    assert file_bundle_identity(tmp_path) == metadata
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Upstream source"):
        file_bundle_identity(tmp_path)
    source.write_bytes(value)
    weight.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        file_bundle_identity(tmp_path)


def test_pipeline_does_not_accept_partial_or_other_image_count(tmp_path):
    from module3_grounded_pipeline import complete

    assert not complete(tmp_path, 5000)
    dump(tmp_path / "run_summary.json", dict(status="completed", processed_images=30))
    assert not complete(tmp_path, 5000)
    assert complete(tmp_path, 30)
    dump(
        tmp_path / "run_summary.json", dict(status="incomplete", processed_images=5000)
    )
    assert not complete(tmp_path, 5000)
