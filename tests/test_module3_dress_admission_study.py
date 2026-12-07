import numpy as np
import pytest
from PIL import Image

from multimodal_ecommerce import dress_admission_study as study
from multimodal_ecommerce.dress_inference import atomic_json
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.segmentation import sha256_file


def test_cached_training_embeddings_keep_local_index_on_uncached_proposals(tmp_path):
    image = tmp_path / "image.png"
    Image.new("RGB", (2, 2)).save(image)
    directory = tmp_path / "train_features"
    directory.mkdir()
    path = directory / "train_000001.npz"
    np.savez(path, features=np.array([[.1, .2], [.5, .6]], dtype=np.float32))
    atomic_json(path.with_suffix(".json"), dict(
        identity="train-view", image_sha256="same-source", ids=[0, 3], sha256=sha256_file(path),
    ))
    data = study.AdmissionInputs.__new__(study.AdmissionInputs)
    data.train_roots = (tmp_path,)
    data.train_identities = ("train-view",)

    def encode(index, _, masks, boxes):
        assert index == 0
        assert len(masks) == 1
        np.testing.assert_array_equal(boxes[0], [0, 0, 2, 2])
        return np.array([[.3, .4]], dtype=np.float32)

    data._encode = encode
    row = dict(image_id="train/000001", image_sha256="same-source", image_path=str(image))
    raw = dict(masks=np.ones((4, 2, 2), dtype=bool),
               boxes=np.array([[0, 0, 1, 1], [0, 0, 2, 2], [1, 0, 2, 1], [0, 0, 1, 2]]))
    actual = data._train_view(row, raw, np.array([0, 1, 3]), 0)
    np.testing.assert_array_equal(actual, np.array([[.1, .2], [.3, .4], [.5, .6]], dtype=np.float32))


def test_full_calibration_pool_uses_unchanged_native_masks(tmp_path, monkeypatch):
    row = dict(image_id="validation/000001", image_sha256="prior")
    previous = dict(instances=1, prediction_sha256="existing-prediction")
    old = dict(labels=np.array([1, 3]), boxes=np.array([[0, 0, 1, 1], [0, 0, 1, 1]]),
               masks=np.ones((2, 1, 1), dtype=bool), scores=np.array([.8, .6]),
               is_supplement=np.array([False, True]), verifier_probabilities=np.array([[.85, .9]]),
               verifier_thresholds=np.array([.5, .5]))
    monkeypatch.setattr(study, "load_capture", lambda *_: (old, previous))
    path, receipt = study.capture_paths(tmp_path, "calibration", row)
    path.parent.mkdir(parents=True)
    np.savez(path, raw_scores=np.array([.92]), alias_scores=np.ones((1, 10)),
             indices=np.array([0]), probabilities=np.array([[.85, .9]]),
             geometry=np.ones((1, 36)), shape_features=np.ones((1, 16)),
             head_pass=np.array([[True, True]]), head_allow=np.array([[True, False]]),
             scores=np.array([.6]))
    protocol = dict(case="fixture")
    atomic_json(path.parent / "protocol.json", protocol)
    atomic_json(receipt, dict(
        **row, identity=digest(protocol), rank_prediction_sha256="existing-prediction",
        inference_gt_used=False, sha256=sha256_file(path),
    ))
    candidate = study.calibration_row(tmp_path, row)
    np.testing.assert_array_equal(candidate.base["masks"], old["masks"][:1])
    np.testing.assert_array_equal(candidate.legacy["scores"], old["scores"])
    np.testing.assert_array_equal(candidate.raw["scores"], [.92])
    np.testing.assert_array_equal(candidate.strict_first, [True])
    np.testing.assert_array_equal(candidate.strict_second, [False])
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="input changed"):
        study.calibration_row(tmp_path, row)


def test_confirmation_cache_preserves_native_scores_and_complete_proposals(tmp_path, monkeypatch):
    from multimodal_ecommerce import dress_admission_confirmation as fresh

    row = dict(image_id="validation/000001", image_sha256="art", split="validation", height=1, width=1)
    base = dict(labels=np.array([1]), boxes=np.array([[0., 0., 1., 1.]]), masks=np.ones((1, 1, 1), dtype=bool),
                scores=np.array([.7]), original_detection_scores=np.array([.91]))
    legacy = {key: np.concatenate((base[key], base[key]), axis=0) for key in ("boxes", "masks")}
    legacy.update(labels=np.array([1, 3]), scores=np.array([.7, .42]), is_supplement=np.array([False, True]))
    item = study.AdmissionImage(
        row=row, base=base, raw=dict(base, scores=base["original_detection_scores"]),
        indices=np.array([0]), geometry=np.ones((1, 36)), shape_features=np.ones((1, 16)),
        probabilities=np.array([[.7, .8]]), legacy=legacy, head_pass=np.array([[True, True]]),
        head_allow=np.array([[True, True]]), scores=np.array([.42]),
    )
    frozen = {"guard_recipe": {"contain": True}}
    origin = dict(baseline_calls=dict(dino=1), visual_calls={})
    paths, marker = fresh.output_paths(tmp_path, row)
    marker.parent.mkdir(parents=True)
    atomic_json(marker.parent / "protocol.json", frozen)
    monkeypatch.setattr(fresh, "_verify_calls", lambda *_: None)
    fresh.save_confirmation(tmp_path, row, item, origin, frozen, None)
    recovered = fresh.load_confirmation(tmp_path, row)
    np.testing.assert_array_equal(recovered.base["scores"], [.7])
    np.testing.assert_array_equal(recovered.raw["scores"], [.91])
    np.testing.assert_array_equal(recovered.scores, [.42])
    np.testing.assert_array_equal(recovered.legacy["masks"], legacy["masks"])
    paths["features"].write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact changed"):
        fresh.load_confirmation(tmp_path, row)
