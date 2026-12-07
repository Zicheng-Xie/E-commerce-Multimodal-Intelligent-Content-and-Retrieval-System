import numpy as np
import pytest

from multimodal_ecommerce.dress_inference import atomic_json
from multimodal_ecommerce.dress_rank_capture import (
    _paths, load_capture, prepare_manifests, retained_probabilities,
)
from multimodal_ecommerce.grounded_segmentation import digest, iter_rows, save_prediction
from multimodal_ecommerce.segmentation import sha256_file


def test_fresh_rank_lists_exclude_prior_ids_and_hashes_and_detect_tampering(tmp_path, monkeypatch):
    from multimodal_ecommerce import dress_rank_capture as capture

    official = tmp_path / "official.jsonl"
    historical = tmp_path / "historical.jsonl"
    monkeypatch.setattr(capture, "OFFICIAL_VALIDATION", official)
    monkeypatch.setattr(capture, "COUNT", 1)
    monkeypatch.setattr(capture, "_historical_paths", lambda _: [historical])
    base = dict(split="validation", eligible=True)
    capture._write_rows(historical, [dict(image_id="validation/000002", image_sha256="excluded")])
    capture._write_rows(official, [
        dict(base, image_id="validation/000001", image_sha256="first"),
        dict(base, image_id="validation/000002", image_sha256="new-copy"),
        dict(base, image_id="validation/000003", image_sha256="excluded"),
        dict(base, image_id="validation/000004", image_sha256="second"),
        dict(base, image_id="test/000001", image_sha256="test", split="test"),
    ])
    metadata = prepare_manifests(tmp_path)
    assert metadata == prepare_manifests(tmp_path)
    manifests = [tmp_path / "subsets" / f"{k}.jsonl" for k in metadata["subsets"]]
    all_rows = [row["image_sha256"] for path in manifests for row in iter_rows(path)]
    assert set(all_rows) == {"first", "second"}
    manifests[0].write_text("{}\n")
    with pytest.raises(ValueError, match="sealed"):
        prepare_manifests(tmp_path)


def test_two_head_confidence_alignment_uses_ancestry_after_containment():
    candidate = dict(linked_baseline_indices=np.array([-1, -1, 5, 1]),
                     is_supplement=np.array([False, False, True, True]))
    pre_gate = np.array([[.8, .7], [.4, .3], [.9, .95]])
    np.testing.assert_array_equal(retained_probabilities(candidate, [1, 3, 5], pre_gate), pre_gate[[2, 0]])
    with pytest.raises(ValueError, match="lacks its original dual probabilities"):
        retained_probabilities(candidate, [1, 3, 4], pre_gate)
    candidate["is_supplement"][:] = False
    assert retained_probabilities(candidate, [], np.empty((0, 2))).shape == (0, 2)


def test_fresh_candidate_load_binds_scores_to_an_image_only_receipt(tmp_path):
    role = "calibration"
    row = dict(image_id="validation/000001", image_sha256="abc")
    pred, receipt = _paths(tmp_path, role, row)
    pred.parent.mkdir(parents=True)
    protocol = {"role": role}
    atomic_json(pred.parent / "protocol.json", protocol)
    save_prediction(pred, dict(
        labels=np.array([1, 3]), scores=np.array([.6, .3]),
        boxes=np.array([[0, 0, 1, 1], [0, 0, 1, 1]]), masks=np.ones((2, 1, 1), dtype=bool),
        is_supplement=np.array([False, True]), verifier_probabilities=np.array([[.8, .9]]),
        verifier_thresholds=np.array([.7, .8]),
    ), (1, 1))
    source = dict(
        capture_identity=digest(protocol), **row, inference_gt_used=False,
        baseline_calls=dict(dino=1, sam_encode=1, sam_decode=1),
        candidate_supplements=1, prediction_sha256=sha256_file(pred),
    )
    atomic_json(receipt, source)
    prediction, evidence = load_capture(tmp_path, role, row)
    assert evidence == source
    np.testing.assert_array_equal(prediction["verifier_probabilities"], [[.8, .9]])
    atomic_json(receipt, dict(source, inference_gt_used=True))
    with pytest.raises(ValueError, match="Capture receipt"):
        load_capture(tmp_path, role, row)
