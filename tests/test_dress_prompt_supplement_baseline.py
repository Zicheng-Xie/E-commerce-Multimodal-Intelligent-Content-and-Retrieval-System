import numpy as np
import pytest

from multimodal_ecommerce.dress_inference import atomic_json
from multimodal_ecommerce.dress_prompt_supplement_baseline import (
    ROLE,
    _paths,
    _rank_baseline,
    baseline_folder,
    load_baseline,
)
from multimodal_ecommerce.dress_protected_output import FIELDS, append_dress_supplements
from multimodal_ecommerce.grounded_segmentation import digest, save_prediction
from multimodal_ecommerce.segmentation import sha256_file


def _baseline_inputs():
    native = dict(
        labels=np.array([1, 3]),
        boxes=np.array([[0, 0, 1, 2], [1, 0, 2, 2]], dtype=np.float32),
        masks=np.array(
            [[[True, False], [True, False]], [[False, True], [False, True]]]
        ),
        scores=np.array([0.7, 0.8], dtype=np.float32),
    )
    addition = {key: native[key][:1] for key in FIELDS}
    addition.update(labels=np.array([3]), scores=np.array([0.75], dtype=np.float32))
    candidate = append_dress_supplements(native, addition, linked_baseline_indices=[0])
    candidate.update(
        verifier_probabilities=np.array([[0.75, 0.75]]),
        verifier_thresholds=np.array([0.5, 0.5]),
    )
    protocol = dict(
        thresholds=[0.5, 0.5], max_delta=0.1, max_supplements=2, box_batch_size=4
    )
    return native, candidate, protocol


def test_independent_baseline_scores_only_admitted_supplements():
    native, candidate, protocol = _baseline_inputs()
    ranked = _rank_baseline(candidate, protocol)
    np.testing.assert_array_equal(ranked["scores"][:-1], native["scores"])
    assert ranked["scores"][-1] == np.float32(0.8)
    with pytest.raises(ValueError, match="strict dual"):
        _rank_baseline(
            dict(candidate, verifier_probabilities=np.array([[0.49, 0.9]])), protocol
        )


def test_independent_baseline_load_rechecks_saved_score_from_stage_1(tmp_path):
    native, candidate, protocol = _baseline_inputs()
    directory = baseline_folder(tmp_path)
    directory.mkdir(parents=True)
    atomic_json(directory / "protocol.json", protocol)
    row = dict(image_id="validation/1", image_sha256="image-bytes", height=2, width=2)
    output, marker = _paths(tmp_path, row)
    prediction = _rank_baseline(candidate, protocol)
    marker_fields = dict(
        identity=digest(protocol),
        role=ROLE,
        image_id=row["image_id"],
        image_sha256=row["image_sha256"],
        inference_gt_used=False,
        historical_prediction_reused=False,
        conditional_calls=None,
        lora_calls=0,
        instances=2,
        candidate_supplements=1,
        baseline_calls=dict(dino=1, sam_encode=1, sam_decode=1),
    )

    def persist():
        save_prediction(output, prediction, (2, 2))
        atomic_json(marker, dict(marker_fields, prediction_sha256=sha256_file(output)))

    persist()
    recovered, baseline, _ = load_baseline(tmp_path, row)
    for key in FIELDS:
        assert recovered[key].tobytes() == native[key].tobytes()
    np.testing.assert_array_equal(baseline["scores"], prediction["scores"])
    prediction["scores"][-1] = 0.99
    persist()
    with pytest.raises(ValueError, match="Stage 1 reranking"):
        load_baseline(tmp_path, row)
