import numpy as np
import pytest

from multimodal_ecommerce.dress_conditional_lora_capture import (
    capture_paths, commit_capture, load_capture,
)
from multimodal_ecommerce.dress_inference import atomic_json, read


def test_capture_preserves_same_box_arrays_and_measured_selective_counts(tmp_path):
    row = dict(image_id="validation/000001", image_sha256="example", height=2, width=2)
    _, record = capture_paths(tmp_path, "pilot", row)
    record.parent.mkdir(parents=True)
    protocol = dict(batch_size=4)
    atomic_json(record.parent / "protocol.json", protocol)
    before = np.array([[[True, False], [False, False]], [[False, False], [False, True]]])
    after = np.array([[[True, True], [False, False]], [[False, False], [True, True]]])
    data = dict(
        indices=np.array([0, 3]), boxes=np.array([[0, 0, 2, 2], [0, 0, 2, 2]]),
        native_masks=before, lora_masks=after, native_quality=np.array([.7, .8]),
        hem_stability=np.array([.8, .9]), hem_roi=np.array([[0, 0, 2, 2], [0, 0, 2, 2]]),
        adapted_valid=np.array([True, True]), strict_trigger=np.array([True, False]),
        strict_masks=np.stack([after[0], before[1]]), loose_trigger=np.array([True, True]), loose_masks=after,
    )
    calls = dict(dino=0, sam_encode=1, native_decode=1, lora_decode=3,
                 lora_full_decode=1, lora_strict_decode=1, lora_loose_decode=1)
    receipt = dict(calls=calls, logit_offset=1., selected_counts={"strict": 1, "loose": 2},
                   inference_gt_used=False, adapter_training_updates=0)
    commit_capture(tmp_path, "pilot", row, protocol, data, receipt)
    stored, evidence = load_capture(tmp_path, "pilot", row)
    for key in data:
        np.testing.assert_array_equal(stored[key], data[key])
    assert evidence["calls"] == calls

    altered = read(record)
    altered["calls"]["lora_strict_decode"] = 0
    atomic_json(record, altered)
    with pytest.raises(ValueError, match="capture receipt changed"):
        load_capture(tmp_path, "pilot", row)
