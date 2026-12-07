from types import SimpleNamespace

import numpy as np
import pytest

from multimodal_ecommerce.dress_inference import atomic_json
from multimodal_ecommerce.dress_prompt_supplement_capture import (
    CAPTION, PHRASES, PromptSupplementCapture, capture_paths, expected_calls, load_capture,
)
from multimodal_ecommerce.dress_quality import BranchPredictor
from multimodal_ecommerce.grounded_segmentation import digest, save_prediction
from multimodal_ecommerce.segmentation import sha256_file


def test_one_actual_detector_call_for_an_image_without_proposals(monkeypatch):
    engine = PromptSupplementCapture.__new__(PromptSupplementCapture)
    engine.engine = SimpleNamespace(config={"box_batch_size": 4})
    engine.calls = {"dino": 3, "sam_encode": 7, "sam_decode": 14}

    def without_dress(self, path, branches):
        assert path == "image-only.jpg"
        assert branches == ("G0",)
        assert self.calls == {"dino": 0, "sam_encode": 0, "sam_decode": 0}
        self.calls["dino"] += 1
        result = {"labels": np.empty(0, dtype=np.int64), "alias_indices": np.empty(0, dtype=np.int64)}
        return {"G0": result}, {}

    monkeypatch.setattr(BranchPredictor, "predict", without_dress)
    result, receipt = engine.predict("image-only.jpg")
    assert result["phrases"].shape == (0,)
    assert receipt["caption"] == "long dress. one-piece gown. short dress."
    assert receipt["calls"] == expected_calls(0, 4)


def test_capture_receipt_binds_one_caption_hq_masks_and_source_image(tmp_path):
    row = dict(image_id="validation/000024", image_sha256="image-byte-hash", height=1, width=1)
    path, marker = capture_paths(tmp_path, "development", row)
    marker.parent.mkdir(parents=True)
    protocol = dict(config={"max_detections": 20, "box_batch_size": 4})
    atomic_json(marker.parent / "protocol.json", protocol)
    boxes = np.array([[0., 0., 1., 1.]], dtype=np.float32)
    prediction = dict(
        labels=np.array([3]), scores=np.array([.8], dtype=np.float32), boxes=boxes,
        masks=np.ones((1, 1, 1), dtype=bool), alias_indices=np.array([1]), phrases=np.array([PHRASES[1]]),
        alias_scores=np.array([[.1, .8, .2]], dtype=np.float32), prompt_boxes=boxes, mask_mode_code=np.array(1),
    )
    save_prediction(path, prediction, (1, 1))
    atomic_json(marker, dict(
        identity=digest(protocol), split="development", image_id=row["image_id"], image_sha256=row["image_sha256"],
        instances=1, caption=CAPTION, calls=expected_calls(1, 4), prediction_sha256=sha256_file(path),
        inference_gt_used=False, historical_prediction_reused=False,
    ))
    restored, receipt = load_capture(tmp_path, "development", row)
    np.testing.assert_array_equal(restored["phrases"], ["one-piece gown"])
    np.testing.assert_array_equal(restored["masks"], prediction["masks"])
    atomic_json(marker, dict(receipt, calls={"dino": 2, "sam_encode": 1, "sam_decode": 1}))
    with pytest.raises(ValueError, match="receipt changed"):
        load_capture(tmp_path, "development", row)
