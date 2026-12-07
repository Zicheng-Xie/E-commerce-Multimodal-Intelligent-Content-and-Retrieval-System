from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from multimodal_ecommerce.dress_guard_prompt import (
    PHRASES, IsolatedDressProbe, load_prompt_record, save_prompt_record,
)
from multimodal_ecommerce.dress_inference import atomic_json
from multimodal_ecommerce.grounded_prompt import PromptGroundedPredictor


def test_isolated_prompt_shared_native_encode_and_verified_receipt(tmp_path, monkeypatch):
    image = tmp_path / "input.png"
    Image.new("RGB", (24, 24)).save(image)
    masks = np.zeros((2, 24, 24), dtype=bool)
    masks[0, 2:11, 4:14] = True
    masks[1, 11:20, 4:14] = True
    baseline = dict(
        boxes=np.array([[4, 2, 14, 11], [4, 11, 14, 20]], dtype=np.float32),
        labels=np.array([1, 2]), scores=np.array([.8, .8]), masks=masks,
    )
    calls = dict(dino=0, sam_encode=0, sam_decode=0)
    captions = []

    def tokenize(caption, **_):
        return dict(input_ids=list(range(len(caption))),
                    offset_mapping=[(j, j+1) for j in range(len(caption))])

    def detect(detector, _image):
        calls["dino"] += 1
        captions.append(detector.prompt)
        scores = np.array([.8, .8, .39], dtype=np.float32)
        return dict(
            boxes=np.array([[4, 2, 14, 20], [4, 2, 14, 11], [4, 2, 14, 20]], dtype=np.float32),
            labels=np.array([3, 3, 3]), scores=scores, alias_indices=np.zeros(3, dtype=np.int64),
            alias_scores=scores[:, None], detection_seconds=0.0,
        )

    def set_image(_):
        calls["sam_encode"] += 1

    def decode(boxes, **kwargs):
        assert kwargs["hq_token_only"]
        calls["sam_decode"] += 1
        assert len(boxes) == 1
        return torch.from_numpy(masks.any(0)[None, None]), torch.ones(1, 1), None

    native = SimpleNamespace(
        set_image=set_image, predict_torch=decode, reset_image=lambda: None,
        transform=SimpleNamespace(apply_boxes_torch=lambda t, _: t),
    )
    base = {"box_batch_size": 4}
    engine = SimpleNamespace(
        processor=SimpleNamespace(tokenizer=tokenize), dino=SimpleNamespace(config=SimpleNamespace(max_text_len=256)),
        config=base, sam_predictor=native, prompt="baseline unchanged",
    )
    monkeypatch.setattr(PromptGroundedPredictor, "detect", detect)
    probe = IsolatedDressProbe(base, predictor=SimpleNamespace(engine=engine), calls=calls)
    result, receipt = probe.predict(image, baseline)
    assert captions == [p + "." for p in PHRASES]
    assert engine.prompt == "baseline unchanged"
    assert receipt["calls"] == dict(dino=3, sam_encode=1, sam_decode=3)
    assert [a["decoded_instances"] for a in receipt["arms"].values()] == [1, 1, 1]
    assert [a["eligible_indices"] for a in receipt["arms"].values()] == [[0], [0], [0]]

    row = dict(image_id="validation/000001", image_sha256="image", width=24, height=24)
    atomic_json(tmp_path / "protocol.json", dict(identity="frozen", base=base, phrases=list(PHRASES)))
    save_prompt_record(tmp_path, row, "frozen", result, receipt)
    loaded, saved = load_prompt_record(tmp_path, row)
    assert saved["calls"] == receipt["calls"]
    assert all(np.array_equal(loaded[p]["masks"], result[p]["masks"]) for p in PHRASES)
    with pytest.raises(ValueError, match="source changed"):
        load_prompt_record(tmp_path, dict(row, image_sha256="wrong"))


def test_isolated_prompt_no_trial_when_recovery_does_not_trigger(tmp_path):
    baseline = dict(
        boxes=np.zeros((0, 4)), labels=np.zeros(0, dtype=np.int64), scores=np.zeros(0),
        masks=np.zeros((0, 24, 24), dtype=bool),
    )
    probe = IsolatedDressProbe({"box_batch_size": 4})
    result, receipt = probe.predict(tmp_path / "intentionally_missing.png", baseline)
    assert result == {}
    assert receipt["calls"] == dict(dino=0, sam_encode=0, sam_decode=0)
    assert probe.predictor is None
