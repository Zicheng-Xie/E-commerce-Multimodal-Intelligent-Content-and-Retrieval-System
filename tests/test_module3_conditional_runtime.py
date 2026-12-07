from threading import Lock
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from multimodal_ecommerce import module3_conditional_runtime as runtime


class _Guard:
    def __init__(self, quality):
        self.quality = quality
        self.labels = np.array([1, 3, 2])
        self.boxes = np.tile([0., 0., 3., 3.], (3, 1)).astype(np.float32)
        self.logits = torch.ones((3, 1, 3, 3)) * .5
        self.logits[1, 0, 2, :] = 2.
        self.native = SimpleNamespace(model=SimpleNamespace(mask_threshold=0.),
                                      predict_torch=self.decode)
        self.predictor = SimpleNamespace(engine=SimpleNamespace(detect=self.detect, sam_predictor=self.native))
        self.requests = []
        self.closed = False

    def detect(self, _image):
        return dict(labels=self.labels, boxes=self.boxes)

    def decode(self, *, return_logits=False, **_kwargs):
        self.requests.append(return_logits)
        values = self.logits if return_logits else self.logits > 0
        return values, torch.tensor([[.8], [self.quality], [.99]]), None

    def __call__(self, image):
        engine = self.predictor.engine
        detection = engine.detect(image)
        masks, _, _ = self.native.predict_torch(
            boxes=torch.as_tensor(detection["boxes"]), hq_token_only=True, multimask_output=False,
        )
        assert masks.dtype == torch.bool
        base = dict(detection, masks=masks[:, 0].numpy(), scores=np.array([.9, .8, .7], dtype=np.float32))
        current = {k: np.concatenate((v, v[:1])) for k, v in base.items()}
        current["labels"][-1] = 3
        current["is_supplement"] = np.array([False, False, False, True])
        self.current = current
        return base, current, current, dict(baseline_calls=dict(dino=1, sam_encode=1, sam_decode=1))

    def close(self):
        self.closed = True


def _predictor(monkeypatch, quality, adapted_logit):
    predictor = runtime.ConditionalGuardPredictor.__new__(runtime.ConditionalGuardPredictor)
    predictor.infer = _Guard(quality)
    predictor.adapter_sha256 = "adapter-hash"
    predictor.batch_size = 4
    predictor._decoder = None
    predictor._lock = Lock()
    predictor._closed = False
    monkeypatch.setattr(runtime, "snapshot_embedding", lambda _: (None, None, (3, 3), (3, 3)))
    monkeypatch.setattr(runtime, "frozen_decoder", lambda _: torch.nn.Identity())

    def decode(_sam, decoder, cached, boxes):
        assert cached[-1] == (3, 3)
        assert len(boxes) == 1
        return decoder(torch.ones((len(boxes), 3, 3)) * adapted_logit)

    monkeypatch.setattr(runtime, "decode", decode)
    return predictor


def test_runtime_reuses_native_encoding_and_preserves_supplements(monkeypatch):
    predictor = _predictor(monkeypatch, .9, 1.)

    def decode(_sam, decoder, cached, boxes):
        assert cached[-1] == (3, 3)
        assert len(boxes) == 1
        return decoder(torch.tensor([[[-1., 1., 1.], [1., 1., 1.], [1., 1., 1.]]]))

    monkeypatch.setattr(runtime, "decode", decode)
    result, receipt = predictor.predict("image.jpg")
    assert predictor.infer.requests == [True]
    assert receipt["baseline_calls"] == dict(dino=1, sam_encode=1, sam_decode=1)
    details = receipt["conditional_lora"]
    assert (details["triggered"], details["applied"], details["decoder_batches"]) == (1, 1, 1)
    assert details["instances"][0]["index"] == 1
    assert not result["masks"][1, 0, 0]
    previous = predictor.infer.current
    for key in previous.keys() - {"masks"}:
        np.testing.assert_array_equal(result[key], previous[key])
    np.testing.assert_array_equal(result["masks"][[0, 2, 3]], previous["masks"][[0, 2, 3]])
    assert predictor.infer.native.predict_torch == predictor.infer.decode


@pytest.mark.parametrize(("quality", "logit", "triggered"), [(.99, 1., 0), (.9, -1., 1), (.9, np.nan, 1)])
def test_runtime_invalid_or_untriggered_masks_keep_guard_output(monkeypatch, quality, logit, triggered):
    predictor = _predictor(monkeypatch, quality, logit)
    result, receipt = predictor.predict("image.jpg")
    assert result is predictor.infer.current
    details = receipt["conditional_lora"]
    assert (details["triggered"], details["applied"], details["decoder_batches"]) == (triggered, 0, triggered)
    if not triggered:
        assert predictor._decoder is None
    predictor.close()
    assert predictor.infer.closed
    with pytest.raises(RuntimeError, match="closed"):
        predictor.predict("image.jpg")


def test_runtime_recovers_original_decode_method_after_fault(monkeypatch):
    predictor = _predictor(monkeypatch, .9, 1.)
    infer = predictor.infer

    def fail(*_args, **_kwargs):
        raise RuntimeError("fault")

    monkeypatch.setattr(runtime, "hem_stability", fail)
    with pytest.raises(RuntimeError, match="fault"):
        predictor.predict("image.jpg")
    assert infer.native.predict_torch == infer.decode
    assert infer.predictor.engine.detect == infer.detect
    assert infer.inputs is None
