from types import SimpleNamespace

import numpy as np
import pytest

from multimodal_ecommerce.dress_protected_retrieval import (
    BASE_DRESS_PHRASE,
    LONG_DRESS_PHRASE,
    LongDressProbe,
    recovery_indices,
    recovery_pairs,
)


def _prediction(items, shape=(20, 20)):
    boxes = np.array([item[1] for item in items], dtype=np.float32).reshape(-1, 4)
    masks = np.zeros((len(items), *shape), dtype=bool)
    for i, (x0, y0, x1, y1) in enumerate(boxes.astype(int)):
        masks[i, y0:y1, x0:x1] = True
    return dict(
        labels=np.array([item[0] for item in items], dtype=np.int64),
        boxes=boxes,
        masks=masks,
        scores=np.array([item[2] for item in items], dtype=np.float32),
    )


_TOP = (1, (2, 2, 7, 8), 0.7)
_BOTTOM = (2, (2, 8, 7, 17), 0.7)
_DRESS = (3, (2, 2, 7, 17), 0.8)


def test_split_requires_both_parts_in_the_same_location():
    distant_bottom = (2, (12, 8, 17, 17), 0.9)
    distant_dress = (3, (10, 2, 15, 17), 0.95)
    assert recovery_pairs(_prediction([_TOP, distant_bottom])) == ()
    assert recovery_pairs(_prediction([_TOP, _BOTTOM, distant_dress])) == ((0, 1),)
    assert recovery_pairs(_prediction([_TOP, _BOTTOM, _DRESS])) == ()


def test_recovery_returns_source_mask_only_and_rejects_parts():
    baseline = _prediction([_TOP, _BOTTOM])
    long_arm = _prediction(
        [
            (3, _TOP[1], 0.95),
            _DRESS,
            (2, _DRESS[1], 0.85),
            (3, _DRESS[1], 0.20),
            (3, _DRESS[1], 0.85),
        ]
    )
    # Full-span detection box but only an upper-body mask.
    long_arm["masks"][4] = long_arm["masks"][0]
    original = [v.copy() for v in baseline.values()]
    assert recovery_indices(baseline, long_arm) == [1]
    assert all(
        np.array_equal(now, was) for now, was in zip(baseline.values(), original)
    )
    with pytest.raises(ValueError, match="same image coordinates"):
        recovery_indices(baseline, _prediction([], shape=(21, 20)))


class _ProbePredictor:
    def __init__(self, calls, fail=False):
        self.calls = calls
        self.fail = fail
        self.engine = SimpleNamespace(
            original_prompt=True, set_dress_phrase=self.set_dress_phrase
        )
        self.phrases = []

    def set_dress_phrase(self, phrase):
        self.phrases.append(phrase)
        self.engine.original_prompt = phrase == BASE_DRESS_PHRASE

    def predict(self, path, branches):
        assert not self.engine.original_prompt
        assert path == "example.jpg" and branches == ("G0",)
        if self.fail:
            raise RuntimeError("probe failed")
        for k in self.calls:
            self.calls[k] += 1
        return {"G0": _prediction([_DRESS])}, {"total_seconds": 0.2}


def test_probe_does_not_run_without_trigger_and_reports_only_its_own_calls(monkeypatch):
    from multimodal_ecommerce import ap50_head, dress_quality

    monkeypatch.setattr(ap50_head, "extract_features", lambda path, pred: np.eye(1))
    monkeypatch.setattr(dress_quality, "score_branch", lambda raw, *args: dict(raw))
    calls = dict(dino=5, sam_encode=5, sam_decode=9)
    predictor = _ProbePredictor(calls)
    probe = LongDressProbe(
        {"box_batch_size": 4}, {}, None, predictor=predictor, calls=calls
    )
    prediction, indices, receipt = probe("example.jpg", _prediction([_TOP]))
    assert prediction is None and not indices and not receipt["triggered"]
    assert receipt["calls"] == dict(dino=0, sam_encode=0, sam_decode=0)
    assert not predictor.phrases
    prediction, indices, receipt = probe("example.jpg", _prediction([_TOP, _BOTTOM]))
    assert prediction["region_features"].shape == (1, 1)
    assert indices == [0] and receipt["eligible_indices"] == indices
    assert receipt["calls"] == dict(dino=1, sam_encode=1, sam_decode=1)
    assert calls == dict(dino=6, sam_encode=6, sam_decode=10)
    assert predictor.phrases == [LONG_DRESS_PHRASE, BASE_DRESS_PHRASE]
    assert predictor.engine.original_prompt


def test_probe_restores_v4_prompt_after_failure():
    calls = dict(dino=0, sam_encode=0, sam_decode=0)
    predictor = _ProbePredictor(calls, fail=True)
    probe = LongDressProbe(
        {"box_batch_size": 4}, {}, None, predictor=predictor, calls=calls
    )
    with pytest.raises(RuntimeError, match="probe failed"):
        probe("example.jpg", _prediction([_TOP, _BOTTOM]))
    assert predictor.engine.original_prompt
