"""Apply the adopted loose LoRA gate after the frozen dress guard."""

from contextlib import contextmanager
from threading import Lock
import time

import numpy as np
import torch

from multimodal_ecommerce.dress_conditional_lora import (
    LOGIT_OFFSET, LOOSE_CUTOFFS, apply_triggered_masks, hem_roi, hem_stability, trigger_mask,
)
from multimodal_ecommerce.dress_conditional_lora_capture import frozen_decoder, verified_adapter
from multimodal_ecommerce.dress_guard_edges import decode, snapshot_embedding
from multimodal_ecommerce.dress_guard_release import CURRENT_GUARD, load_guard_release
from multimodal_ecommerce.dress_guard_study import GuardFreshInference


_GUARD = dict(contain=True, whole=False, prompt=None, edge=False)


def _finite_value(value):
    return float(value) if np.isfinite(value) else None


class _NativeDressFeatures:
    """Observe the image-only G0 pass while returning its usual Boolean masks."""

    def __init__(self, engine):
        self.engine = engine
        self.sam = engine.sam_predictor
        self.threshold = float(self.sam.model.mask_threshold)
        self.labels = None
        self.offset = 0
        self.cache = None
        self.rows = {}
        self.logit_batches = 0
        self.feature_seconds = 0.

    @contextmanager
    def observe(self):
        detect, predict = self.engine.detect, self.sam.predict_torch

        def record_detections(image):
            result = detect(image)
            if self.labels is not None:
                raise ValueError("Conditional LoRA requires one original detector pass")
            self.labels = result["labels"]
            return result

        def capture_hq(*args, **kwargs):
            if (self.labels is None or kwargs.get("boxes") is None or kwargs.get("hq_token_only") is not True
                    or kwargs.get("multimask_output") is not False or kwargs.get("return_logits", False)):
                raise ValueError("Unexpected native HQ-SAM decode request")
            start = self.offset
            self.offset += len(kwargs["boxes"])
            labels = self.labels[start:self.offset]
            if len(labels) != len(kwargs["boxes"]):
                raise ValueError("Native HQ-SAM prompts do not match the original boxes")
            dress = np.flatnonzero(labels == 3)
            if not len(dress):
                return predict(*args, **kwargs)
            logits, quality, low = predict(*args, **dict(kwargs, return_logits=True))
            if logits.ndim != 4 or logits.shape[:2] != (len(labels), 1) or quality.shape != (len(labels), 1):
                raise ValueError("Native HQ arrays do not align to the original predictions")
            self.logit_batches += 1
            started = time.perf_counter()
            for relative in dress:
                raw = logits[relative, 0].detach().cpu().numpy()
                self.rows[start+int(relative)] = (
                    float(quality[relative, 0].detach().cpu()), hem_stability(raw, mask_threshold=self.threshold),
                    hem_roi(raw, self.threshold),
                )
            if self.cache is None:
                self.cache = snapshot_embedding(self.sam)
            self.feature_seconds += time.perf_counter()-started
            return logits > self.threshold, quality, low

        self.engine.detect = record_detections
        self.sam.predict_torch = capture_hq
        try:
            yield
        finally:
            self.engine.detect, self.sam.predict_torch = detect, predict

    def original_dresses(self, base, candidate):
        indices = np.flatnonzero(base["labels"] == 3)
        n = len(base["labels"])
        if (self.labels is None or self.offset != n or not np.array_equal(self.labels, base["labels"])
                or list(self.rows) != indices.tolist() or len(candidate["labels"]) < n
                or np.any(candidate["is_supplement"][:n])
                or not np.array_equal(base["labels"], candidate["labels"][:n])
                or not np.array_equal(base["boxes"], candidate["boxes"][:n])):
            raise ValueError("Native dress provenance changed before conditional LoRA")
        return indices


class ConditionalGuardPredictor:
    """Keep the active guard scores and refine only low-confidence native dress masks."""

    def __init__(self, path=CURRENT_GUARD):
        self.release, study, selection = load_guard_release(path)
        if selection["selected"] != _GUARD:
            raise ValueError("Conditional LoRA requires the unchanged containment guard")
        _, adapter = verified_adapter()
        self.adapter_sha256 = adapter["adapter_sha256"]
        self.infer = GuardFreshInference(study, selection)
        self.batch_size = study.base_config["box_batch_size"]
        self._decoder = None
        self._lock = Lock()
        self._closed = False

    @torch.inference_mode()
    def _adapt(self, features, boxes):
        shape = features.cache[-1]
        output = np.zeros((len(boxes), *shape), dtype=bool)
        valid = np.zeros(len(boxes), dtype=bool)
        calls = 0

        def count(*_):
            nonlocal calls
            calls += 1

        handle = self._decoder.register_forward_pre_hook(count)
        try:
            for first in range(0, len(boxes), self.batch_size):
                selected = slice(first, first+self.batch_size)
                logits = decode(features.sam, self._decoder, features.cache, boxes[selected]).cpu().numpy()
                if logits.shape != output[selected].shape:
                    continue
                masks = logits > features.threshold
                usable = np.isfinite(logits).all(axis=(1, 2)) & masks.any(axis=(1, 2))
                output[selected], valid[selected] = masks & usable[:, None, None], usable
        finally:
            handle.remove()
        if calls != (len(boxes)+self.batch_size-1)//self.batch_size:
            raise ValueError("Unexpected conditional decoder call count")
        return output, valid, calls

    def predict(self, path):
        with self._lock:
            if self._closed:
                raise RuntimeError("Conditional predictor is closed")
            started = time.perf_counter()
            features = _NativeDressFeatures(self.infer.predictor.engine)
            try:
                with features.observe():
                    base, _, candidate, record = self.infer(path)
                dress = features.original_dresses(base, candidate)
                quality = np.asarray([features.rows[i][0] for i in dress], dtype=np.float32)
                stability = np.asarray([features.rows[i][1] for i in dress], dtype=np.float32)
                t = time.perf_counter()
                chosen = trigger_mask(quality, stability, "and",
                                      quality_cutoff=LOOSE_CUTOFFS[0], stability_cutoff=LOOSE_CUTOFFS[1])
                trigger_seconds = time.perf_counter()-t
                ids = dress[chosen]
                setup_seconds = lora_seconds = 0.
                calls = 0
                decisions = {}
                if len(ids):
                    if self._decoder is None:
                        t = time.perf_counter()
                        self._decoder = frozen_decoder(features.sam)
                        setup_seconds = time.perf_counter()-t
                    t = time.perf_counter()
                    masks, valid, calls = self._adapt(features, candidate["boxes"][ids])
                    candidate, trace = apply_triggered_masks(
                        candidate, ids, masks, np.ones(len(ids), dtype=bool), adapted_valid=valid,
                    )
                    lora_seconds = time.perf_counter()-t
                    decisions = {v["index"]: v for v in trace}
                record["lora_calls"] = len(ids)
                record["conditional_lora"] = dict(
                    policy="loose_and_native_dress", adapter_sha256=self.adapter_sha256,
                    quality_cutoff=LOOSE_CUTOFFS[0], stability_cutoff=LOOSE_CUTOFFS[1],
                    logit_offset=LOGIT_OFFSET, native_logits_batches=features.logit_batches,
                    decoder_batches=calls, triggered=len(ids), applied=sum(d["applied"] for d in decisions.values()),
                    timing=dict(hem_features_seconds=features.feature_seconds, trigger_seconds=trigger_seconds,
                                adapter_setup_seconds=setup_seconds, lora_seconds=lora_seconds),
                    instances=[
                        dict(
                            decisions.get(int(i), dict(index=int(i), triggered=False, applied=False,
                                                       reason="not_triggered")),
                            native_quality=_finite_value(q), hem_stability=_finite_value(s),
                            hem_roi=features.rows[i][2],
                        )
                        for i, q, s in zip(dress, quality, stability, strict=True)
                    ],
                )
                record["wall_seconds"] = time.perf_counter()-started
                return candidate, record
            finally:
                features.cache = None
                self.infer.inputs = None

    def close(self):
        with self._lock:
            if not self._closed:
                self.infer.close()
                self._decoder = None
                self._closed = True
