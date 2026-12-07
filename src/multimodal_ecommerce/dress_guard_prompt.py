"""Genuine isolated-caption recovery with one native HQ-SAM encoding per image."""

from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

from multimodal_ecommerce.dress_inference import atomic_json, instrument, read
from multimodal_ecommerce.dress_protected_retrieval import (
    RecoveryConfig, recovery_indices, recovery_pairs,
)
from multimodal_ecommerce.grounded_prompt import PromptGroundedPredictor, phrase_slots
from multimodal_ecommerce.grounded_segmentation import load_prediction, save_prediction, validate_prediction
from multimodal_ecommerce.segmentation import sha256_file

PHRASES = ("dress", "one-piece dress", "long one-piece dress")
FORWARDS = ("dino", "sam_encode", "sam_decode")


def _validate_phrases(phrases):
    if not phrases or len(set(phrases)) != len(phrases) or any(p not in PHRASES for p in phrases):
        raise ValueError("Choose unique isolated dress phrases from PHRASES")


def eligible_boxes(detection, baseline, pairs, config):
    """Eliminate only boxes that cannot pass the downstream geometric rule."""
    ids = []
    for i, box in enumerate(detection["boxes"]):
        if detection["scores"][i] < config.min_long_score:
            continue
        for upper, lower in pairs:
            parts = baseline["boxes"][[upper, lower]]
            low, high = parts[:, 1].min(), parts[:, 3].max()
            if min(box[3], high) - max(box[1], low) >= config.min_span_height * (high - low):
                ids.append(i)
                break
    ids = np.asarray(ids, dtype=np.int64)
    return {key: array[ids] for key, array in detection.items()}


class IsolatedDressProbe:
    """Use the original models without changing the baseline detector's text."""

    def __init__(self, base_config, *, predictor=None, calls=None, recovery=RecoveryConfig()):
        if (predictor is None) != (calls is None):
            raise ValueError("Pass both a shared predictor and its instrumented counter")
        self.base = base_config
        self.predictor, self.calls = predictor, calls
        self.recovery = recovery
        self._detectors = {}

    def _detector(self, phrase):
        if self.predictor is None:
            from multimodal_ecommerce.dress_class_inference import DressPromptPredictor

            self.predictor = DressPromptPredictor(self.base, "dress")
            self.calls = instrument(self.predictor)
        if phrase not in self._detectors:
            e = self.predictor.engine
            aliases = ((phrase, 3),)
            caption, slots, token_ids = phrase_slots(e.processor.tokenizer, aliases, e.dino.config.max_text_len)
            # A local view shares model weights but owns one independent caption.
            self._detectors[phrase] = SimpleNamespace(
                aliases=aliases, prompt=caption, prompt_slots=slots, prompt_ids=token_ids,
                processor=e.processor, dino=e.dino, config=e.config,
            )
        return self._detectors[phrase]

    def predict(self, image_path, baseline, phrases=PHRASES):
        """Return native proposals and actual execution counts, using image data only."""
        _validate_phrases(phrases)
        pairs = recovery_pairs(baseline, self.recovery)
        receipt = dict(
            pairs=[list(pair) for pair in pairs], triggered=bool(pairs), arms={},
            calls=dict.fromkeys(FORWARDS, 0), wall_seconds=0.0,
        )
        if not pairs:
            return {}, receipt

        import torch

        started = time.perf_counter()
        with Image.open(image_path) as opened:
            image = opened.convert("RGB")
        dimensions = (image.height, image.width)
        if baseline["masks"].shape[1:] != dimensions:
            raise ValueError("Baseline coordinates differ from the model input")
        self._detector(phrases[0])
        initial = dict(self.calls)
        predictions = {}
        for phrase in phrases:
            detector = self._detector(phrase)
            raw = PromptGroundedPredictor.detect(detector, image)
            detection_seconds = raw.pop("detection_seconds")
            predictions[phrase] = eligible_boxes(raw, baseline, pairs, self.recovery)
            receipt["arms"][phrase] = dict(
                caption=detector.prompt, detector_instances=len(raw["labels"]),
                decoded_instances=len(predictions[phrase]["labels"]),
                detection_seconds=detection_seconds,
            )

        native = self.predictor.engine.sam_predictor
        batch_size = self.base["box_batch_size"]
        encoding = any(len(raw["labels"]) for raw in predictions.values())
        try:
            with torch.inference_mode():
                if encoding:
                    native.set_image(np.asarray(image))
                for phrase, raw in predictions.items():
                    n = len(raw["labels"])
                    masks = np.zeros((n, *dimensions), dtype=bool)
                    qualities = np.zeros(n, dtype=np.float32)
                    if n:
                        transformed = native.transform.apply_boxes_torch(
                            torch.as_tensor(raw["boxes"], dtype=torch.float32), dimensions
                        )
                        for start in range(0, n, batch_size):
                            stop = min(start + batch_size, n)
                            mask, quality, _ = native.predict_torch(
                                point_coords=None, point_labels=None, boxes=transformed[start:stop],
                                multimask_output=False, hq_token_only=True,
                            )
                            masks[start:stop] = mask[:, 0].cpu().numpy()
                            qualities[start:stop] = quality[:, 0].cpu().numpy()
                    raw.update(
                        masks=masks, sam_quality=qualities, prompt_boxes=raw["boxes"].copy(),
                        mask_mode_code=np.array(1), leaf_category_ids=np.full(n, -1, dtype=np.int64),
                    )
                    validate_prediction(raw, dimensions)
                    receipt["arms"][phrase]["eligible_indices"] = recovery_indices(
                        baseline, raw, self.recovery, pairs=pairs
                    )
        finally:
            if encoding:
                native.reset_image()
        expected = dict(
            dino=len(phrases), sam_encode=int(encoding),
            sam_decode=sum((len(p["labels"]) + batch_size - 1) // batch_size for p in predictions.values()),
        )
        receipt["calls"] = {key: self.calls[key] - initial[key] for key in FORWARDS}
        if receipt["calls"] != expected:
            raise ValueError("Isolated caption execution violated its inference contract")
        receipt["wall_seconds"] = time.perf_counter() - started
        return predictions, receipt


def _record_path(root, row):
    return Path(root) / "predictions" / (row["image_id"].replace("/", "_") + ".json")


def save_prompt_record(root, row, identity, predictions, receipt):
    record = _record_path(root, row)
    record.parent.mkdir(parents=True, exist_ok=True)
    files = {}
    for phrase, raw in predictions.items():
        path = record.parent / f"{record.stem}_{PHRASES.index(phrase)}.npz"
        save_prediction(path, raw, (row["height"], row["width"]))
        files[phrase] = dict(name=path.name, sha256=sha256_file(path))
    atomic_json(record, dict(
        receipt, identity=identity, image_id=row["image_id"], image_sha256=row["image_sha256"],
        files=files, inference_gt_used=False,
    ))


def load_prompt_record(root, row, identity=None, *, predictions=True):
    """Verify one receipt, and optionally decode the corresponding raw HQ masks."""
    path = _record_path(root, row)
    if not path.exists():
        raise FileNotFoundError(path)
    protocol = read(Path(root) / "protocol.json")
    if identity is not None and identity != protocol["identity"]:
        raise ValueError("Expected prompt protocol identity does not match")
    receipt = read(path)
    if (receipt["identity"] != protocol["identity"] or receipt["image_id"] != row["image_id"]
            or receipt["image_sha256"] != row["image_sha256"] or receipt["inference_gt_used"]):
        raise ValueError("Prompt receipt source changed")
    arms = receipt["arms"]
    decoded = [arm["decoded_instances"] for arm in arms.values()]
    size = protocol["base"]["box_batch_size"]
    expected_phrases = set(protocol["phrases"]) if receipt["triggered"] else set()
    if (bool(receipt["pairs"]) != receipt["triggered"] or set(arms) != expected_phrases
            or set(receipt["files"]) != expected_phrases
            or receipt["calls"] != dict(dino=len(arms), sam_encode=int(any(decoded)),
                                       sam_decode=sum((n + size - 1) // size for n in decoded))):
        raise ValueError("Invalid isolated caption or execution counts")
    result = {}
    for phrase, file in receipt["files"].items():
        artifact = path.parent / file["name"]
        if (artifact.name != f"{path.stem}_{PHRASES.index(phrase)}.npz"
                or sha256_file(artifact) != file["sha256"]):
            raise ValueError("Prompt output payload changed")
        if predictions:
            raw = load_prediction(artifact)
            arm = arms[phrase]
            n = len(raw["labels"])
            if (n != arm["decoded_instances"] or arm["caption"] != phrase + "."
                    or np.any(raw["labels"] != 3) or raw["alias_scores"].shape != (n, 1)
                    or any(not 0 <= j < n for j in arm["eligible_indices"])):
                raise ValueError("Prompt output payload violates its arm contract")
            result[phrase] = raw
    return result, receipt
