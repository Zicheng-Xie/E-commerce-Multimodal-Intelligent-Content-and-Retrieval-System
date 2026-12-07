"""Capture one fixed dress-only caption using the frozen native vision stack."""

from collections import Counter
from pathlib import Path
import resource

import numpy as np

from multimodal_ecommerce.dress_guard_release import CURRENT_GUARD, load_guard_release
from multimodal_ecommerce.dress_inference import atomic_json, instrument, read
from multimodal_ecommerce.dress_quality import BranchPredictor
from multimodal_ecommerce.grounded_prompt import PromptGroundedPredictor, prompt_spec
from multimodal_ecommerce.grounded_segmentation import (
    digest, file_bundle_identity, iter_rows, load_prediction, save_prediction,
)
from multimodal_ecommerce.segmentation import sha256_file


ROOT = Path("artifacts/module3_dress_prompt_supplement_v1")
PHRASES = ("long dress", "one-piece gown", "short dress")
ALIASES = tuple((phrase, 3) for phrase in PHRASES)
CAPTION = prompt_spec(ALIASES)[0]
COUNTS = {"development": 500, "formal": 5000, "confirmation": 1000}


def expected_calls(n, batch_size):
    return dict(dino=1, sam_encode=int(n > 0), sam_decode=(n + batch_size - 1) // batch_size)


class PromptSupplementCapture(BranchPredictor):
    """DINO and HQ-only; no main pass, pairing rule or annotation input."""

    def __init__(self, config):
        self.engine = PromptGroundedPredictor(config, ALIASES)
        self.calls = instrument(self)
        if self.engine.prompt != CAPTION:
            raise ValueError("The supplemental caption changed")

    def predict(self, image_path):
        for key in self.calls:
            self.calls[key] = 0
        predictions, timing = super().predict(image_path, ("G0",))
        raw = predictions["G0"]
        n = len(raw["labels"])
        raw["phrases"] = np.asarray(PHRASES)[raw["alias_indices"]]
        if self.calls != expected_calls(n, self.engine.config["box_batch_size"]):
            raise ValueError("Unexpected detector or HQ-only call count")
        return raw, dict(
            caption=CAPTION, calls=dict(self.calls), instances=n, timing=timing,
            max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            inference_gt_used=False, historical_prediction_reused=False,
        )


def _protocol_path(root, split):
    return Path(root) / "fresh" / split / "protocol.json"


def capture_paths(root, split, row):
    stem = _protocol_path(root, split).parent / row["image_id"].replace("/", "_")
    return stem.with_suffix(".npz"), stem.with_suffix(".json")


def capture_protocol(root, split, workers):
    if split not in COUNTS:
        raise ValueError("Unsupported supplemental capture role")
    release, study, _ = load_guard_release()
    if release["selected_candidate"] != "containment":
        raise ValueError("Expected the original frozen Module 3 release")
    if split == "confirmation":
        manifest = Path(root) / "subsets" / "confirmation.jsonl"
        rows = list(iter_rows(manifest))
    else:
        manifest = study.manifests[split]
        rows = study.rows[split]
    if (len(rows) != COUNTS[split] or len({r["image_id"] for r in rows}) != len(rows)
            or len({r["image_sha256"] for r in rows}) != len(rows)
            or any(r["split"] != "validation" or not r.get("eligible", True) for r in rows)):
        raise ValueError("The supplemental capture requires the fixed official validation cohort")
    config = study.base_config
    models = {name: study.upstream["models"][name] for name in ("dino", "sam")}
    files = [Path(__file__), *(Path(__file__).with_name(name + ".py") for name in (
        "dress_quality", "grounded_prompt", "grounded_segmentation", "dress_inference",
    ))]
    payload = dict(
        images=len(rows), split=split, workers=workers, caption=CAPTION, phrases=list(PHRASES),
        detector_views=1, sam_mask_mode="hq_only", baseline_model_calls=0, inference_gt_used=False,
        model_bundles=models, config=config, data_sha256=sha256_file(manifest),
        guard_release_sha256=sha256_file(CURRENT_GUARD),
        execution_sources={str(path): sha256_file(path) for path in files},
    )
    return payload, rows


def prepare_capture(root, split, workers):
    protocol, _ = capture_protocol(root, split, workers)
    marker = _protocol_path(root, split)
    marker.parent.mkdir(parents=True, exist_ok=True)
    if not marker.exists():
        atomic_json(marker, protocol)
    if read(marker) != protocol:
        raise ValueError("Supplemental capture protocol changed")
    return protocol


def capture_receipt(root, split, row, protocol=None):
    path, marker = capture_paths(root, split, row)
    if not marker.exists():
        return None
    if protocol is None:
        protocol = read(_protocol_path(root, split))
    receipt = read(marker)
    n = receipt["instances"]
    if (receipt["identity"] != digest(protocol) or receipt["split"] != split
            or receipt["image_id"] != row["image_id"] or receipt["image_sha256"] != row["image_sha256"]
            or receipt["caption"] != CAPTION or receipt["inference_gt_used"]
            or receipt["historical_prediction_reused"]
            or not 0 <= n <= protocol["config"]["max_detections"]
            or receipt["calls"] != expected_calls(n, protocol["config"]["box_batch_size"])
            or not path.exists() or receipt["prediction_sha256"] != sha256_file(path)):
        raise ValueError("Supplemental prediction receipt changed: " + row["image_id"])
    return receipt


def load_capture(root, split, row):
    receipt = capture_receipt(root, split, row)
    if receipt is None:
        raise FileNotFoundError("Missing supplemental prediction: " + row["image_id"])
    prediction = load_prediction(capture_paths(root, split, row)[0])
    indices = prediction["alias_indices"]
    n = receipt["instances"]
    if (indices.shape != (n,) or np.any(indices < 0) or np.any(indices >= len(PHRASES))
            or not np.array_equal(prediction["phrases"], np.asarray(PHRASES)[indices])
            or prediction["alias_scores"].shape != (n, len(PHRASES))
            or not np.array_equal(prediction["scores"], prediction["alias_scores"].max(axis=1))
            or np.any(prediction["labels"] != 3)
            or int(prediction["mask_mode_code"]) != 1
            or not np.array_equal(prediction["boxes"], prediction["prompt_boxes"])
            or prediction["masks"].shape != (n, row["height"], row["width"])):
        raise ValueError("Supplemental prediction violated the fixed caption/HQ-only contract")
    return prediction, receipt


def capture_rows(root, split, rows, protocol):
    """Resume exactly the assigned images whose fresh typed receipts are missing."""
    identity = digest(protocol)
    pending = [r for r in rows if capture_receipt(root, split, r, protocol) is None]
    if not pending:
        return
    config = protocol["config"]
    for name, source in protocol["model_bundles"].items():
        if file_bundle_identity(config[name + "_path"]) != source:
            raise ValueError("Frozen pretrained model asset changed: " + name)
    predictor = PromptSupplementCapture(config)
    for index, row in enumerate(pending, 1):
        path = Path(row["image_path"])
        if sha256_file(path) != row["image_sha256"]:
            raise ValueError("Supplemental input image changed: " + row["image_id"])
        prediction, record = predictor.predict(path)
        payload, marker = capture_paths(root, split, row)
        save_prediction(payload, prediction, (row["height"], row["width"]))
        record.update(identity=identity, split=split, image_id=row["image_id"],
                      image_sha256=row["image_sha256"], prediction_sha256=sha256_file(payload))
        atomic_json(marker, record)
        if index % 25 == 0 or index == len(pending):
            print("DRESS_PROMPT_SUPPLEMENT", split, index, len(pending), flush=True)


def capture_summary(root, split, workers, *, partial=False):
    protocol, rows = capture_protocol(root, split, workers)
    if read(_protocol_path(root, split)) != protocol:
        raise ValueError("Supplemental capture protocol changed")
    records, calls = [], Counter()
    for row in rows:
        receipt = capture_receipt(root, split, row, protocol)
        if receipt is None:
            if not partial:
                raise ValueError("Incomplete supplemental capture: " + row["image_id"])
            continue
        records.append(receipt)
        calls.update(receipt["calls"])
    result = dict(
        split=split, images=len(records), expected=len(rows), instances=sum(rec["instances"] for rec in records),
        calls=dict(calls), caption=CAPTION, baseline_model_calls=0,
        inference_gt_used=False, historical_prediction_reused=False, receipts_sha256=digest(records),
    )
    if not partial:
        atomic_json(_protocol_path(root, split).parent / "summary.json", result)
    return result
