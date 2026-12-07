"""Load and verify the independent, frozen Stage 2 proposal pools."""

from pathlib import Path

import numpy as np

from multimodal_ecommerce.dress_admission_study import AdmissionImage, capture_paths
from multimodal_ecommerce.dress_guard_fresh import _verify_calls
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_protected_output import FIELDS, assert_protected_output
from multimodal_ecommerce.dress_protected_study import atomic_npz, local_candidate_indices
from multimodal_ecommerce.grounded_segmentation import digest, load_prediction, save_prediction
from multimodal_ecommerce.segmentation import sha256_file


ARRAYS = ("indices", "probabilities", "geometry", "shape_features", "head_pass", "head_allow", "scores")
ARMS = ("v4", "legacy")


def output_paths(root, row):
    data, receipt = capture_paths(root, "confirmation", row)
    paths = {name: data.with_suffix(f".{name}.npz") for name in ARMS}
    paths["features"] = data
    return paths, receipt


def save_confirmation(root, row, item, receipt, protocol, study):
    paths, marker = output_paths(root, row)
    size = (row["height"], row["width"])
    stage = dict(recipe=protocol["guard_recipe"], visual_batch_size=16)
    _verify_calls(study, stage, receipt)
    save_prediction(paths["v4"], item.base, size)
    save_prediction(paths["legacy"], item.legacy, size)
    atomic_npz(paths["features"], **{key: getattr(item, key) for key in ARRAYS})
    record = dict(receipt, identity=digest(protocol), image_id=row["image_id"], image_sha256=row["image_sha256"],
                  original_candidates=len(item.indices), retained_supplements=int(item.legacy["is_supplement"].sum()),
                  inference_gt_used=False, historical_prediction_reused=False,
                  predictions={name: sha256_file(path) for name, path in paths.items()})
    atomic_json(marker, record)


def confirmation_receipt(root, row, protocol=None, study=None):
    paths, marker = output_paths(root, row)
    if not marker.exists():
        return None
    protocol = read(marker.parent / "protocol.json") if protocol is None else protocol
    receipt = read(marker)
    if (receipt["identity"] != digest(protocol) or row["split"] != "validation"
            or receipt["image_id"] != row["image_id"] or receipt["image_sha256"] != row["image_sha256"]
            or receipt["inference_gt_used"] or receipt["historical_prediction_reused"]
            or receipt["baseline_calls"]["dino"] != 1):
        raise ValueError("Independent proposal receipt changed: " + row["image_id"])
    if any(not path.exists() or sha256_file(path) != receipt["predictions"].get(key)
           for key, path in paths.items()):
        raise ValueError("Independent prediction artifact changed: " + row["image_id"])
    if study is not None:
        _verify_calls(study, dict(recipe=protocol["guard_recipe"], visual_batch_size=16), receipt)
    return receipt


def load_confirmation(root, row):
    root = Path(root)
    receipt = confirmation_receipt(root, row)
    if receipt is None:
        raise FileNotFoundError("Missing independent proposal capture: " + row["image_id"])
    paths, _ = output_paths(root, row)
    base, legacy = (load_prediction(paths[name]) for name in ARMS)
    assert_protected_output(base, legacy)
    n = len(base["labels"])
    if any(base[k].dtype != legacy[k].dtype or not np.array_equal(base[k], legacy[k][:n]) for k in FIELDS):
        raise ValueError("Independent native prediction changed: " + row["image_id"])
    raw = dict(base, scores=base["original_detection_scores"])
    with np.load(paths["features"], allow_pickle=False) as data:
        saved = {k: data[k].copy() for k in ARRAYS}
    m = receipt["original_candidates"]
    if (not np.array_equal(saved["indices"], local_candidate_indices(raw)) or m != len(saved["indices"])
            or saved["geometry"].shape != (n, 36) or saved["shape_features"].shape != (m, 16)
            or saved["probabilities"].shape != (m, 2) or saved["scores"].shape != (m,)
            or saved["head_pass"].shape != (m, 2) or saved["head_allow"].shape != (m, 2)
            or np.any(saved["head_allow"] & ~saved["head_pass"])
            or receipt["retained_supplements"] != np.count_nonzero(legacy["is_supplement"])):
        raise ValueError("Independent proposal alignment changed: " + row["image_id"])
    return AdmissionImage(row=row, base=base, raw=raw, legacy=legacy, **saved)
