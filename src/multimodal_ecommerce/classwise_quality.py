"""Image-only features and score updates for independent clothing categories."""

import numpy as np

from multimodal_ecommerce.ap50_head import extract_features
from multimodal_ecommerce.dress_joint_quality import build_inputs
from multimodal_ecommerce.lower_selective_refinement import pair_features


def lower_mask_features(image_path, features, boxes, old_masks, masks):
    """Preserve the original detector evidence and describe the actual B1 mask."""
    if not len(features):
        return np.empty((0, 2606), np.float32)
    raw = features[:, 2304:2340]
    geometry = extract_features(
        image_path,
        dict(
            labels=np.full(len(raw), 2),
            boxes=boxes,
            masks=masks,
            scores=raw[:, 0],
            sam_quality=raw[:, 1],
            alias_scores=raw[:, 2:12],
        ),
    )
    return np.concatenate(
        (
            build_inputs(features[:, :2304], geometry, masks),
            pair_features(old_masks, masks),
        ),
        axis=1,
    )


def quality_value(outputs, method):
    if method == "U-A":
        return outputs @ np.array([0.5, 0.25, 0.25], dtype=np.float32)
    if method in ("U-B", "L-A", "L-B"):
        return outputs[:, 0]
    raise ValueError("Unknown scoring method")


def apply_scores(prediction, category, indices, values, alpha):
    """Replace score slots only, without reordering or changing the candidate set."""
    labels = np.asarray(prediction["labels"])
    ids = np.asarray(indices)
    values = np.asarray(values, np.float32)
    originals = np.asarray(prediction["scores"])
    if (
        category not in (1, 2)
        or alpha not in (0.0, 0.25, 0.5)
        or ids.dtype.kind not in "iu"
        or not np.array_equal(ids, np.flatnonzero(labels == category))
        or values.shape != ids.shape
        or not np.isfinite(values).all()
        or ((values < 0) | (values > 1)).any()
        or originals.shape != labels.shape
    ):
        raise ValueError("Scores and category slots are not aligned")
    scores = originals.copy()
    if alpha:
        scores[ids] = (1 - alpha) * originals[ids].astype(np.float32) + alpha * values
    return dict(
        prediction,
        scores=(
            scores if isinstance(prediction["scores"], np.ndarray) else scores.tolist()
        ),
    )
