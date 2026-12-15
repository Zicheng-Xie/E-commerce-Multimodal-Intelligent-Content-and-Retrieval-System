"""Lower-only boundary edits and pixel-derived evidence for selective adoption."""

import numpy as np
from scipy.ndimage import distance_transform_edt, label


def boundary_mask(original, refined, fraction=0.005, minimum=2):
    original, refined = np.asarray(original), np.asarray(refined)
    if (
        original.ndim != 2
        or min(original.shape) < 1
        or refined.shape != original.shape
        or original.dtype != bool
        or refined.dtype != bool
        or fraction != 0.005
        or minimum != 2
    ):
        raise ValueError("Aligned binary masks and the frozen band policy are required")
    radius = max(minimum, round(fraction * min(original.shape)))
    if not original.any() or not refined.any():
        return original.copy(), dict(radius=radius, changed_pixels=0, abstained=True)
    inside = distance_transform_edt(np.pad(original, 1))[1:-1, 1:-1]
    outside = distance_transform_edt(~original)
    band = (original & (inside <= radius)) | (~original & (outside <= radius))
    candidate = np.where(band, refined, original)
    if not candidate.any():
        candidate = original.copy()
    return candidate, dict(
        radius=radius,
        changed_pixels=int((candidate != original).sum()),
        band_pixels=int(band.sum()),
        abstained=False,
    )


def apply_lower(prediction, ids, masks, accept=None):
    ids = np.asarray(ids)
    values = np.asarray(masks)
    labels = np.asarray(prediction["labels"])
    if (
        ids.ndim != 1
        or not np.issubdtype(ids.dtype, np.integer)
        or len(np.unique(ids)) != len(ids)
        or np.any(ids < 0)
        or np.any(ids >= len(labels))
        or np.any(labels[ids] != 2)
        or values.dtype != bool
        or values.shape != prediction["masks"][ids].shape
    ):
        raise ValueError("Only unique aligned lower instances may be edited")
    chosen = np.ones(len(ids), bool) if accept is None else np.asarray(accept)
    if chosen.dtype != bool or chosen.shape != ids.shape:
        raise ValueError("Invalid accept decisions")
    out = dict(prediction, masks=prediction["masks"].copy())
    chosen = chosen & values.any(axis=(1, 2))
    out["masks"][ids[chosen]] = values[chosen]
    if not np.array_equal(out["masks"][labels != 2], prediction["masks"][labels != 2]):
        raise AssertionError("Protected upper/dress masks changed")
    return out


def pair_features(original, candidate):
    """No labels: descriptor of what the proposed mask changes in the image frame."""
    a, b = np.asarray(original), np.asarray(candidate)
    if a.dtype != bool or b.dtype != bool or a.shape != b.shape or a.ndim != 3:
        raise ValueError("Aligned binary mask pairs required")
    output = []
    for old, new in zip(a, b, strict=True):
        oldarea, newarea = int(old.sum()), int(new.sum())
        intersection = int((old & new).sum())
        union = int((old | new).sum())
        added, removed = new & ~old, old & ~new
        y, x = np.nonzero(old)
        yy, xx = np.nonzero(new)
        h, w = old.shape

        def edge(v):
            return int((v[1:] != v[:-1]).sum() + (v[:, 1:] != v[:, :-1]).sum())

        output.append(
            [
                intersection / max(1, union),
                newarea / max(1, oldarea),
                int(added.sum()) / max(1, oldarea),
                int(removed.sum()) / max(1, oldarea),
                edge(new) / max(1, edge(old)),
                label(new)[1] - label(old)[1],
                (float(yy.mean()) - float(y.mean())) / h if len(y) and len(yy) else 0,
                (float(xx.mean()) - float(x.mean())) / w if len(x) and len(xx) else 0,
                (yy.max() - yy.min() + 1) / h if len(yy) else 0,
                (xx.max() - xx.min() + 1) / w if len(xx) else 0,
            ]
        )
    return np.asarray(output, np.float32).reshape(-1, 10)


def acceptance(curves, baseline, geometry, base_geometry, changed):
    protected = all(
        curves["per_class"][c] == baseline["per_class"][c] for c in ("1", "3")
    )
    delta = {
        k: curves["per_class"]["2"][k] - baseline["per_class"]["2"][k]
        for k in ("ap", "ap50", "ap75")
    }
    geometry_delta = {
        k: geometry[k] - base_geometry[k]
        for k in ("best_mask_iou", "dice", "boundary_f1")
    }
    passed = (
        protected
        and min(delta.values()) >= 0
        and max(delta.values()) > 0
        and min(geometry_delta.values()) >= 0
        and changed > 0
    )
    return dict(
        passed=passed,
        protected_curves_exact=protected,
        bottom_delta=delta,
        bottom_geometry_delta=geometry_delta,
        changed_instances=changed,
    )
