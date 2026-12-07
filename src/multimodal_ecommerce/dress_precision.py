"""Train-only hard examples and relational features for dress supplement admission."""

from pathlib import Path

import numpy as np

from multimodal_ecommerce.dress_hard_verifier import choose, credit, design as original_design
from multimodal_ecommerce.dress_protected_fusion_model import (
    GEOMETRY_DIM, HARD_NEGATIVE_WEIGHT, L2, VISUAL_DIM, _fit_linear,
)
from multimodal_ecommerce.segmentation import sha256_file


ACTIVE_CUTOFF = 0.50
MIN_HARD_GROUPS = 32
TARGET_HARD_GROUPS = 64
FGCLIP_DIM = 1536
PEER_DIM = 7
EXTRA_DIM = 2 * PEER_DIM + 4


def design(item, extras=None):
    x = original_design(item, "weighted_hard")
    if extras is None:
        return x
    if extras.shape != (len(item.ids), EXTRA_DIM):
        raise ValueError("Extra relation features do not match the local candidate pool")
    return np.concatenate((x, extras), axis=1)


def score(model, item, extras=None):
    return model.predict_proba(design(item, extras)) if len(item.ids) else np.empty(0)


def mine_examples(items, groups, active_model):
    """Keep the strongest admitted mistake and one missed dress per product group."""
    selected = {"positive": {}, "negative": {}}
    for item in items:
        if not item.image_id.startswith("train/"):
            raise ValueError("Hard examples require official train images")
        group = groups[item.image_id]
        values = score(active_model, item)
        active, trace = choose(item, values, ACTIVE_CUTOFF, None)
        already_found = set(credit(item, active).values())
        already_found.update(np.flatnonzero((item.mask_ious[item.labels == 3] >= .5).any(axis=0)))
        for index, probability, category in zip(item.ids, values, item.class_targets, strict=True):
            index, probability, category = int(index), float(probability), int(category)
            if category in (1, 2) and trace.get(index, (None,))[0] == "added":
                kind = "negative"
            elif category == 3 and probability < ACTIVE_CUTOFF:
                kind = "positive"
            else:
                continue
            overlaps = np.where(item.gt_labels == category, item.mask_ious[index], -1)
            target = int(np.argmax(overlaps))
            if kind == "positive" and target in already_found:
                continue
            # Prefer the most confident false match or the closest eligible miss.
            key = (-probability, -float(overlaps[target]), item.image_id, index)
            previous = selected[kind].get(group)
            if previous is None or key < previous[0]:
                selected[kind][group] = (key, dict(image_id=item.image_id, pair_id=group,
                    native_index=index, score=probability, matched_target=target,
                    matched_label=category, matched_iou=float(overlaps[target])))
    return {kind: [record for _, record in sorted(values.values(), key=lambda entry: entry[0])]
            for kind, values in selected.items()}


def _bounds(mask):
    y = np.flatnonzero(mask.any(axis=1))
    x = np.flatnonzero(mask.any(axis=0))
    if not len(y) or not len(x):
        raise ValueError("A local relation candidate has an empty mask")
    return int(x[0]), int(y[0]), int(x[-1]) + 1, int(y[-1]) + 1


def _peer(own, cls, pool):
    own_id, _, (x0, y0, x1, y1), mask, _ = own
    selected = None
    for candidate in pool:
        other_id, other_cls, (px0, py0, px1, py1), peer_mask, _ = candidate
        if other_id == own_id or other_cls != cls:
            continue
        horizontal = max(0, min(x1, px1) - max(x0, px0)) / min(x1 - x0, px1 - px0)
        distance = max(0, max(y0, py0) - min(y1, py1)) / (y1 - y0)
        inter = np.count_nonzero(mask & peer_mask)
        if not inter and (horizontal < .25 or distance > .15):
            continue
        key = (inter, horizontal, -distance, -other_id)
        if selected is None or key > selected[0]:
            selected = key, candidate, inter, horizontal
    if selected is None:
        return None, [1.] + [0.] * (PEER_DIM - 1)
    _, peer, inter, horizontal = selected
    _, _, (_, py0, _, py1), peer_mask, embeddings = peer
    vertical = ((py0 + py1) - (y0 + y1)) / (2 * (y1 - y0))
    return peer, [0., inter / np.count_nonzero(mask), inter / np.count_nonzero(peer_mask),
                  horizontal, vertical, *(float(np.clip(a @ b, -1., 1.)) for a, b in zip(own[4], embeddings, strict=True))]


def _union_and_waist(own, upper, lower):
    if upper is None or lower is None:
        return [0.] * 4
    _, _, (_, y0, _, y1), mask, _ = own
    _, _, (_, _, _, upper_end), upper_mask, _ = upper
    _, _, (_, lower_start, _, _), lower_mask, _ = lower
    combined = upper_mask | lower_mask
    inter = np.count_nonzero(mask & combined)
    union = np.count_nonzero(mask | combined)
    height = y1 - y0
    gap = (lower_start - upper_end) / height
    seam = (upper_end + lower_start) // 2
    if not y0 < seam < y1:
        return [inter / union, gap, 0., 0.]
    before, after = mask[seam - 1], mask[seam]
    wide = max(np.count_nonzero(before), np.count_nonzero(after))
    width = wide / max(1, np.count_nonzero(mask) / height)
    contiguous = np.count_nonzero(before & after) / max(1, wide)
    return [inter / union, gap, width, contiguous]


def extra_relations(prediction, vectors):
    """Compare each existing mask with eligible neighbouring upper/lower regions."""
    ids = vectors["ids"]
    if not len(ids):
        return np.empty((0, EXTRA_DIM), dtype=np.float32)
    x = vectors["x"]
    if x.shape != (len(ids), GEOMETRY_DIM + VISUAL_DIM + FGCLIP_DIM + 2):
        raise ValueError("Unexpected frozen visual feature layout")
    masks = prediction["masks"]
    labels = prediction["labels"]
    openclip = x[:, GEOMETRY_DIM:GEOMETRY_DIM + VISUAL_DIM // 2]
    forestart = GEOMETRY_DIM + VISUAL_DIM
    fgclip = x[:, forestart:forestart + FGCLIP_DIM // 2]
    pool = [(int(idx), int(labels[idx]), _bounds(masks[idx]), masks[idx], (openclip[i], fgclip[i]))
            for i, idx in enumerate(ids)]
    features = []
    for own in pool:
        upper, upper_values = _peer(own, 1, pool)
        lower, lower_values = _peer(own, 2, pool)
        features.append([*upper_values, *lower_values, *_union_and_waist(own, upper, lower)])
    return np.asarray(features, dtype=np.float32)


def fit_models(legacy_examples, new_examples, mined, output_dir, choices=("B", "C"), *,
               extras=None, relation_parent=None):
    """Use an identical train cohort for B/C and inherit the parent objective for D."""
    for arm in choices:
        if arm not in ("B", "C", "D") or (arm == "D" and (relation_parent not in ("A", "B", "C") or extras is None)):
            raise ValueError("Invalid precision experiment arm")
    legacy_examples, new_examples = tuple(legacy_examples), tuple(new_examples)
    if any(not item.image_id.startswith("train/") for item in (*legacy_examples, *new_examples)):
        raise ValueError("Verifier fitting requires official train images")
    use_mined = any(arm in ("B", "C") or relation_parent != "A" for arm in choices)
    hard_counts = {name: len(mined[name]) for name in ("negative", "positive")}
    if use_mined and min(hard_counts.values()) < MIN_HARD_GROUPS:
        raise ValueError("Insufficient verified hard groups for verifier fitting")
    training_index = {item.image_id: item for item in new_examples}
    selected = {}
    if use_mined:
        for kind in hard_counts:
            for rec in mined[kind]:
                item = training_index[rec["image_id"]]
                ix = np.flatnonzero(item.ids == rec["native_index"])
                if len(ix) != 1 or int(item.class_targets[ix[0]]) != rec["matched_label"]:
                    raise ValueError("A mined candidate does not match the sealed train features")
                selected.setdefault(item.image_id, []).append(int(ix[0]))

    reports = {}
    for arm in choices:
        parent = relation_parent if arm == "D" else arm
        parts, labels, penalties = [], [], []
        for item in legacy_examples:
            qualified = item.class_targets >= 0
            if not qualified.any():
                continue
            parts.append(design(item, extras[item.image_id] if arm == "D" else None)[qualified])
            labels.append(item.class_targets[qualified] == 3)
            penalties.append(item.hard[qualified] if parent == "A" else np.zeros(qualified.sum(), dtype=bool))
        if parent != "A":
            for image_id, indices in sorted(selected.items()):
                item = training_index[image_id]
                y = item.class_targets[indices] == 3
                parts.append(design(item, extras[image_id] if arm == "D" else None)[indices])
                labels.append(y)
                penalties.append(~y if parent == "C" else np.zeros(len(y), dtype=bool))
        x, y, penalty = map(np.concatenate, (parts, labels, penalties))
        model = _fit_linear(x, y, penalty, visual_weight=1.)
        path = Path(output_dir) / (arm + ".npz")
        model.save(path)
        reports[arm] = dict(checkpoint=str(path), sha256=sha256_file(path), examples=len(y),
                            positives=int(y.sum()), feature_count=x.shape[1], extra_relations=arm == "D",
                            objective=parent, twice_weighted_negatives=int(penalty.sum()),
                            negative_weight=HARD_NEGATIVE_WEIGHT if penalty.any() else 1., l2=L2,
                            mined_groups=hard_counts if parent != "A" else {"negative": 0, "positive": 0})
    return reports
