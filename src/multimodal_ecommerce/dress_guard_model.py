"""Train a whole-dress veto using frozen regions from the official training split."""

from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_protected_study import local_candidate_indices, training_labels
from multimodal_ecommerce.dress_protected_fusion_model import GEOMETRY_DIM, _fit_linear
from multimodal_ecommerce.dress_visual_verifier import FrozenCropEncoder, Verifier, _group_folds
from multimodal_ecommerce.grounded_segmentation import digest, gt_arrays, mapped_row, verify_input
from multimodal_ecommerce.segmentation import sha256_file


CONTAINMENT = 0.8
GEOMETRY_FEATURES = (
    "mask_image_height", "mask_box_height", "mask_image_width", "mask_aspect",
    "box_fill", "upper_fill", "waist_fill", "lower_fill", "narrowest_waist",
    "waist_to_torso", "lower_to_upper", "empty_row_ratio",
    "upper_overlap", "lower_overlap", "upper_containment", "lower_containment",
)


def containment(mask, existing):
    area = np.count_nonzero(mask)
    return max((np.count_nonzero(mask & other) / area for other in existing), default=0.) if area else 0.


def whole_features(prediction, indices, baseline, visual, links=None):
    """Use the same source-independent layout for local regions and prompted regions."""
    if links is None:
        links = indices
    values = []
    for idx, link in zip(indices, links, strict=True):
        mask = prediction["masks"][idx]
        height, width = mask.shape
        ys, xs = np.nonzero(mask)
        if not len(ys):
            raise ValueError("Whole-garment features require a nonempty mask")
        h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
        cropped = mask[ys.min():ys.max()+1, xs.min():xs.max()+1]
        row_fill = cropped.mean(axis=1)
        sections = [row_fill[np.minimum(np.arange(h) * 3 // h, 2) == i] for i in range(3)]
        upper, waist, lower = [float(b.mean()) if len(b) else 0. for b in sections]
        x0, y0, x1, y1 = prediction["boxes"][idx]
        overlap, contained = [], []
        for category in (1, 2):
            peers = [m for j, m in enumerate(baseline["masks"])
                     if j != link and baseline["labels"][j] == category]
            intersections = [np.count_nonzero(mask & peer) for peer in peers]
            overlap.append(max((n / max(np.count_nonzero(m), 1) for n, m in zip(intersections, peers)),
                               default=0.))
            contained.append(max(intersections, default=0.) / len(ys))
        values.append([
            h / height, h / max(float(y1-y0), 1.), w / width, h / max(w, 1),
            len(ys) / max(float((x1-x0)*(y1-y0)), 1.), upper, waist, lower,
            float(sections[1].min()) if len(sections[1]) else 0.,
            waist / max((upper + lower) / 2, .05), lower / max(upper, .05),
            float((row_fill == 0).mean()), *overlap, *contained,
        ])
    geometry = np.asarray(values, dtype=np.float32).reshape(len(indices), len(GEOMETRY_FEATURES))
    if visual is None or visual.shape != (len(indices), 1024):
        raise ValueError("Whole-garment verifier needs paired OpenCLIP crop features")
    return np.concatenate((geometry, visual), axis=1)


def _operating_point(oof, targets, target_keys):
    order = np.argsort(-oof, kind="stable")
    seen = set()
    winner, best, best_precision = None, None, 0.
    for n, i in enumerate(order, 1):
        if targets[i]:
            seen.add(target_keys[i])
        if n < 8 or (n < len(order) and oof[i] == oof[order[n]]):
            continue
        best_precision = max(best_precision, len(seen) / n)
        if len(seen) / n < .85:
            continue
        key = (len(seen), len(seen)/n, float(oof[i]))
        if best is None or key > best:
            best = key
            winner = dict(threshold=key[2], accepted=n, recovered=key[0], precision=key[1])
    return winner, best_precision


def fit_whole(features, targets, images, target_keys, hard, eligible):
    assigned = _group_folds(images, targets, 5, 42)
    folds = []
    dim = len(GEOMETRY_FEATURES)
    # Reuse the established feature-block regularization with unused geometry slots set to zero.
    padded = np.concatenate((features[:, :dim], np.zeros((len(features), GEOMETRY_DIM-dim), np.float32),
                             features[:, dim:]), axis=1)
    for fold in range(5):
        val = assigned == fold
        if not val.any() or np.intersect1d(images[val], images[~val]).size:
            raise ValueError("Invalid image-grouped folds")
        folds.append(dict(fold=fold, images=len(set(images[val])), candidates=int(val.sum()),
                          positives=int(targets[val].sum())))
    trials = []
    for weight in (1., .5, .25):
        oof = np.full(len(targets), np.nan)
        for fold in range(5):
            val = assigned == fold
            model = _fit_linear(padded[~val], targets[~val], hard[~val], weight)
            oof[val] = model.predict_proba(padded[val])
        selected_keys = [key for key, allowed in zip(target_keys, eligible, strict=True) if allowed]
        incremental_targets = np.asarray([key is not None for key in selected_keys])
        point, precision = _operating_point(oof[eligible], incremental_targets, selected_keys)
        trials.append(dict(visual_weight=weight, operating_point=point, best_precision_at_min_support=precision))
    candidates = [t for t in trials if t["operating_point"] is not None]
    chosen = max(candidates, key=lambda t: (t["operating_point"]["recovered"],
                                            t["operating_point"]["precision"])) if candidates else trials[0]
    model = _fit_linear(padded, targets, hard, chosen["visual_weight"])
    selected = np.r_[np.arange(dim), np.arange(GEOMETRY_DIM, padded.shape[1])]
    point = chosen["operating_point"]
    model = replace(model, mean=model.mean[selected], scale=model.scale[selected], weight=model.weight[selected],
                    threshold=point["threshold"] if point else None)
    return model, folds, point, trials


def train_guard(study, folder):
    from module3_class_regression import _mask_overlaps
    import torch

    cache = Path(read(study.config["fusion_config"])["reference_study"])
    cache_identity = digest(read(cache / "protocol.json"))
    folder.mkdir(parents=True, exist_ok=True)
    receipt_path, checkpoint = folder / "training.json", folder / "whole_verifier.npz"
    identity = digest(dict(module=sha256_file(Path(__file__)), upstream=study.upstream_id,
                           frozen_crop_cache=cache_identity))
    if receipt_path.is_file():
        evidence = read(receipt_path)
        if evidence["identity"] != identity or evidence["checkpoint_sha256"] != sha256_file(checkpoint):
            raise ValueError("Guard training evidence changed")
        return Verifier.load(checkpoint), evidence
    torch.set_num_threads(2)
    encoder = None
    feats, targets, hard, images, target_keys, eligible = [], [], [], [], [], []
    evidence = dict(cached_crops=0, fresh_crops=0, partial_negative=0)
    for row in study.rows["train"]:
        if row["split"] != "train":
            raise ValueError("Guard training requires official train data")
        verify_input(row)
        raw, _ = study.prior_raw("train", "v4", row)
        ids = local_candidate_indices(raw)
        if not len(ids):
            continue
        labels, hard_rows, incremental, inc_hard = training_labels(row, raw, ids, study.config["dress_dedup_iou"])
        gt_labels, gt_masks, _ = gt_arrays(mapped_row(row))
        gt_ids = np.flatnonzero(gt_labels == 3)
        overlaps = _mask_overlaps(raw["masks"][ids], gt_masks[gt_ids])
        cached_ids = ids[labels >= 0]
        embeddings = {}
        if len(cached_ids):
            stem = cache / "train_features" / row["image_id"].replace("/", "_")
            marker, blob = read(stem.with_suffix(".json")), stem.with_suffix(".npz")
            if marker != dict(identity=cache_identity, image_sha256=row["image_sha256"],
                              ids=cached_ids.tolist(), sha256=sha256_file(blob)):
                raise ValueError("Stale training crop features")
            with np.load(blob, allow_pickle=False) as data:
                embeddings.update(zip(cached_ids, data["features"], strict=True))
        final, indices, flagged, gt_keys, eligible_mask = [], [], [], [], []
        existing = raw["masks"][raw["labels"] == 3]
        for j, idx in enumerate(ids):
            mask = raw["masks"][idx]
            mostly_inside = containment(mask, existing) >= CONTAINMENT
            label = int(labels[j])
            partial = False
            if label < 0 and len(gt_ids) and overlaps[j].max() < .5:
                if containment(mask, gt_masks[gt_ids]) >= .70:
                    label = 0
                    partial = True
                    evidence["partial_negative"] += 1
            if label < 0:
                continue
            indices.append(idx)
            final.append(label)
            flagged.append(label == 0 and (inc_hard[j] or hard_rows[j] or labels[j] < 0))
            eligible_mask.append(not mostly_inside and (incremental[j] >= 0 or partial))
            key = (row["image_id"], int(gt_ids[overlaps[j].argmax()])) if incremental[j] == 1 else None
            gt_keys.append(key)
        if not indices:
            continue
        missing = [i for i in indices if i not in embeddings]
        evidence["cached_crops"] += len(indices) - len(missing)
        evidence["fresh_crops"] += len(missing)
        if missing:
            if encoder is None:
                encoder = FrozenCropEncoder(study.config["visual_checkpoint"])
            with Image.open(row["image_path"]) as image:
                encoded = encoder.encode(image, raw["masks"][missing], raw["boxes"][missing])
            embeddings.update(zip(missing, encoded, strict=True))
        feats.append(whole_features(raw, indices, raw, np.stack([embeddings[i] for i in indices])))
        targets.extend(final)
        images.extend([row["image_id"]] * len(final))
        hard.extend(flagged)
        target_keys.extend(gt_keys)
        eligible.extend(eligible_mask)
    y, groups, difficult = np.asarray(targets), np.asarray(images), np.asarray(hard)
    eligible_mask = np.asarray(eligible, dtype=bool)
    model, folds, point, trials = fit_whole(np.concatenate(feats), y, groups, target_keys, difficult, eligible_mask)
    model.save(checkpoint)
    evidence.update(identity=identity, checkpoint_sha256=sha256_file(checkpoint),
                    official_train_images=len(study.rows["train"]), referenced_images=len(set(groups)),
                    positives=int(y.sum()), negatives=int((y == 0).sum()),
                    incremental_positives=sum(bool(key is not None and keep)
                                              for key, keep in zip(target_keys, eligible)),
                    calibration_candidates=int(eligible_mask.sum()),
                    training_target="whole_dress", calibration_target="incremental_unique_recovery",
                    hard_negatives=int(difficult.sum()), folds=folds, operating_point=point, trials=trials)
    atomic_json(receipt_path, evidence)
    return model, evidence
