"""Train-only offline comparison of fixed fusion strengths for dress recovery."""

from pathlib import Path
import json

import numpy as np
import torch
import torch.nn.functional as F

from multimodal_ecommerce.ap50_head import FEATURE_NAMES
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.dress_protected_study import (
    Study,
    local_candidate_indices,
    training_labels,
)
import multimodal_ecommerce.dress_visual_verifier as vv
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.segmentation import sha256_file

ROOT = Path("artifacts/module3_dress_protected_v1")
CONFIG = Path("configs/module3_dress_protected_v1.json")
FACTORS = (0., .03, .10, .25, .33, .50, .75, 1.)


def scaled_train(factors):
    """Reuse the existing LBFGS objective with per-family post-normalization scale."""
    def train(x, y, hard, l2, hard_weight):
        mean, scale = x.mean(axis=0), x.std(axis=0)
        scale = np.where(scale < 1e-6, 1., scale).astype(np.float32)
        a = torch.from_numpy((x - mean) / scale * factors)
        b = torch.from_numpy(y.astype(np.float32))
        weights = torch.from_numpy(np.where(hard, hard_weight, 1.).astype(np.float32))
        w = torch.zeros(x.shape[1], requires_grad=True)
        bias = torch.tensor(float(np.log(y.mean() / (1 - y.mean()))),
                            dtype=torch.float32, requires_grad=True)
        opt = torch.optim.LBFGS([w, bias], max_iter=70, line_search_fn="strong_wolfe")

        def objective():
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(
                a @ w + bias, b, weight=weights, reduction="sum"
            ) / weights.sum() + l2 / 2 * w.square().sum()
            loss.backward()
            return loss

        opt.step(objective)
        return vv.Verifier(mean, scale, w.detach().numpy() * factors, float(bias.detach()), None)

    return train


def main():
    study = Study(ROOT, CONFIG)
    identity = digest(read(ROOT / "protocol.json"))
    receipt = read(ROOT / "training_receipt.json")
    assert receipt["identity"] == identity
    geometry, visual, targets, hard_flags, incremental, inc_hard, keys, markers = (
        [] for _ in range(8)
    )
    for row in study.rows["train"]:
        raw, features = study.prior_raw("train", "v4", row)
        ids = local_candidate_indices(raw)
        y, hard, iy, ih = training_labels(row, raw, ids, study.config["dress_dedup_iou"])
        keep = y >= 0
        ids = ids[keep]
        if not len(ids):
            continue
        stem = ROOT / "train_features" / row["image_id"].replace("/", "_")
        vector = stem.with_suffix(".npz")
        marker = stem.with_suffix(".json")
        assert read(marker) == dict(
            identity=identity, image_sha256=row["image_sha256"], ids=ids.tolist(),
            sha256=sha256_file(vector))
        markers.append([row["image_id"], sha256_file(marker)])
        with np.load(vector, allow_pickle=False) as data:
            visual.append(data["features"])
        geometry.append(features[ids])
        targets.extend(y[keep].tolist())
        hard_flags.extend(hard[keep].tolist())
        incremental.extend(iy[keep].tolist())
        inc_hard.extend(ih[keep].tolist())
        keys.extend([row["image_id"]] * len(ids))
    geometry = np.concatenate(geometry)
    visual = np.concatenate(visual)
    assert geometry.shape[1] == len(FEATURE_NAMES) and visual.shape[1] == 1024
    fused = np.concatenate((geometry, visual), axis=1)
    original_train = vv._train_linear
    original_choose = vv.choose_threshold
    torch.set_num_threads(2)

    results = {}
    try:
        for family, y, hard in (
            ("overall", targets, hard_flags),
            ("incremental", incremental, inc_hard),
        ):
            records = {}
            for factor in FACTORS:
                stats = {}
                inputs = fused if factor else geometry
                factors = np.ones(inputs.shape[1], np.float32)
                factors[len(FEATURE_NAMES):] = factor

                def diagnose(probabilities, labels, **kwargs):
                    order = np.argsort(-probabilities, kind="stable")
                    positives = np.cumsum(labels[order])
                    count = np.arange(1, len(order)+1)
                    ordered_scores = probabilities[order]
                    ends = np.flatnonzero(np.r_[ordered_scores[:-1] != ordered_scores[1:], True])
                    eligible = ends[ends >= 7]
                    best = eligible[np.argmax((positives/count)[eligible])]
                    stats.update(
                        best_eligible_precision=float(positives[best] / count[best]),
                        best_eligible_accepted=int(count[best]),
                        best_eligible_correct=int(positives[best]),
                        diagnostic_rank_ap=float(np.mean((positives/count)[labels[order] == 1])),
                    )
                    return original_choose(probabilities, labels, **kwargs)

                vv._train_linear = scaled_train(factors)
                vv.choose_threshold = diagnose
                _, report = vv.fit_verifier(
                    inputs, y, keys, hard_negative=hard, seed=42,
                    folds=5, min_precision=.80, min_accepts=8, l2=.03, hard_weight=2.)
                records[str(factor)] = dict(calibration=report, diagnostics=stats)
                print(family, factor, report["operating_point"], stats, flush=True)
            results[family] = records
    finally:
        vv._train_linear = original_train
        vv.choose_threshold = original_choose

    source = Path(__file__)
    output = dict(
        status="train_only_diagnostic", train_images=512, labeled_images=len(markers),
        geometry_columns=FEATURE_NAMES, visual_columns=["masked[0:512]", "context[512:1024]"],
        visual_scaling="multiply fold-standardized visual columns only",
        threshold_data="five image-grouped train folds", development_predictions_read=False,
        source_hashes={
            str(f): sha256_file(f) for f in (
                source, CONFIG, ROOT/"protocol.json", ROOT/"training_receipt.json",
                study.manifests["train"], Path(vv.__file__))
        },
        per_image_feature_markers_digest=digest(markers),
        groups_identity=identity, results=results,
    )
    source.with_name("diagnostic.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
