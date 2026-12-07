"""Train-only fusion of v4 detector/geometry features and frozen OpenCLIP features."""

from pathlib import Path

import numpy as np

from multimodal_ecommerce.dress_class_study import heads
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_protected_study import (
    Study, atomic_npz, encode_indices, load_verifiers, local_candidate_indices,
    model_variants, preliminary_cached, training_labels,
)
from multimodal_ecommerce.grounded_segmentation import digest, verify_input
from multimodal_ecommerce.segmentation import sha256_file


class FusionStudy(Study):
    def freeze(self):
        ref_root = Path(self.config["reference_study"])
        reference = Study(ref_root, self.config["reference_config"])
        identity = reference.freeze()
        if reference.config["visual_checkpoint"] != self.config["visual_checkpoint"]:
            raise ValueError("Fused visual cache and runtime checkpoints differ")
        fields = ("max_supplements", "dress_dedup_iou", "min_dev_recoveries",
                  "min_added_precision", "min_dress_ap_gain", "min_dress_ap50_gain")
        if any(reference.config[k] != self.config[k] for k in fields):
            raise ValueError("Fusion must use the same fixed gate and output rules")
        files = [Path(__file__), self.config_path, Path("scripts/module3_dress_protected_fusion.py"),
                 Path(__file__).with_name("dress_protected_fusion_runtime.py"),
                 Path(__file__).with_name("dress_protected_fusion_model.py"),
                 ref_root / "protocol.json", ref_root / "training_receipt.json"]
        protocol = dict(config=self.config, upstream_identity=self.upstream_id, visual_identity=identity,
                        files={str(f): sha256_file(f) for f in files},
                        feature_order=["v4_36_features", "masked_512", "context_512"],
                        development_from_verified_prior_model_outputs=True,
                        inference_uses_gt=False, device="cpu")
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / "protocol.json"
        if path.exists() and read(path) != protocol:
            raise ValueError("Frozen fusion dependencies changed")
        if not path.exists():
            atomic_json(path, protocol)
        return digest(protocol)


def train_fusion(study, identity):
    from multimodal_ecommerce.dress_protected_fusion_model import fit_fusion

    output = study.root / "training_receipt.json"
    if output.exists():
        receipt = read(output)
        if receipt["identity"] != identity:
            raise ValueError("Fusion training receipt identity changed")
        return receipt, load_verifiers(receipt)
    ref = Path(study.config["reference_study"])
    visual_identity = digest(read(ref / "protocol.json"))
    feats, ys, hards, keys, provenance = [], [], [], [], {}
    for row in study.rows["train"]:
        raw, raw_features = study.prior_raw("train", "v4", row)
        ids = local_candidate_indices(raw)
        y, h, _, _ = training_labels(row, raw, ids, study.config["dress_dedup_iou"])
        keep = y >= 0
        ids, y, h = ids[keep], y[keep], h[keep]
        if not len(ids):
            continue
        stem = ref / "train_features" / row["image_id"].replace("/", "_")
        data, receipt_path = stem.with_suffix(".npz"), stem.with_suffix(".json")
        record = read(receipt_path)
        if record != dict(identity=visual_identity, image_sha256=row["image_sha256"],
                          ids=ids.tolist(), sha256=sha256_file(data)):
            raise ValueError("Visual crop cache mismatches the exact v4 candidate IDs")
        with np.load(data, allow_pickle=False) as blob:
            encoded = blob["features"].copy()
        feats.append(np.concatenate((raw_features[ids], encoded), axis=1))
        ys.extend(y.tolist())
        hards.extend(h.tolist())
        keys.extend([row["image_id"]]*len(ids))
        provenance[row["image_id"]] = sha256_file(receipt_path)
    x, y, hard = np.concatenate(feats), np.asarray(ys), np.asarray(hards)
    models = {}
    for weight in study.config["visual_weights"]:
        for p in study.config["calibration_precision"]:
            name = f"fusion_w{round(100*weight)}_p{round(100*p)}"
            model, calibration = fit_fusion(x, y, keys, hard_negative=hard,
                visual_weight=weight, seed=study.config["seed"],
                folds=study.config["folds"], min_precision=p,
                min_accepts=study.config["calibration_min_accepts"])
            pth = study.root / f"verifier_{name}.npz"
            model.save(pth)
            models[name] = dict(checkpoint=str(pth), sha256=sha256_file(pth), threshold=model.threshold,
                                calibration=calibration)
    receipt = dict(identity=identity, train_only=True, training_images=len(study.rows["train"]),
                   images_with_samples=len(set(keys)), garments=int(y.sum()),
                   negatives=int((y == 0).sum()), hard_negatives=int(hard.sum()), models=models,
                   sources=provenance, visual_train_features_reused=True)
    atomic_json(output, receipt)
    return receipt, load_verifiers(receipt)


def encode_development_fusion(study, encoder, identity, verifiers):
    """Materialize the existing evaluator's feature contract without editing it."""
    from PIL import Image

    if not model_variants(verifiers) or (study.root / "decision.json").exists():
        return
    fixed, dress = heads(study.upstream)
    folder = study.root / "development_features"
    folder.mkdir(exist_ok=True)
    for i, row in enumerate(study.rows["development"], 1):
        verify_input(row)
        raw, geometry = study.prior_raw("development", "v4", row)
        base = study.score(raw, geometry, fixed, dress)
        long, long_ids, _ = preliminary_cached(study, row, base, fixed, dress)
        lids = local_candidate_indices(raw)
        marker = dict(identity=identity, image_sha256=row["image_sha256"],
                      local_ids=lids.tolist(), conditional_ids=long_ids)
        stem = folder / row["image_id"].replace("/", "_")
        file, sha_file = stem.with_suffix(".npz"), stem.with_suffix(".json")
        if sha_file.exists():
            if read(sha_file) != dict(marker, sha256=sha256_file(file)):
                raise ValueError("Fused development feature receipt changed")
            continue
        if not (len(lids) or len(long_ids)):
            continue
        with Image.open(row["image_path"]) as im:
            image = im.convert("RGB")
            local = encode_indices(encoder, image, raw, lids)
            conditional = encode_indices(encoder, image, long, long_ids)
        values = {}
        if local is not None:
            values["local"] = np.concatenate((geometry[lids], local), axis=1)
        if conditional is not None:
            _, long_geometry = study.prior_raw("development", "long_one_piece", row)
            values["conditional"] = np.concatenate((long_geometry[long_ids], conditional), axis=1)
        atomic_npz(file, **values)
        atomic_json(sha_file, dict(marker, sha256=sha256_file(file)))
        if i % 50 == 0:
            print("FUSION_DEVELOPMENT_EMBEDDINGS", i, 500, flush=True)
