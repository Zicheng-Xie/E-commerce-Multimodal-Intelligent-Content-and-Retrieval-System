"""Intersect two independently trained views of the same frozen v4 region."""

from pathlib import Path

import numpy as np

from multimodal_ecommerce.dress_class_study import heads
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_protected_fusion_study import FusionStudy
from multimodal_ecommerce.dress_protected_output import append_dress_supplements
from multimodal_ecommerce.dress_protected_study import (
    Study, advancement, candidates_from_prediction, compact_with_delta,
    local_candidate_indices, local_predictions, summarize_records,
)
from multimodal_ecommerce.dress_visual_verifier import Verifier
from multimodal_ecommerce.grounded_segmentation import digest, gt_arrays, mapped_row, verify_input
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file

WINNER = "dual_clip_local"


class DualStudy(Study):
    def freeze(self):
        cfg = self.config
        fusion = FusionStudy(cfg["fusion_study"], cfg["fusion_config"])
        fg = Study(cfg["fg_study"], cfg["fg_config"])
        fusion_id, fg_id = fusion.freeze(), fg.freeze()
        model_keys = ("visual_checkpoint", "visual_backend")
        if (any(fusion.config[k] != cfg[k] or fg.config[k] != cfg["second_"+k] for k in model_keys)
                or any(ref.upstream_id != self.upstream_id for ref in (fusion, fg))):
            raise ValueError("Dual heads must use the sealed model and v4 assets")
        fields = ("max_supplements", "dress_dedup_iou", "min_dev_recoveries", "min_added_precision",
                  "min_dress_ap_gain", "min_dress_ap50_gain")
        if any(ref.config[k] != cfg[k] for k in fields for ref in (fusion, fg)):
            raise ValueError("Dual candidate must use the same gates and quotas")
        package = Path(__file__).parent
        files = [self.config_path, Path(__file__), Path("scripts/module3_dress_protected_dual.py"),
                 package / "dress_protected_dual_runtime.py"]
        models = []
        for ref, key, identity in ((fusion, cfg["fusion_head"], fusion_id), (fg, cfg["fg_head"], fg_id)):
            training = ref.root / "training_receipt.json"
            receipt = read(training)
            head = receipt["models"][key]
            file = Path(head["checkpoint"])
            if (receipt["identity"] != identity or not receipt["train_only"]
                    or receipt["training_images"] != 512 or head["threshold"] is None
                    or sha256_file(file) != head["sha256"]):
                raise ValueError("The dual-head inputs must have qualifying train-only cutoffs")
            files += [training, ref.root / "protocol.json", file]
            models.append(dict(key=key, protocol=identity, **head))
        protocol = dict(config=cfg, upstream_identity=self.upstream_id,
                        sources={str(f): sha256_file(f) for f in files},
                        models=models, gates="unchanged", inference_uses_gt=False,
                        rule="intersect_two_frozen_post_dedup_local_addition_sets_by_v4_index")
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / "protocol.json"
        if path.exists() and read(path) != protocol:
            raise ValueError("Dual-study identity changed")
        if not path.exists():
            atomic_json(path, protocol)
        return digest(protocol)


def load_dual_heads(study):
    protocol = read(study.root / "protocol.json")
    models = []
    for item in protocol["models"]:
        file = Path(item["checkpoint"])
        if sha256_file(file) != item["sha256"]:
            raise ValueError("Dual model bytes changed")
        head = Verifier.load(file)
        if head.threshold != item["threshold"]:
            raise ValueError("Dual threshold changed")
        models.append(head)
    return tuple(models)


def combine_dual(base, raw, geometry, ids, openclip_features, fg_features,
                 fusion_model, fg_model, dress_head, cfg):
    embedded = np.concatenate((geometry[ids], openclip_features), axis=1) if len(ids) else None
    first = local_predictions(base, raw, geometry, ids, embedded, fusion_model, dress_head, cfg)
    second = local_predictions(base, raw, geometry, ids, fg_features, fg_model, dress_head, cfg)
    n = len(base["labels"])
    agreed = set(second["linked_baseline_indices"][n:].tolist())
    kept = np.asarray([i for i in range(n, len(first["labels"]))
                       if first["linked_baseline_indices"][i] in agreed], dtype=np.int64)
    additions = candidates_from_prediction(first, kept)
    return append_dress_supplements(base, additions, source="dual_clip_agreement",
                                    linked_baseline_indices=first["linked_baseline_indices"][kept],
                                    max_supplements=cfg["max_supplements"],
                                    dress_mask_iou_threshold=cfg["dress_dedup_iou"])


def _load_view(root, identity, row, indices):
    base = root / "development_features" / row["image_id"].replace("/", "_")
    with_features, receipt_file = base.with_suffix(".npz"), base.with_suffix(".json")
    receipt = read(receipt_file)
    if (receipt["identity"] != identity or receipt["image_sha256"] != row["image_sha256"]
            or receipt["local_ids"] != indices.tolist()
            or receipt["sha256"] != sha256_file(with_features)):
        raise ValueError("Dual development view cache does not match the v4 proposals")
    with np.load(with_features, allow_pickle=False) as items:
        return items["local"].copy()


def development_dual(study, identity):
    test_output = study.root / "decision.json"
    if test_output.exists():
        existing = read(test_output)
        if (existing["identity"] != identity
                or any(sha256_file(Path(f)) != sha for f, sha in existing["evidence"].items())):
            raise ValueError("Dual development decision changed")
        return existing
    fixed, dress = heads(study.upstream)
    fusion, fg = load_dual_heads(study)
    protocol = read(study.root / "protocol.json")
    identities = [v["protocol"] for v in protocol["models"]]
    roots = [Path(study.config[k]) for k in ("fusion_study", "fg_study")]
    arms = {"v4": [], WINNER: []}
    additions = []
    for i, row in enumerate(study.rows["development"], 1):
        verify_input(row)
        raw, feats = study.prior_raw("development", "v4", row)
        base = study.score(raw, feats, fixed, dress)
        ids = local_candidate_indices(raw)
        openclip, context = None, None
        if len(ids):
            fused, context = [_load_view(p, key, row, ids) for p, key in zip(roots, identities)]
            if not np.array_equal(fused[:, :36], feats[ids]):
                raise ValueError("Fused geometry features differ from the v4 prediction")
            openclip = fused[:, 36:]
        result = combine_dual(base, raw, feats, ids, openclip, context, fusion, fg, dress, study.config)
        gt = gt_arrays(mapped_row(row))
        a, _ = compact_with_delta(row["image_id"], base, base, gt)
        b, changes = compact_with_delta(row["image_id"], base, result, gt)
        arms["v4"].append(a)
        arms[WINNER].append(b)
        additions.extend(changes)
        if i % 100 == 0:
            print("DUAL_DEVELOPMENT", i, 500, flush=True)
    metrics = {name: evaluate_curves(values, "mask_ious") for name, values in arms.items()}
    if metrics["v4"]["per_class"] != read(study.prior / "evaluation/development/metrics.json")["v4"]["per_class"]:
        raise ValueError("Dual dataset v4 output did not match frozen v4 AP")
    summary = summarize_records(additions)
    gate = advancement(metrics["v4"], metrics[WINNER], summary, study.config,
                        study.config["min_dev_recoveries"])
    output = study.root / "evaluation/development"
    output.mkdir(parents=True, exist_ok=True)
    contents = dict(metrics=metrics, summary={"v4": summarize_records([]), WINNER: summary},
                    gates={WINNER: gate}, additions={"v4": [], WINNER: additions},
                    run_receipt=dict(images=500, features_from_two_real_cached_encoders=True,
                                     original_prediction_receipts_verified=True, historical_v4_exact=True,
                                     protected_arrays_exact=True, new_detector_calls=0, new_segmenter_calls=0,
                                     prespecified_joint_rule=protocol["rule"]))
    files = []
    for name, payload in contents.items():
        file = output / (name + ".json")
        atomic_json(file, payload)
        files.append(file)
    bundle_file = study.root / "dual_bundle.json"
    atomic_json(bundle_file, dict(rule=protocol["rule"], models=protocol["models"]))
    training_file = study.root / "training_receipt.json"
    train = read(Path(study.config["fusion_study"]) / "training_receipt.json")
    atomic_json(training_file, dict(identity=identity, train_only=True, training_images=512,
        garments=train["garments"], negatives=train["negatives"], hard_negatives=train["hard_negatives"],
        models={"dual": dict(checkpoint=str(bundle_file), sha256=sha256_file(bundle_file),
                             threshold=study.config["min_added_precision"],
                             threshold_role="gate_metadata_each_actual_cutoff_in_bundle")}))
    files += [training_file, bundle_file]
    decision = dict(identity=identity, winner=WINNER if gate["passed"] else None,
                    selected=dict(kind="local", verifier="dual") if gate["passed"] else None,
                    ranked_variants=[WINNER], test_used=False, confirmation_used=False,
                    evidence={str(f): sha256_file(f) for f in files})
    atomic_json(test_output, decision)
    return decision
