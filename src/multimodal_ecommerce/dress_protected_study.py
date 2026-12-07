"""Protected dress additions on frozen Module 3 v4 outputs."""

from collections import Counter
from pathlib import Path
import tempfile

import numpy as np

from multimodal_ecommerce.ap50_head import head_probabilities
from multimodal_ecommerce.dress_binary import probability
from multimodal_ecommerce.dress_class_inference import load_fresh, verify
from multimodal_ecommerce.dress_class_study import checkpoints, heads
from multimodal_ecommerce.dress_inference import atomic_json, read, validate_manifests
from multimodal_ecommerce.dress_quality import score_branch
from multimodal_ecommerce.dress_repair import classification_targets
from multimodal_ecommerce.grounded_segmentation import digest, gt_arrays, iter_rows, mapped_row, verify_input
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file

METRICS = ("ap", "ap50", "ap75")
CANONICAL = ("boxes", "labels", "masks", "scores")
PROTECTED = (1, 2)
COUNTS = {"train": 512, "development": 500, "formal": 5000, "confirmation": 1000}


def atomic_npz(path, **arrays):
    with tempfile.NamedTemporaryFile(suffix=".npz", dir=path.parent, delete=False) as file:
        temp = Path(file.name)
    try:
        np.savez_compressed(temp, **arrays)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


class Study:
    """Resolve existing evidence without modifying it, and freeze a new study."""

    def __init__(self, root, config_path):
        self.root, self.config_path = Path(root), Path(config_path)
        self.config = read(config_path)
        self.prior = Path(self.config["prior_study"])
        self.upstream = verify(self.prior)
        self.upstream_id = digest(self.upstream)
        self.base_config = self.upstream["base"]
        if self.config["baseline_release"] != self.upstream["config"]["baseline_release"]:
            raise ValueError("Baseline differs from the verified v4 experiment")
        self.manifests = {
            s: self.prior / "subsets" / f"{s}.jsonl" for s in ("train", "development", "formal")
        }
        self.manifests["confirmation"] = Path(self.config["reserved_manifest"])
        self.rows = {s: sorted(iter_rows(p), key=lambda r: r["image_id"])
                     for s, p in self.manifests.items()}
        validate_manifests(
            {s: self.rows[s] for s in ("train", "development", "formal")}, COUNTS,
            self.rows["confirmation"])
        if (len(self.rows["confirmation"]) != COUNTS["confirmation"]
                or any(r["split"] != "validation" for r in self.rows["confirmation"])
                or len({r["image_id"] for r in self.rows["confirmation"]}) != COUNTS["confirmation"]):
            raise ValueError("Invalid confirmation manifest")

    def freeze(self):
        from multimodal_ecommerce import (
            dress_protected_output, dress_protected_retrieval, dress_visual_verifier,
        )

        files = [self.config_path, Path(__file__), Path("scripts/module3_dress_protected.py"),
                 Path(self.config["baseline_release"]), self.prior / "training.json",
                 self.prior / "evaluation/development/metrics.json",
                 Path("scripts/module3_class_regression.py"),
                 *(Path(m.__file__) for m in (dress_protected_output, dress_protected_retrieval,
                                              dress_visual_verifier)),
                 *self.manifests.values()]
        files += [Path(__file__).with_name(name + ".py") for name in (
            "dress_binary", "dress_class_study", "dress_repair", "regression_metrics",
            "dress_protected_runtime")]
        checkpoint = Path(self.config["visual_checkpoint"])
        files += sorted(p for p in checkpoint.rglob("*") if p.is_file())
        protocol = dict(config=self.config, upstream_identity=self.upstream_id,
                        files={str(f): sha256_file(f) for f in files},
                        device="cpu", inference_uses_gt=False,
                        development_from_verified_prior_model_outputs=True)
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / "protocol.json"
        if path.exists() and read(path) != protocol:
            raise ValueError("Frozen study dependencies have changed")
        if not path.exists():
            atomic_json(path, protocol)
        return digest(protocol)

    def prior_raw(self, split, arm, row):
        return load_fresh(self.prior, split, arm, row, self.upstream_id)

    def score(self, raw, features, fixed, dress):
        return score_branch(raw, features, raw, features, fixed, dress)


def candidates_from_prediction(prediction, indices, scores=None):
    indices = np.asarray(indices, dtype=np.int64)
    result = {k: prediction[k][indices] for k in CANONICAL}
    result["labels"] = np.full(len(indices), 3, dtype=prediction["labels"].dtype)
    if scores is not None:
        result["scores"] = np.asarray(scores, dtype=prediction["scores"].dtype)
    return result


def supplement_scores(raw, features, ids, dress):
    if not len(ids):
        return np.zeros(0, dtype=np.float32)
    return .5*raw["scores"][ids] + .5*head_probabilities(features[ids], dress)


def local_candidate_indices(raw):
    """Generate whole-mask proposals from existing upper/lower predictions."""
    # The learned image verifier sees all nonempty upper/lower regions. Its
    # abstention threshold and final output quota are the operating controls.
    return cropable_indices(raw, np.flatnonzero(np.isin(raw["labels"], PROTECTED)))


def cropable_indices(raw, indices):
    """Abstain on masks detached from their predicted box."""
    valid = []
    for index in indices:
        x0, y0 = np.floor(raw["boxes"][index, :2]).astype(int)
        x1, y1 = np.ceil(raw["boxes"][index, 2:]).astype(int)
        if raw["masks"][index, y0:y1, x0:x1].any():
            valid.append(index)
    return np.asarray(valid, dtype=np.int64)


def training_labels(row, raw, ids, dedup_iou):
    from module3_class_regression import _mask_overlaps

    gt, masks, _ = gt_arrays(mapped_row(row))
    overlaps = _mask_overlaps(raw["masks"][ids], masks)
    classes = classification_targets(gt, overlaps)
    y = np.where(classes < 0, -1, (classes == 3).astype(np.int64))
    dress_iou = overlaps[:, gt == 3].max(axis=1, initial=0.)
    part_iou = overlaps[:, gt != 3].max(axis=1, initial=0.)
    # Reject garment fragments and poorly linked proposals, even when GT
    # categories compete enough to rule out a positive.
    y[(y < 0) & (dress_iou < .25) & (part_iou >= .35)] = 0
    hard = (y == 0) & ((dress_iou >= .15) | ((gt == 1).any() and (gt == 2).any())
                      | ((gt == 3).any() and (gt != 3).any()))
    # Train a second head with the same eligibility as actual additions.
    # This matters when a clear dress is already detected by v4.
    base_dress = raw["masks"][raw["labels"] == 3]
    duplicates = (_mask_overlaps(raw["masks"][ids], base_dress) >= dedup_iou).any(axis=1)
    covered_gt = (_mask_overlaps(base_dress, masks) >= .5).any(axis=0)
    incremental = y.copy()
    for j in np.flatnonzero(y == 1):
        target = np.argmax(np.where(gt == 3, overlaps[j], -1.))
        if covered_gt[target]:
            incremental[j] = 0
    incremental[duplicates] = -1
    hard_incremental = (incremental == 0) & (hard | (y == 1))
    return y, hard, incremental, hard_incremental


def train(study, encoder, protocol_id):
    from PIL import Image
    from multimodal_ecommerce.dress_visual_verifier import fit_verifier

    path = study.root / "training_receipt.json"
    if path.exists():
        saved = read(path)
        if saved["identity"] != protocol_id:
            raise ValueError("Verifier training identity changed")
        return saved, load_verifiers(saved)
    feats_dir = study.root / "train_features"
    feats_dir.mkdir(exist_ok=True)
    features, labels, hard_negatives, image_keys, inc_labels, inc_hard = [], [], [], [], [], []
    for i, row in enumerate(study.rows["train"], 1):
        verify_input(row)
        raw, _ = study.prior_raw("train", "v4", row)
        ids = local_candidate_indices(raw)
        y, hard, iy, ihard = training_labels(row, raw, ids, study.config["dress_dedup_iou"])
        eligible = y >= 0
        ids, y, hard, iy, ihard = ids[eligible], y[eligible], hard[eligible], iy[eligible], ihard[eligible]
        if not len(ids):
            continue
        stem = feats_dir / row["image_id"].replace("/", "_")
        file, metadata = stem.with_suffix(".npz"), stem.with_suffix(".json")
        marker = dict(identity=protocol_id, image_sha256=row["image_sha256"], ids=ids.tolist())
        if metadata.exists():
            saved = read(metadata)
            if saved != dict(marker, sha256=sha256_file(file)):
                raise ValueError("Frozen train features changed")
            with np.load(file, allow_pickle=False) as data:
                encoded = data["features"].copy()
        else:
            with Image.open(row["image_path"]) as image:
                encoded = encoder.encode(image.convert("RGB"), raw["masks"][ids], raw["boxes"][ids])
            atomic_npz(file, features=encoded)
            atomic_json(metadata, dict(marker, sha256=sha256_file(file)))
        labels.extend(y.tolist())
        hard_negatives.extend(hard.tolist())
        inc_labels.extend(iy.tolist())
        inc_hard.extend(ihard.tolist())
        image_keys.extend([row["image_id"]]*len(y))
        features.append(encoded)
        if i % 50 == 0:
            print("TRAIN_FEATURES", i, 512, flush=True)
    x, y, hard = np.concatenate(features), np.asarray(labels), np.asarray(hard_negatives)
    records = {}
    for family, yy, hh in (("overall", y, hard),
                           ("incremental", np.asarray(inc_labels), np.asarray(inc_hard))):
        for precision in study.config["calibration_precision"]:
            name = f"{family}_p{round(precision * 100)}"
            verifier, validation = fit_verifier(x, yy, image_keys, hard_negative=hh,
                seed=study.config["seed"], folds=study.config["folds"], min_precision=precision,
                min_accepts=study.config["calibration_min_accepts"])
            file = study.root / f"verifier_{name}.npz"
            verifier.save(file)
            records[name] = dict(checkpoint=str(file), sha256=sha256_file(file),
                                 threshold=verifier.threshold, calibration=validation)
    receipt = dict(identity=protocol_id, training_images=512, images_with_samples=len(set(image_keys)),
                   garments=int(y.sum()), negatives=int((y == 0).sum()),
                   hard_negatives=int(hard.sum()), models=records, train_only=True)
    atomic_json(path, receipt)
    return receipt, load_verifiers(receipt)


def load_verifiers(receipt):
    from multimodal_ecommerce.dress_visual_verifier import Verifier

    output = {}
    for name, record in receipt["models"].items():
        path = Path(record["checkpoint"])
        if sha256_file(path) != record["sha256"]:
            raise ValueError("Changed verifier checkpoint")
        output[name] = Verifier.load(path)
    return output


def encode_indices(encoder, image, raw, ids):
    return encoder.encode(image, raw["masks"][ids], raw["boxes"][ids]) if len(ids) else None


def local_predictions(base, raw, features, indices, encoded, model, dress, cfg):
    from multimodal_ecommerce.dress_protected_output import append_dress_supplements

    keep = model.accept(encoded) if encoded is not None else np.zeros(0, dtype=bool)
    ids = indices[np.asarray(keep, dtype=bool)]
    supplement = candidates_from_prediction(raw, ids, supplement_scores(raw, features, ids, dress))
    return append_dress_supplements(
        base, supplement, linked_baseline_indices=ids, source="region_verifier",
        max_supplements=cfg["max_supplements"], dress_mask_iou_threshold=cfg["dress_dedup_iou"])


def binary_control(base, raw, features, model, threshold, dress, cfg):
    from multimodal_ecommerce.dress_protected_output import append_dress_supplements

    ids = np.flatnonzero(np.isin(raw["labels"], PROTECTED) & (probability(features, model) >= threshold)
                         & raw["masks"].any(axis=(1, 2)))
    proposals = candidates_from_prediction(raw, ids, supplement_scores(raw, features, ids, dress))
    return append_dress_supplements(base, proposals, source="old_binary",
        linked_baseline_indices=ids, max_supplements=cfg["max_supplements"],
        dress_mask_iou_threshold=cfg["dress_dedup_iou"])


def compact_with_delta(image_id, base, output, gt, original_overlaps=None, only_append=True):
    from module3_class_regression import _mask_overlaps
    from multimodal_ecommerce.dress_protected_output import assert_protected_output

    assert_protected_output(base, output)
    gl, gm, _ = gt
    n = len(base["labels"])
    if original_overlaps is None:
        original_overlaps = _mask_overlaps(base["masks"], gm)
    if only_append:
        if not all(np.array_equal(base[k], output[k][:n]) for k in CANONICAL):
            raise ValueError("The append-only baseline prefix changed")
        extra = _mask_overlaps(output["masks"][n:], gm)
        overlaps = np.concatenate((original_overlaps, extra), axis=0)
    else:
        overlaps = _mask_overlaps(output["masks"], gm)
    compact = dict(image_id=image_id, gt_labels=gl.tolist(), labels=output["labels"].tolist(),
                   scores=output["scores"].tolist(), mask_ious=overlaps.tolist())
    if not only_append:
        return compact, []

    # Count new recoveries against the original dress coverage. A second
    # candidate for the same garment counts as redundant, not a repair.
    base_dress = base["labels"] == 3
    covered = set(np.flatnonzero((original_overlaps[base_dress] >= .5).any(axis=0)))
    initial_coverage = covered.copy()
    original_whole_wrong = (original_overlaps[np.isin(base["labels"], PROTECTED)] >= .5).any(axis=0)
    classes = classification_targets(gl, overlaps[n:])
    records = []
    for j in range(n, len(output["labels"])):
        classes_agree = classes[j-n] == 3
        k = int(np.argmax(np.where(gl == 3, overlaps[j], -1.))) if classes_agree else None
        if k is None:
            tag = "real_upper_or_lower" if classes[j-n] in PROTECTED else "other_or_ambiguous"
        elif k in covered:
            tag = "redundant"
        else:
            tag = "recovered_wrong_class" if original_whole_wrong[k] else "recovered_new_mask"
            covered.add(k)
        records.append(dict(
            image_id=image_id, instance=j, outcome=tag, target=k,
            baseline_covered=k in initial_coverage if k is not None else False,
            confidence=float(output["scores"][j]), source=str(output["source"][j]),
            linked_baseline_instance=int(output["linked_baseline_indices"][j]),
            best_iou=float(overlaps[j].max(initial=0.))))
    return compact, records


def summarize_records(records):
    counts = Counter(x["outcome"] for x in records)
    real = counts["recovered_wrong_class"] + counts["recovered_new_mask"]
    return dict(added=len(records), recovered=real, counts=dict(counts),
                incremental_precision=(real / len(records)) if records else 0.)


def advancement(base, result, summary, cfg, min_recoveries):
    deltas = {c: {m: result["per_class"][c][m] - base["per_class"][c][m] for m in METRICS}
              for c in ("1", "2", "3")}
    checks = dict(
        protected_exact=all(result["per_class"][c] == base["per_class"][c] for c in ("1", "2")),
        dress_ap=deltas["3"]["ap"] >= cfg["min_dress_ap_gain"] - 1e-12,
        dress_ap50=deltas["3"]["ap50"] >= cfg["min_dress_ap50_gain"] - 1e-12,
        dress_ap75=deltas["3"]["ap75"] >= -1e-12,
        recovery_count=summary["recovered"] >= min_recoveries,
        repair_precision=summary["incremental_precision"] >= cfg["min_added_precision"],
        existing_whole_class_recovered=summary["counts"].get("recovered_wrong_class", 0) > 0,
    )
    return dict(passed=all(checks.values()), checks=checks, deltas=deltas)


def model_variants(verifiers):
    """Use fixed release-eligible arms. The prior models are controls only."""
    return {
        f"{kind}_{name}": dict(kind=kind, verifier=name)
        for kind in ("local", "local_consensus", "conditional")
        for name, model in verifiers.items()
        if model.threshold is not None
    }


def long_predictions(base, long, indices, encoded, model, cfg):
    from multimodal_ecommerce.dress_protected_output import append_dress_supplements

    accepted = model.accept(encoded) if encoded is not None else np.zeros(0, dtype=bool)
    ids = np.asarray(indices, dtype=np.int64)[np.asarray(accepted, dtype=bool)]
    candidates = candidates_from_prediction(long if long is not None else base, ids)
    return append_dress_supplements(base, candidates, source="conditional_long_prompt",
        max_supplements=cfg["max_supplements"], dress_mask_iou_threshold=cfg["dress_dedup_iou"])


def preliminary_cached(study, row, base, fixed, dress):
    from multimodal_ecommerce.dress_protected_retrieval import recovery_indices, recovery_pairs

    raw, x = study.prior_raw("development", "long_one_piece", row)
    long = study.score(raw, x, fixed, dress)
    pairs = recovery_pairs(base)
    return long, cropable_indices(long, recovery_indices(base, long, pairs=pairs)).tolist(), bool(pairs)


def development(study, encoder, protocol_id, training, verifiers):
    from PIL import Image
    from multimodal_ecommerce.dress_protected_output import splice_dress_control
    from module3_class_regression import _mask_overlaps

    output = study.root / "evaluation" / "development"
    output.mkdir(parents=True, exist_ok=True)
    path = study.root / "decision.json"
    if path.exists():
        result = read(path)
        if result["identity"] != protocol_id:
            raise ValueError("Frozen decision identity mismatch")
        for filename, sha256 in result["evidence"].items():
            if sha256_file(Path(filename)) != sha256:
                raise ValueError("Decision evidence changed")
        return result
    variants = model_variants(verifiers)
    fixed, dress = heads(study.upstream)
    old_models = checkpoints(read(study.prior / "training.json"))
    cases = {"v4": [], "isolated_long_control": [], "binary85_control": [], "binary95_control": [],
             **{name: [] for name in variants}}
    extras = {name: [] for name in cases}
    triggered, proposals = 0, 0
    encode_dir = study.root / "development_features"
    encode_dir.mkdir(exist_ok=True)
    for i, row in enumerate(study.rows["development"], 1):
        verify_input(row)
        raw, features = study.prior_raw("development", "v4", row)
        base = study.score(raw, features, fixed, dress)
        long, long_ids, triggered_here = preliminary_cached(study, row, base, fixed, dress)
        triggered += triggered_here
        proposals += len(long_ids)
        lids = local_candidate_indices(raw)
        marker = dict(identity=protocol_id, image_sha256=row["image_sha256"],
                      local_ids=lids.tolist(), conditional_ids=long_ids)
        stem = encode_dir / row["image_id"].replace("/", "_")
        file, sha_file = stem.with_suffix(".npz"), stem.with_suffix(".json")
        if sha_file.exists():
            if read(sha_file) != dict(marker, sha256=sha256_file(file)):
                raise ValueError("Stored development crop encoding changed")
            with np.load(file, allow_pickle=False) as arrays:
                local = arrays["local"].copy() if "local" in arrays else None
                conditional = arrays["conditional"].copy() if "conditional" in arrays else None
        elif variants and (len(lids) or len(long_ids)):
            with Image.open(row["image_path"]) as im:
                image = im.convert("RGB")
                local = encode_indices(encoder, image, raw, lids)
                conditional = encode_indices(encoder, image, long, long_ids)
            atomic_npz(file, **{k: v for k, v in (("local", local), ("conditional", conditional)) if v is not None})
            atomic_json(sha_file, dict(marker, sha256=sha256_file(file)))
        else:
            local, conditional = None, None
        results = {
            "v4": base,
            "isolated_long_control": splice_dress_control(base, long),
            "binary85_control": binary_control(base, raw, features, old_models[42], .85, dress, study.config),
            "binary95_control": binary_control(base, raw, features, old_models[42], .95, dress, study.config),
        }
        for name, variant in variants.items():
            verifier = verifiers[variant["verifier"]]
            if variant["kind"] in ("local", "local_consensus"):
                supported = (probability(features, old_models[42])[lids] >= .85
                             if variant["kind"] == "local_consensus" else np.ones(len(lids), bool))
                encoded = local[supported] if local is not None else None
                results[name] = local_predictions(base, raw, features, lids[supported], encoded,
                                                  verifier, dress, study.config)
            else:
                results[name] = long_predictions(base, long, long_ids, conditional, verifier, study.config)
        gt = gt_arrays(mapped_row(row))
        base_overlaps = _mask_overlaps(base["masks"], gt[1])
        for name, result in results.items():
            item, edits = compact_with_delta(row["image_id"], base, result, gt, base_overlaps,
                                             only_append=name != "isolated_long_control")
            cases[name].append(item)
            extras[name].extend(edits)
        if i % 50 == 0:
            print("DEVELOPMENT", i, 500, flush=True)
    metrics = {name: evaluate_curves(rows, "mask_ious") for name, rows in cases.items()}
    earlier = read(study.prior / "evaluation/development/metrics.json")["v4"]
    if metrics["v4"]["per_class"] != earlier["per_class"]:
        raise ValueError("Development replay failed to reproduce v4 exactly")
    summaries = {k: summarize_records(v) for k, v in extras.items() if k != "isolated_long_control"}
    gates = {name: advancement(metrics["v4"], metrics[name], summary, study.config,
                              study.config["min_dev_recoveries"])
             for name, summary in summaries.items() if name != "v4"}
    decision_order = sorted(variants, key=lambda name: (
        -metrics[name]["per_class"]["3"]["ap"], -metrics[name]["per_class"]["3"]["ap50"],
        -summaries[name]["incremental_precision"], variants[name]["kind"] != "local", name
    ))
    winner = next((name for name in decision_order if gates[name]["passed"]), None)
    output_payloads = dict(metrics=metrics, summary=summaries, gates=gates, additions=extras,
                           run_receipt=dict(images=500, new_detector_calls=0, new_segmenter_calls=0,
                                            prior_fwd_receipts_verified=True, frozen_v4_metrics_exact=True,
                                            exact_protected_arrays_checked=True,
                                            conditional_trigger_images=triggered, conditional_proposals=proposals))
    for key, value in output_payloads.items():
        atomic_json(output / f"{key}.json", value)
    decision_files = [output / f"{key}.json" for key in output_payloads]
    decision_files.append(study.root / "training_receipt.json")
    if winner:
        decision_files.append(Path(training["models"][variants[winner]["verifier"]]["checkpoint"]))
    decision = dict(identity=protocol_id, winner=winner, selected=variants[winner] if winner else None,
                    ranked_variants=decision_order, evidence={str(f): sha256_file(f) for f in decision_files},
                    known5000_role="exposed_regression", confirmation_used=False, test_used=False)
    atomic_json(path, decision)
    return decision


def write_report(study):
    path = study.root / "report.md"
    lines = ["# 连衣裙补充检测与上下装保护", "", "当前默认版本为 v4。", ""]
    train_file = study.root / "training_receipt.json"
    if train_file.exists():
        receipt = read(train_file)
        lines += [f"视觉头使用原 512 张官方 train。整件连衣裙正例 {receipt['garments']}、"
                  f"负例 {receipt['negatives']}、按规则标记难负例 {receipt['hard_negatives']}。"
                  "接受阈值按训练图分组作折外校准。", ""]
    for split in ("development", "formal", "confirmation"):
        out = study.root / "evaluation" / split
        if not (out / "metrics.json").exists():
            continue
        metrics, stats, gates = (read(out / (k+".json")) for k in ("metrics", "summary", "gates"))
        lines += [f"## {split}（{COUNTS[split]} 图）", "",
                  "|方案|连衣裙 AP|AP50|AP75|上下装精确保持|恢复 / 新增|门槛|",
                  "|---|---:|---:|---:|---|---:|---|"]
        for name, value in metrics.items():
            item = value["per_class"]["3"]
            exact = all(value["per_class"][c] == metrics["v4"]["per_class"][c] for c in ("1", "2"))
            counts = stats.get(name)
            changes = f"{counts['recovered']} / {counts['added']}" if counts and name != "v4" else "—"
            gate = "—" if name not in gates else ("通过" if gates[name]["passed"] else "未通过")
            if name.endswith("_control"):
                gate = "诊断对照"
            lines.append(f"|{name}|{item['ap']:.4%}|{item['ap50']:.4%}|{item['ap75']:.4%}|"
                         f"{'是' if exact else '否'}|{changes}|{gate}|")
        lines += ["", f"[指标](evaluation/{split}/metrics.json) · "
                  f"[新增目标核验](evaluation/{split}/summary.json) · "
                  f"[逐实例记录](evaluation/{split}/additions.json) · "
                  f"[运行收据](evaluation/{split}/run_receipt.json)", ""]
    decision = study.root / "decision.json"
    if decision.exists():
        selected = read(decision)["winner"]
        lines += [f"开发冻结方案为 {selected}。" if selected
                  else "无开发候选满足全部条件，本轮结束于 500 图。", ""]
    if (study.root / "result.json").exists():
        final = read(study.root / "result.json")
        lines.extend(["", "最终状态：" + final["status"] + "。"])
    lines += ["", "5000 图是已知回归集。独立确认使用冻结的 1000 图。官方 test 隔离。", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
