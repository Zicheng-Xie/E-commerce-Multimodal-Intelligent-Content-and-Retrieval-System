"""Run the frozen candidate on the known 5000 and reserved 1000 in order."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np

from multimodal_ecommerce.ap50_head import extract_features
from multimodal_ecommerce.dress_binary import probability
from multimodal_ecommerce.dress_class_inference import DressPromptPredictor
from multimodal_ecommerce.dress_class_study import checkpoints, heads
from multimodal_ecommerce.dress_inference import atomic_json, instrument, read
from multimodal_ecommerce.dress_protected_output import FIELDS, assert_protected_output
from multimodal_ecommerce.dress_protected_retrieval import LongDressProbe
from multimodal_ecommerce.dress_protected_study import (
    COUNTS,
    Study,
    advancement,
    compact_with_delta,
    cropable_indices,
    encode_indices,
    load_verifiers,
    local_candidate_indices,
    local_predictions,
    long_predictions,
    summarize_records,
)
from multimodal_ecommerce.grounded_segmentation import (
    digest,
    file_bundle_identity,
    gt_arrays,
    load_prediction,
    mapped_row,
    save_prediction,
    verify_input,
)
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file

FORWARDS = ("dino", "sam_encode", "sam_decode")
FRESH_SPLITS = ("formal", "confirmation")
OUTPUT_KEYS = ("metrics", "summary", "gates", "additions", "run_receipt")
VISUAL_BATCH_SIZE = 16


def _development_decision(study, protocol_id, decision):
    path = study.root / "decision.json"
    if not path.is_file() or read(path) != decision:
        raise ValueError("Fresh inference requires the frozen development decision")
    winner, variant = decision["winner"], decision["selected"]
    if (decision["identity"] != protocol_id or not winner or not variant
            or winner not in decision["ranked_variants"]
            or variant["kind"] not in ("local", "local_consensus", "conditional")
            or decision["test_used"] or decision["confirmation_used"]):
        raise ValueError("Fresh inference requires an eligible development winner")
    for filename, expected in decision["evidence"].items():
        if sha256_file(Path(filename)) != expected:
            raise ValueError("Frozen development evidence changed: " + filename)
    gates = read(study.root / "evaluation/development/gates.json")
    if not gates[winner]["passed"]:
        raise ValueError("Development winner failed its advancement gate")
    train = read(study.root / "training_receipt.json")
    if train["identity"] != protocol_id or not train["train_only"] or train["training_images"] != COUNTS["train"]:
        raise ValueError("Fresh inference requires the frozen train-only verifier")
    model = train["models"][variant["verifier"]]
    if model["threshold"] is None or decision["evidence"].get(model["checkpoint"]) != model["sha256"]:
        raise ValueError("Selected verifier is not linked to the development decision")
    return sha256_file(path), train


def _finalized(study, stage, identity):
    split, winner = stage["split"], stage["winner"]
    report = study.root / "evaluation" / split
    seal = report / "seal.json"
    if not seal.exists():
        return None
    value = read(seal)
    if value["identity"] != identity or value["images"] != COUNTS[split]:
        raise ValueError("Fresh evaluation identity mismatch")
    expected = {str(report / (key + ".json")) for key in OUTPUT_KEYS}
    if set(value["files"]) != expected:
        raise ValueError("Fresh evaluation evidence is incomplete")
    for name, sha in value["files"].items():
        if sha256_file(Path(name)) != sha:
            raise ValueError("Fresh evaluation evidence changed: " + name)
    receipt = read(report / "run_receipt.json")
    if (receipt["stage_identity"] != identity or receipt["images"] != COUNTS[split]
            or receipt["baseline_calls"]["dino"] != COUNTS[split]
            or receipt["historical_predictions_reused"] or receipt["inference_uses_gt"]):
        raise ValueError("Fresh evaluation receipt cannot prove complete real inference")
    receipts = []
    for row in study.rows[split]:
        if _completed(study, stage, identity, row) is None:
            raise ValueError("A sealed stage is missing an image receipt")
        receipts.append([row["image_id"], sha256_file(_paths(study, split, row)[2])])
    if digest(receipts) != receipt["per_image_receipts_digest"]:
        raise ValueError("Image receipts changed after the stage was sealed")
    return read(report / "gates.json")[winner]


def _stage_protocol(study, protocol_id, decision, split, *, prepare):
    if split not in FRESH_SPLITS:
        raise ValueError("Only the frozen formal and confirmation splits are eligible")
    decision_sha, training = _development_decision(study, protocol_id, decision)
    cfg, stage_dir = study.config, study.root / "stage_protocols"
    stage_file = stage_dir / (split + ".json")
    formal_seal_sha = None
    if not cfg.get("known5000", True):
        raise ValueError("The configuration does not authorize a fresh formal run")
    if split == "confirmation":
        if not cfg.get("reserve1000_after_known5000", True):
            raise ValueError("The configuration does not authorize reserved confirmation")
        formal_stage, formal_id, _ = _stage_protocol(study, protocol_id, decision, "formal", prepare=False)
        formal_gate = _finalized(study, formal_stage, formal_id)
        if formal_gate is None or not formal_gate["passed"]:
            raise ValueError("Reserved confirmation requires a complete passing formal run")
        formal_seal_sha = sha256_file(study.root / "evaluation/formal/seal.json")
    stage = dict(
        schema_version=1, split=split, images=COUNTS[split], workers=cfg["workers"],
        protocol_identity=protocol_id, decision_sha256=decision_sha,
        manifest_sha256=sha256_file(study.manifests[split]),
        runtime_sha256=sha256_file(Path(__file__)), winner=decision["winner"],
        variant=decision["selected"], formal_seal_sha256=formal_seal_sha,
        visual_batch_size=VISUAL_BATCH_SIZE, new_predictions_required=True,
    )
    if stage_file.exists():
        if read(stage_file) != stage:
            raise ValueError("Frozen fresh inference dependencies have changed")
    elif prepare:
        stage_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(stage_file, stage)
    else:
        raise ValueError("No prepared fresh stage found")
    return stage, digest(stage), training


def _paths(study, split, row):
    name = row["image_id"].replace("/", "_")
    stem = study.root / "fresh" / split / name
    return stem.with_suffix(".v4.npz"), stem.with_suffix(".npz"), stem.with_suffix(".json")


def _calls_expected(instances, batch):
    return dict(dino=1, sam_encode=int(instances > 0), sam_decode=(instances + batch - 1)//batch)


def _completed(study, stage, stage_id, row):
    v4_path, combined_path, receipt_path = _paths(study, stage["split"], row)
    if not receipt_path.exists():
        return None
    rec = read(receipt_path)
    if (rec["stage_identity"] != stage_id or rec["split"] != stage["split"]
            or rec["winner"] != stage["winner"] or rec["image_id"] != row["image_id"]
            or rec["image_sha256"] != row["image_sha256"]
            or rec["annotation_sha256"] != row["annotation_sha256"]
            or rec["historical_prediction_reused"] or rec["inference_gt_used"]
            or not 0 <= rec["supplements"] <= study.config["max_supplements"]):
        raise ValueError("Fresh inference receipt changed: " + row["image_id"])
    _verify_model_calls(study, stage, rec)
    if (sha256_file(v4_path) != rec["baseline_prediction_sha256"]
            or sha256_file(combined_path) != rec["combined_prediction_sha256"]):
        raise ValueError("Fresh prediction bytes changed: " + row["image_id"])
    return rec


def _verify_model_calls(study, stage, rec):
    batch = study.base_config["box_batch_size"]
    if rec["baseline_calls"] != _calls_expected(rec["instances"], batch):
        raise ValueError("Missing real v4 detector or segmenter execution")
    long = rec["conditional"]
    if long is not None and stage["variant"]["kind"] == "conditional":
        expected = (
            _calls_expected(long["long_instances"], batch) if long["triggered"]
            else {key: 0 for key in FORWARDS}
        )
        if long["calls"] != expected:
            raise ValueError("Missing real conditional detector or segmenter execution")
    elif long is not None or stage["variant"]["kind"] == "conditional":
        raise ValueError("Conditional execution does not match the frozen winner")
    visual_batch = stage["visual_batch_size"]
    if rec["visual_batches"] != (2*rec["visual_candidates"] + visual_batch - 1)//visual_batch:
        raise ValueError("Missing real crop-encoder execution")


def _infer_image(study, stage, row, predictor, calls, encoder, vision_calls,
                 fixed, dress, model, probe, old_binary):
    from PIL import Image

    image_path = Path(row["image_path"])
    if sha256_file(image_path) != row["image_sha256"]:
        raise ValueError("Frozen image bytes changed: " + row["image_id"])
    started = time.perf_counter()
    for name in FORWARDS:
        calls[name] = 0
    vision_calls[0] = 0
    predictions, timing = predictor.predict(str(image_path), ("G0",))
    raw = predictions["G0"]
    real_base_calls = dict(calls)
    features = extract_features(str(image_path), raw)
    base = study.score(raw, features, fixed, dress)

    visual_seconds = 0.
    if stage["variant"]["kind"] == "conditional":
        proposed, ids, conditional = probe(str(image_path), base)
        view = proposed
        ids = cropable_indices(view, ids)
        conditional["cropable_indices"] = ids.tolist()
    else:
        ids = local_candidate_indices(raw)
        if stage["variant"]["kind"] == "local_consensus":
            ids = ids[probability(features, old_binary)[ids] >= .85]
        conditional = None
        view = raw
    encoded = None
    if len(ids):
        visual_start = time.perf_counter()
        with Image.open(image_path) as image:
            encoded = encode_indices(encoder, image.convert("RGB"), view, ids)
        visual_seconds = time.perf_counter() - visual_start
    if probe is None:
        final = local_predictions(base, raw, features, ids, encoded, model, dress, study.config)
    else:
        final = long_predictions(base, view, ids, encoded, model, study.config)
    assert_protected_output(base, final)
    n = len(base["labels"])
    if not all(np.array_equal(base[k], final[k][:n]) for k in FIELDS):
        raise ValueError("The v4 output prefix changed")
    rec = dict(instances=n, supplements=len(final["labels"])-n, baseline_calls=real_base_calls,
               conditional=conditional, visual_candidates=len(ids), visual_batches=vision_calls[0],
               baseline_timing=timing, visual_seconds=visual_seconds,
               wall_seconds=time.perf_counter()-started,
               max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    _verify_model_calls(study, stage, rec)
    return base, final, rec


def fresh_worker(root, config, split, shard, workers):
    """Create one exclusive lane of atomically committed real-model predictions."""
    from module3_grounded_prompt import exclusive
    from multimodal_ecommerce.dress_visual_verifier import FrozenCropEncoder

    study = Study(root, config)
    protocol_id = study.freeze()
    decision = read(study.root / "decision.json")
    stage, stage_id, train = _stage_protocol(study, protocol_id, decision, split, prepare=False)
    if workers != stage["workers"] or not 0 <= shard < workers:
        raise ValueError("Worker lane differs from the frozen assignment")
    lane = study.rows[split][shard::workers]
    with exclusive(study.root / "locks" / split / f"worker_{shard}"):
        missing = [row for row in lane if _completed(study, stage, stage_id, row) is None]
        if not missing:
            print("ALREADY_COMPLETE", split, shard, len(lane), flush=True)
            return
        for name in ("dino", "sam"):
            if (file_bundle_identity(study.base_config[f"{name}_path"])
                    != study.upstream["models"][name]):
                raise ValueError("Pretrained model assets changed")
        predictor = DressPromptPredictor(study.base_config, "dress")
        calls = instrument(predictor)
        fixed, dress = heads(study.upstream)
        selected = stage["variant"]
        model = load_verifiers(train)[selected["verifier"]]
        probe = (
            LongDressProbe(study.base_config, fixed, dress, predictor=predictor, calls=calls)
            if selected["kind"] == "conditional" else None
        )
        old_binary = (
            checkpoints(read(study.prior / "training.json"))[42]
            if selected["kind"] == "local_consensus" else None
        )
        encoder = FrozenCropEncoder(study.config["visual_checkpoint"],
                                    batch_size=stage["visual_batch_size"], threads=2,
                                    backend=study.config["visual_backend"])
        vision_calls = [0]

        def count_vision(_module, _inputs):
            vision_calls[0] += 1

        hook = encoder.model.register_forward_pre_hook(count_vision)
        try:
            for i, row in enumerate(missing, 1):
                base, final, record = _infer_image(
                    study, stage, row, predictor, calls, encoder, vision_calls,
                    fixed, dress, model, probe, old_binary,
                )
                v4_path, combined_path, receipt_path = _paths(study, split, row)
                v4_path.parent.mkdir(parents=True, exist_ok=True)
                hw = (row["height"], row["width"])
                save_prediction(v4_path, base, hw)
                save_prediction(combined_path, final, hw)
                record.update(
                    stage_identity=stage_id, split=split, winner=stage["winner"],
                    image_id=row["image_id"], image_sha256=row["image_sha256"],
                    annotation_sha256=row["annotation_sha256"],
                    baseline_prediction_sha256=sha256_file(v4_path),
                    combined_prediction_sha256=sha256_file(combined_path),
                    historical_prediction_reused=False, inference_gt_used=False,
                )
                atomic_json(receipt_path, record)
                _completed(study, stage, stage_id, row)
                if i % 25 == 0 or i == len(missing):
                    print("FRESH", split, shard, i, len(missing), row["image_id"], flush=True)
        finally:
            hook.remove()


def _start_workers(study, stage):
    log_dir = study.root / "worker_logs"
    log_dir.mkdir(exist_ok=True)
    processes, handles = [], []
    split = stage["split"]
    try:
        for shard in range(stage["workers"]):
            log = (log_dir / f"{split}_{shard}.log").open("a", encoding="utf-8")
            handles.append(log)
            command = [
                sys.executable, "scripts/module3_dress_protected.py", "worker",
                "--config", str(study.config_path), "--output", str(study.root),
                "--split", split, "--shard", str(shard), "--workers", str(stage["workers"]),
            ]
            processes.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
        while True:
            codes = [proc.poll() for proc in processes]
            if any(code not in (None, 0) for code in codes):
                raise RuntimeError(f"Fresh {split} worker failed. See {log_dir}")
            if all(code == 0 for code in codes):
                return
            time.sleep(1)
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
        for proc in processes:
            proc.wait()
        for log in handles:
            log.close()


def _verify_formal_baseline(study, metric):
    prior = Path(study.upstream["config"]["parent_study"])
    manifest = prior / "subsets/formal.jsonl"
    if sha256_file(manifest) != sha256_file(study.manifests["formal"]):
        raise ValueError("Known 5000 split does not match the frozen v4 study")
    history = read(prior / "evaluation/formal/metrics.json")["candidate"]
    if history["per_class"] != metric["per_class"]:
        raise ValueError("The fresh v4 baseline did not exactly reproduce the known 5000 metrics")


def _evaluate(study, stage, stage_id):
    from module3_class_regression import _mask_overlaps

    split, winner = stage["split"], stage["winner"]
    baseline_rows, combined_rows, additions = [], [], []
    baseline_calls, conditional_calls, all_counts = Counter(), Counter(), Counter()
    images = study.rows[split]
    max_rss, walls = 0, 0.
    pred_receipts = []
    for row in images:
        record = _completed(study, stage, stage_id, row)
        if record is None:
            raise ValueError("Evaluation cannot run before the complete fresh pass")
        base_file, final_file, rec_file = _paths(study, split, row)
        base, combined = load_prediction(base_file), load_prediction(final_file)
        if (len(base["labels"]) != record["instances"]
                or len(combined["labels"])-len(base["labels"]) != record["supplements"]):
            raise ValueError("Stored output and model receipts disagree")
        # GT is read only by this evaluator, after both predictions are committed.
        verify_input(row)
        gt = gt_arrays(mapped_row(row))
        overlaps = _mask_overlaps(base["masks"], gt[1])
        a, _ = compact_with_delta(row["image_id"], base, base, gt, overlaps)
        b, edits = compact_with_delta(row["image_id"], base, combined, gt, overlaps)
        baseline_rows.append(a)
        combined_rows.append(b)
        additions.extend(edits)
        baseline_calls.update(record["baseline_calls"])
        conditional = record["conditional"]
        if conditional is not None:
            conditional_calls.update(conditional["calls"])
            all_counts["conditional_trigger_images"] += int(conditional["triggered"])
        all_counts.update({key: record[key] for key in ("visual_batches", "visual_candidates", "supplements")})
        max_rss = max(max_rss, record["max_rss_bytes"])
        walls += record["wall_seconds"]
        pred_receipts.append([row["image_id"], sha256_file(rec_file)])
    if baseline_calls["dino"] != COUNTS[split]:
        raise ValueError("Missing complete real v4 execution")
    metrics = {
        "v4": evaluate_curves(baseline_rows, "mask_ious"),
        winner: evaluate_curves(combined_rows, "mask_ious"),
    }
    if split == "formal":
        _verify_formal_baseline(study, metrics["v4"])
    summary = summarize_records(additions)
    gate = advancement(metrics["v4"], metrics[winner], summary, study.config,
                       study.config["min_dev_recoveries"])
    report = study.root / "evaluation" / split
    report.mkdir(parents=True, exist_ok=True)
    values = dict(
        metrics=metrics, summary={"v4": summarize_records([]), winner: summary},
        gates={winner: gate}, additions={"v4": [], winner: additions},
        run_receipt=dict(
            images=len(images), stage_identity=stage_id, frozen_winner=winner,
            split_role="known_regression" if split == "formal" else "reserved_confirmation",
            baseline_calls=dict(baseline_calls),
            conditional_calls={key: conditional_calls[key] for key in FORWARDS},
            actual_calls={key: baseline_calls[key]+conditional_calls[key] for key in FORWARDS},
            counts=dict(all_counts), summed_image_seconds=walls, max_worker_rss_bytes=max_rss,
            per_image_receipts_digest=digest(pred_receipts),
            historical_predictions_reused=False, inference_uses_gt=False,
            protected_arrays_exact=True, known_v4_parity_exact=split == "formal",
        ),
    )
    evidence = {}
    for key, value in values.items():
        path = report / (key + ".json")
        atomic_json(path, value)
        evidence[str(path)] = sha256_file(path)
    atomic_json(report / "seal.json", dict(identity=stage_id, images=len(images), files=evidence))
    return gate


def run_fresh(study, protocol_id, decision, split):
    """Run only the frozen eligible winner and return this stage's advancement gate."""
    from module3_grounded_prompt import exclusive

    with exclusive(study.root / "locks" / f"coordinator_{split}"):
        if study.freeze() != protocol_id:
            raise ValueError("Development protocol changed before fresh execution")
        stage, identity, _ = _stage_protocol(study, protocol_id, decision, split, prepare=True)
        finalized = _finalized(study, stage, identity)
        if finalized is not None:
            return finalized
        _start_workers(study, stage)
        return _evaluate(study, stage, identity)
