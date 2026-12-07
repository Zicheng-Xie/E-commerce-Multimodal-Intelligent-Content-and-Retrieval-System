"""Fresh gated v4 inference with two independent frozen regional verifiers."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import hashlib
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from multimodal_ecommerce.ap50_head import extract_features
from multimodal_ecommerce.dress_class_inference import DressPromptPredictor
from multimodal_ecommerce.dress_class_study import heads
from multimodal_ecommerce.dress_inference import atomic_json, instrument, read
from multimodal_ecommerce.dress_protected_output import assert_protected_output
from multimodal_ecommerce.dress_protected_runtime import (
    FORWARDS,
    _completed,
    _evaluate,
    _finalized,
    _paths,
    _stage_protocol,
    _verify_model_calls,
)
from multimodal_ecommerce.dress_protected_study import CANONICAL, encode_indices, local_candidate_indices
from multimodal_ecommerce.dress_visual_verifier import (
    FGCLIP2_FILES,
    LAION_WEIGHTS_SHA256,
    FrozenCropEncoder,
)
from multimodal_ecommerce.grounded_segmentation import file_bundle_identity, save_prediction
from multimodal_ecommerce.segmentation import sha256_file

VISION_WEIGHTS = {
    "openclip": LAION_WEIGHTS_SHA256,
    "fgclip2": FGCLIP2_FILES["model.safetensors"],
}


def _verify_dual_calls(stage, rec):
    n, batch_size = rec["visual_candidates"], stage["visual_batch_size"]
    batches = (2*n + batch_size-1)//batch_size
    vision = rec["visual_calls"]
    if set(vision) != set(VISION_WEIGHTS):
        raise ValueError("Both frozen visual encoders must have execution records")
    for name, expected_sha in VISION_WEIGHTS.items():
        item = vision[name]
        if (item["batches"] != batches or item["crops"] != 2*n
                or item["checkpoint_sha256"] != expected_sha
                or bool(item["features_sha256"]) != bool(n)):
            raise ValueError(f"Invalid {name} visual execution receipt")


def _dual_completed(study, stage, identity, row):
    record = _completed(study, stage, identity, row)
    if record is not None:
        _verify_dual_calls(stage, record)
    return record


def _verify_variant(decision):
    if (decision.get("selected") or {}).get("kind") != "local":
        raise ValueError("Dual consensus uses only the frozen same-mask local branch")


class _DualInference:
    def __init__(self, study, stage):
        from multimodal_ecommerce.dress_protected_dual_study import combine_dual, load_dual_heads

        self.study, self.stage = study, stage
        self.combine = combine_dual
        for key in ("dino", "sam"):
            actual = file_bundle_identity(study.base_config[f"{key}_path"])
            if actual != study.upstream["models"][key]:
                raise ValueError("Pretrained model assets changed")
        self.predictor = DressPromptPredictor(study.base_config, "dress")
        self.calls = instrument(self.predictor)
        self.fixed, self.dress = heads(study.upstream)
        self.fusion_model, self.fg_model = load_dual_heads(study)
        cfg, batch_size = study.config, stage["visual_batch_size"]
        self.encoders = {
            "openclip": FrozenCropEncoder(cfg["visual_checkpoint"], batch_size=batch_size, threads=2,
                                         backend=cfg.get("visual_backend", "laion_openclip")),
            "fgclip2": FrozenCropEncoder(cfg["second_visual_checkpoint"], batch_size=batch_size, threads=2,
                                         backend=cfg.get("second_visual_backend", "fgclip2_native")),
        }
        self.visual_batches = Counter()
        self.hooks = [
            encoder.model.register_forward_pre_hook(self._counter(name))
            for name, encoder in self.encoders.items()
        ]

    def _counter(self, name):
        def count(_module, _inputs):
            self.visual_batches[name] += 1
        return count

    def close(self):
        for hook in self.hooks:
            hook.remove()

    def __call__(self, image_path):
        started = time.perf_counter()
        for key in FORWARDS:
            self.calls[key] = 0
        self.visual_batches.clear()
        predictions, timing = self.predictor.predict(str(image_path), ("G0",))
        raw = predictions["G0"]
        geometry = extract_features(str(image_path), raw)
        base = self.study.score(raw, geometry, self.fixed, self.dress)
        ids = local_candidate_indices(raw)
        visual_started = time.perf_counter()
        features = dict.fromkeys(self.encoders)
        if len(ids):
            with Image.open(image_path) as source:
                image = source.convert("RGB")
                features = {
                    name: encode_indices(encoder, image, raw, ids) for name, encoder in self.encoders.items()
                }
        visual_seconds = time.perf_counter()-visual_started
        output = self.combine(base, raw, geometry, ids, features["openclip"], features["fgclip2"],
                              self.fusion_model, self.fg_model, self.dress, self.study.config)
        assert_protected_output(base, output)
        instances = len(base["labels"])
        if not all(np.array_equal(base[k], output[k][:instances]) for k in CANONICAL):
            raise ValueError("Frozen v4 output prefix changed")
        visual_calls = {
            name: dict(
                batches=self.visual_batches[name], crops=2*len(ids),
                checkpoint_sha256=encoder.identity["files"]["model.safetensors"],
                features_sha256=(hashlib.sha256(features[name].tobytes(order="C")).hexdigest()
                                 if features[name] is not None else None),
            )
            for name, encoder in self.encoders.items()
        }
        record = dict(
            instances=instances, supplements=len(output["labels"])-instances, baseline_calls=dict(self.calls),
            conditional=None, visual_candidates=len(ids), visual_batches=self.visual_batches["openclip"],
            visual_calls=visual_calls, baseline_timing=timing,
            visual_seconds=visual_seconds,
            wall_seconds=time.perf_counter()-started,
            max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        _verify_model_calls(self.study, self.stage, record)
        _verify_dual_calls(self.stage, record)
        return base, output, record


def fresh_worker(root, config, split, shard, workers):
    """Run one exclusive, resumable worker lane with both visual heads."""
    from module3_grounded_prompt import exclusive
    from multimodal_ecommerce.dress_protected_dual_study import DualStudy

    study = DualStudy(root, config)
    protocol_id = study.freeze()
    decision = read(study.root / "decision.json")
    _verify_variant(decision)
    stage, stage_id, _ = _stage_protocol(study, protocol_id, decision, split, prepare=False)
    if workers != stage["workers"] or not 0 <= shard < workers:
        raise ValueError("Worker lane differs from the frozen assignment")
    assigned = study.rows[split][shard::workers]
    with exclusive(study.root / "locks" / split / f"worker_{shard}"):
        missing = [row for row in assigned if _dual_completed(study, stage, stage_id, row) is None]
        if not missing:
            print("ALREADY_COMPLETE", split, shard, len(assigned), flush=True)
            return
        infer = _DualInference(study, stage)
        try:
            for i, row in enumerate(missing, 1):
                path = Path(row["image_path"])
                if sha256_file(path) != row["image_sha256"]:
                    raise ValueError("Frozen image bytes changed: " + row["image_id"])
                baseline, output, rec = infer(path)
                v4_path, output_path, receipt_path = _paths(study, split, row)
                v4_path.parent.mkdir(parents=True, exist_ok=True)
                dimensions = (row["height"], row["width"])
                save_prediction(v4_path, baseline, dimensions)
                save_prediction(output_path, output, dimensions)
                rec.update(
                    stage_identity=stage_id, split=split, winner=stage["winner"],
                    image_id=row["image_id"], image_sha256=row["image_sha256"],
                    annotation_sha256=row["annotation_sha256"],
                    baseline_prediction_sha256=sha256_file(v4_path),
                    combined_prediction_sha256=sha256_file(output_path),
                    historical_prediction_reused=False, inference_gt_used=False,
                )
                atomic_json(receipt_path, rec)
                _dual_completed(study, stage, stage_id, row)
                if i % 25 == 0 or i == len(missing):
                    print("FRESH_DUAL", split, shard, i, len(missing), row["image_id"], flush=True)
        finally:
            infer.close()


def _start_workers(study, stage):
    split = stage["split"]
    log_dir = study.root / "worker_logs"
    log_dir.mkdir(exist_ok=True)
    children = []
    with ExitStack() as logs:
        try:
            for shard in range(stage["workers"]):
                log = logs.enter_context((log_dir / f"{split}_{shard}.log").open("a", encoding="utf-8"))
                command = [
                    sys.executable, "scripts/module3_dress_protected_dual.py", "worker",
                    "--config", str(study.config_path), "--output", str(study.root), "--split", split,
                    "--shard", str(shard), "--workers", str(stage["workers"]),
                ]
                children.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
            while True:
                codes = [child.poll() for child in children]
                if any(code not in (None, 0) for code in codes):
                    raise RuntimeError(f"Fresh dual {split} worker failed. See {log_dir}")
                if all(code == 0 for code in codes):
                    return
                time.sleep(1)
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
            for child in children:
                child.wait()


def _aggregate_visual_calls(study, stage, identity):
    counts = {name: Counter() for name in VISION_WEIGHTS}
    for row in study.rows[stage["split"]]:
        rec = _dual_completed(study, stage, identity, row)
        if rec is None:
            raise ValueError("A fresh dual-encoder receipt is missing")
        for name, sums in counts.items():
            visual = rec["visual_calls"][name]
            sums.update(batches=visual["batches"], crops=visual["crops"],
                        images=int(visual["batches"] > 0))
    return {name: dict(sums, checkpoint_sha256=VISION_WEIGHTS[name]) for name, sums in counts.items()}


def run_fresh(study, protocol_id, decision, split):
    """Run the eligible dual winner and audit both encoders for each accepted image."""
    from module3_grounded_prompt import exclusive

    _verify_variant(decision)
    with exclusive(study.root / "locks" / f"coordinator_{split}"):
        if study.freeze() != protocol_id:
            raise ValueError("Frozen dual protocol changed before real inference")
        stage, identity, _ = _stage_protocol(study, protocol_id, decision, split, prepare=True)
        gate = _finalized(study, stage, identity)
        if gate is None:
            _start_workers(study, stage)
        visual = _aggregate_visual_calls(study, stage, identity)
        if gate is None:
            gate = _evaluate(study, stage, identity)
        output = study.root / "evaluation" / split
        dual_receipt = output / "dual_visual_receipt.json"
        receipt = dict(stage_identity=identity, sealed_stage_sha256=sha256_file(output / "seal.json"),
                       images=len(study.rows[split]), counts=visual)
        if dual_receipt.exists():
            if read(dual_receipt) != receipt:
                raise ValueError("A completed dual-encoder receipt changed")
        else:
            atomic_json(dual_receipt, receipt)
        return gate
