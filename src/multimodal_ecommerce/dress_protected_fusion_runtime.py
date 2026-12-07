"""Fresh protected inference for the frozen geometry-and-visual verifier."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from multimodal_ecommerce.ap50_head import extract_features
from multimodal_ecommerce.dress_binary import probability
from multimodal_ecommerce.dress_class_inference import DressPromptPredictor
from multimodal_ecommerce.dress_class_study import checkpoints, heads
from multimodal_ecommerce.dress_inference import atomic_json, instrument, read
from multimodal_ecommerce.dress_protected_output import assert_protected_output
from multimodal_ecommerce.dress_protected_retrieval import LongDressProbe
from multimodal_ecommerce.dress_protected_runtime import (
    FORWARDS,
    _completed,
    _evaluate,
    _finalized,
    _paths,
    _stage_protocol,
    _verify_model_calls,
)
from multimodal_ecommerce.dress_protected_study import (
    CANONICAL,
    cropable_indices,
    encode_indices,
    load_verifiers,
    local_candidate_indices,
    local_predictions,
    long_predictions,
)
from multimodal_ecommerce.dress_visual_verifier import FrozenCropEncoder
from multimodal_ecommerce.grounded_segmentation import file_bundle_identity, save_prediction
from multimodal_ecommerce.segmentation import sha256_file


def _fused_features(geometry, encoded):
    if geometry.shape != (len(encoded), 36) or encoded.shape != (len(geometry), 1024):
        raise ValueError("Fusion requires the 36 v4 and two 512-dimensional crop features")
    return np.concatenate((geometry, encoded), axis=1)


class _FrozenInference:
    """Load one copy of every required frozen model in each worker."""

    def __init__(self, study, stage, training):
        self.study, self.stage = study, stage
        variant = stage["variant"]
        self.kind = variant["kind"]
        for key in ("dino", "sam"):
            if file_bundle_identity(study.base_config[f"{key}_path"]) != study.upstream["models"][key]:
                raise ValueError("Pretrained model assets changed")
        self.predictor = DressPromptPredictor(study.base_config, "dress")
        self.calls = instrument(self.predictor)
        self.fixed, self.dress = heads(study.upstream)
        self.verifier = load_verifiers(training)[variant["verifier"]]
        self.probe = (
            LongDressProbe(study.base_config, self.fixed, self.dress,
                           predictor=self.predictor, calls=self.calls)
            if self.kind == "conditional" else None
        )
        self.binary = (
            checkpoints(read(study.prior / "training.json"))[42]
            if self.kind == "local_consensus" else None
        )
        self.encoder = FrozenCropEncoder(study.config["visual_checkpoint"],
                                         batch_size=stage["visual_batch_size"], threads=2,
                                         backend=study.config["visual_backend"])
        self.visual_batches = 0
        self.hook = self.encoder.model.register_forward_pre_hook(self._count_vision_batch)

    def _count_vision_batch(self, _model, _inputs):
        self.visual_batches += 1

    def close(self):
        self.hook.remove()

    def __call__(self, image_path):
        started = time.perf_counter()
        for key in FORWARDS:
            self.calls[key] = 0
        self.visual_batches = 0
        predictions, timing = self.predictor.predict(str(image_path), ("G0",))
        raw = predictions["G0"]
        actual_v4 = dict(self.calls)
        geometry = extract_features(str(image_path), raw)
        base = self.study.score(raw, geometry, self.fixed, self.dress)

        if self.probe is None:
            candidates, conditional = raw, None
            ids = local_candidate_indices(raw)
            if self.binary is not None:
                ids = ids[probability(geometry, self.binary)[ids] >= .85]
            candidate_geometry = geometry
        else:
            candidates, eligible, conditional = self.probe(str(image_path), base)
            ids = cropable_indices(candidates, eligible)
            conditional["cropable_indices"] = ids.tolist()
            candidate_geometry = candidates["region_features"] if len(ids) else None

        encoded, visual_seconds = None, 0.
        if len(ids):
            start = time.perf_counter()
            with Image.open(image_path) as image:
                crops = encode_indices(self.encoder, image.convert("RGB"), candidates, ids)
            encoded = _fused_features(candidate_geometry[ids], crops)
            visual_seconds = time.perf_counter()-start
        if self.probe is None:
            result = local_predictions(base, raw, geometry, ids, encoded, self.verifier,
                                       self.dress, self.study.config)
        else:
            result = long_predictions(base, candidates, ids, encoded, self.verifier, self.study.config)
        assert_protected_output(base, result)
        n = len(base["labels"])
        if not all(np.array_equal(base[k], result[k][:n]) for k in CANONICAL):
            raise ValueError("Frozen v4 output prefix changed")
        record = dict(
            instances=n, supplements=len(result["labels"])-n, baseline_calls=actual_v4,
            conditional=conditional, visual_candidates=len(ids), visual_batches=self.visual_batches,
            baseline_timing=timing, visual_seconds=visual_seconds, fused_feature_dimensions=1060,
            wall_seconds=time.perf_counter()-started,
            max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        _verify_model_calls(self.study, self.stage, record)
        return base, result, record


def fresh_worker(root, config, split, shard, workers):
    """Run an exclusive image lane with the frozen fusion verifier."""
    from module3_grounded_prompt import exclusive
    from multimodal_ecommerce.dress_protected_fusion_study import FusionStudy

    study = FusionStudy(root, config)
    protocol_id = study.freeze()
    decision = read(study.root / "decision.json")
    stage, stage_id, training = _stage_protocol(study, protocol_id, decision, split, prepare=False)
    if workers != stage["workers"] or not 0 <= shard < workers:
        raise ValueError("Worker lane differs from the frozen assignment")
    assigned = study.rows[split][shard::workers]
    with exclusive(study.root / "locks" / split / f"worker_{shard}"):
        missing = [row for row in assigned if _completed(study, stage, stage_id, row) is None]
        if not missing:
            print("ALREADY_COMPLETE", split, shard, len(assigned), flush=True)
            return
        infer = _FrozenInference(study, stage, training)
        try:
            for i, row in enumerate(missing, 1):
                image_path = Path(row["image_path"])
                if sha256_file(image_path) != row["image_sha256"]:
                    raise ValueError("Frozen image bytes changed: " + row["image_id"])
                baseline, result, record = infer(image_path)
                v4_path, combined_path, receipt_path = _paths(study, split, row)
                v4_path.parent.mkdir(parents=True, exist_ok=True)
                dimensions = (row["height"], row["width"])
                save_prediction(v4_path, baseline, dimensions)
                save_prediction(combined_path, result, dimensions)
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
                    print("FRESH_FUSION", split, shard, i, len(missing), row["image_id"], flush=True)
        finally:
            infer.close()


def _start_workers(study, stage):
    split = stage["split"]
    log_dir = study.root / "worker_logs"
    log_dir.mkdir(exist_ok=True)
    children = []
    with ExitStack() as files:
        try:
            for shard in range(stage["workers"]):
                log = files.enter_context((log_dir / f"{split}_{shard}.log").open("a", encoding="utf-8"))
                command = [
                    sys.executable, "scripts/module3_dress_protected_fusion.py", "worker",
                    "--config", str(study.config_path), "--output", str(study.root),
                    "--split", split, "--shard", str(shard), "--workers", str(stage["workers"]),
                ]
                children.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
            while True:
                codes = [child.poll() for child in children]
                if any(code not in (None, 0) for code in codes):
                    raise RuntimeError(f"Fresh fusion {split} worker failed. See {log_dir}")
                if all(code == 0 for code in codes):
                    return
                time.sleep(1)
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
            for child in children:
                child.wait()


def run_fresh(study, protocol_id, decision, split):
    """Run the eligible fusion winner and return its sealed advancement gate."""
    from module3_grounded_prompt import exclusive

    with exclusive(study.root / "locks" / f"coordinator_{split}"):
        if study.freeze() != protocol_id:
            raise ValueError("Frozen fusion protocol changed before real inference")
        stage, identity, _ = _stage_protocol(study, protocol_id, decision, split, prepare=True)
        finalized = _finalized(study, stage, identity)
        if finalized is not None:
            return finalized
        _start_workers(study, stage)
        return _evaluate(study, stage, identity)
