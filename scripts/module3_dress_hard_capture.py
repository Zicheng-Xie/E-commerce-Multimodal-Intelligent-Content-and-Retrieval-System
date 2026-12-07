"""Resumable frozen-model feature and prediction capture."""

import argparse
from collections import Counter
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch

from module3_dress_hard_data import COUNTS, ROOT, order, prepare
from module3_grounded_prompt import exclusive
from multimodal_ecommerce.dress_admission_study import AdmissionInputs, _assemble
from multimodal_ecommerce.dress_class_inference import DressPromptPredictor
from multimodal_ecommerce.dress_conditional_lora import LOOSE_CUTOFFS, hem_stability
from multimodal_ecommerce.dress_conditional_lora_capture import frozen_decoder
from multimodal_ecommerce.dress_guard_edges import decode, snapshot_embedding
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_protected_dual_study import _load_view
from multimodal_ecommerce.dress_protected_study import atomic_npz
from multimodal_ecommerce.grounded_segmentation import digest, iter_rows, load_prediction, save_prediction
from multimodal_ecommerce.module3_conditional_release import CURRENT_CONDITIONAL, load_conditional_release
from multimodal_ecommerce.module3_conditional_runtime import ConditionalGuardPredictor
from multimodal_ecommerce.segmentation import sha256_file

PROTECTED = ("labels", "scores", "masks", "boxes")


def inputs(study, root, role):
    if role == "parity":
        known = {r["image_id"]: r for r in study.rows["development"]}
        anchors = ["validation/010948", "validation/014048", "validation/000831"]
        rest = sorted((r for i, r in known.items() if i not in anchors), key=lambda r: order(r, role))
        return [known[i] for i in anchors] + rest[:17]
    return list(iter_rows(root / "subsets" / f"{role}.jsonl"))


def protocol(study, root):
    manifest = prepare(study, root)
    value = dict(release_sha256=sha256_file(CURRENT_CONDITIONAL), cohorts=manifest["hashes"],
                 source_sha256={str(p): sha256_file(p) for p in (
                     Path(__file__), Path(__file__).with_name("module3_dress_hard_data.py"))},
                 gt_at_inference=False, feature_version=1)
    path = root / "capture_protocol.json"
    if path.is_file() and read(path) != value:
        raise ValueError("Capture protocol changed")
    if not path.is_file():
        atomic_json(path, value)
    return digest(value)


def paths(root, role, row):
    stem = root / "inputs" / role / row["image_id"].replace("/", "_")
    return stem.with_suffix(".npz"), stem.with_suffix(".features.npz"), stem.with_suffix(".json")


def receipt(root, role, row, identity):
    pred, features, marker = paths(root, role, row)
    if not marker.exists():
        return None
    value = read(marker)
    if (value["identity"] != identity or value["role"] != role or value["image_id"] != row["image_id"]
            or value["image_sha256"] != row["image_sha256"] or value["gt_at_inference"]
            or value["prediction_sha256"] != sha256_file(pred) or value["features_sha256"] != sha256_file(features)):
        raise ValueError("Frozen capture changed: " + row["image_id"])
    return value


class CachedInputs(AdmissionInputs):
    def _encode(self, model_index, image, masks, boxes):
        value = super()._encode(model_index, image, masks, boxes)
        self.embeddings[model_index] = value
        return value

    def _train_view(self, row, raw, ids, index):
        value = super()._train_view(row, raw, ids, index)
        self.embeddings[index] = value
        return value

    def read(self, role, row):
        self.embeddings = [None, None]
        if role == "train":
            value = self.training(row)
        elif role == "formal":
            value = self.historical(role, row)
        else:
            value = self.development(row)
            if len(value.indices):
                self.embeddings = [
                    _load_view(self.fusion_root, self.dev_identities[0], row, value.indices)[:, 36:],
                    _load_view(self.fg_root, self.dev_identities[1], row, value.indices),
                ]
        return value, self.embeddings


class Forward:
    """Observe the official image-only path and reuse its two visual features."""

    def __init__(self):
        self.predictor = ConditionalGuardPredictor()
        infer = self.predictor.infer
        original = infer.combine

        def store(base, raw, geometry, ids, openclip, fg, *args):
            self.pool = (base, raw, geometry, ids, openclip, fg)
            legacy = original(base, raw, geometry, ids, openclip, fg, *args)
            return legacy

        infer.combine = store

    def close(self):
        self.predictor.close()

    def predict(self, row):
        try:
            active, rec = self.predictor.predict(row["image_path"])
            base, raw, geometry, ids, openclip, fg = self.pool
            infer = self.predictor.infer
            # LoRA changes only native class-3 masks; all local proposals and old links are identical.
            item = _assemble(row, base, raw, geometry, ids, openclip, fg,
                             (infer.fusion_model, infer.fg_model), infer.dress, infer.guard.config)
            return item, [openclip, fg], active, rec
        finally:
            self.pool = None


class Replay:
    """Run HQ logits only when the cached native quality makes LoRA possible."""

    def __init__(self, config):
        self.config = config
        self.predictor = None
        self.decoder = None

    @torch.inference_mode()
    def predict(self, item):
        raw = item.raw
        indices = np.flatnonzero((raw["labels"] == 3) & (raw["sam_quality"] < LOOSE_CUTOFFS[0]))
        calls = dict(dino=0, sam_encode=0, sam_decode=0, lora_decode=0)
        if not len(indices):
            return item.legacy, calls
        if self.predictor is None:
            self.predictor = DressPromptPredictor(self.config, "dress").engine.sam_predictor
        native = self.predictor
        with Image.open(item.row["image_path"]) as f:
            native.set_image(np.asarray(f.convert("RGB")))
        calls["sam_encode"] = 1
        try:
            size = self.config["box_batch_size"]
            hw = raw["masks"].shape[1:]
            boxes = native.transform.apply_boxes_torch(torch.as_tensor(raw["boxes"]), hw)
            selected = []
            for batch in np.unique(indices // size):
                start = int(batch * size)
                logits, quality, _ = native.predict_torch(point_coords=None, point_labels=None,
                    boxes=boxes[start:start+size], multimask_output=False, hq_token_only=True, return_logits=True)
                calls["sam_decode"] += 1
                for idx in indices[indices // size == batch]:
                    mask = logits[idx-start, 0].cpu().numpy()
                    if (not np.array_equal(mask > native.model.mask_threshold, raw["masks"][idx])
                            or float(quality[idx-start, 0]) != raw["sam_quality"][idx]):
                        raise ValueError("Replayed native HQ differs from sealed input")
                    if np.float32(hem_stability(mask, mask_threshold=native.model.mask_threshold)) < LOOSE_CUTOFFS[1]:
                        selected.append(idx)
            if not selected:
                return item.legacy, calls
            if self.decoder is None:
                self.decoder = frozen_decoder(native)
            output = item.legacy["masks"].copy()
            cache = snapshot_embedding(native)
            for start in range(0, len(selected), size):
                chunk = np.asarray(selected[start:start+size])
                logits = decode(native, self.decoder, cache, raw["boxes"][chunk]).cpu().numpy()
                masks = logits > native.model.mask_threshold
                valid = np.isfinite(logits).all(axis=(1, 2)) & masks.any(axis=(1, 2))
                output[chunk[valid]] = masks[valid]
                calls["lora_decode"] += 1
            return dict(item.legacy, masks=output), calls
        finally:
            native.reset_image()


def features(item, embeddings):
    if not len(item.indices):
        return np.empty((0, 0), dtype=np.float32)
    return np.column_stack((item.geometry[item.indices], *embeddings, item.probabilities)).astype(np.float32)


def same(left, right):
    return set(left) == set(right) and all(left[k].dtype == right[k].dtype and
                                          np.array_equal(left[k], right[k]) for k in left)


def worker(root, role, workers, shard):
    _, study, _ = load_conditional_release()
    identity = protocol(study, root)
    rows = inputs(study, root, role)[shard::workers]
    with exclusive(root / "locks" / role / str(shard)):
        pending = [row for row in rows if receipt(root, role, row, identity) is None]
        if not pending:
            return
        cached, replay, forward = CachedInputs(study), Replay(study.base_config), None
        fallback = role in ("development", "formal") and not read(root / "parity.json")["exact"]
        try:
            for index, row in enumerate(pending, 1):
                start = time.perf_counter()
                if sha256_file(Path(row["image_path"])) != row["image_sha256"]:
                    raise ValueError("Input image changed: " + row["image_id"])
                reused = (role in ("parity", "development", "formal") and not fallback
                          or role == "train" and row["cohort"] == "legacy")
                parity = None
                if reused:
                    item, embeddings = cached.read(role, row)
                    active, calls = (item.legacy, {}) if role == "train" else replay.predict(item)
                if role == "parity" or not reused:
                    if forward is None:
                        forward = Forward()
                    real, visual, result, raw_receipt = forward.predict(row)
                    real_calls = dict(raw_receipt["baseline_calls"],
                                      lora_decode=raw_receipt["conditional_lora"]["decoder_batches"])
                    if role == "parity":
                        parity = (same(active, result) and np.array_equal(item.indices, real.indices)
                                  and np.array_equal(features(item, embeddings), features(real, visual))
                                  and np.array_equal(item.scores, real.scores))
                        calls = {"replay": calls, "fresh": real_calls}
                    else:
                        item, embeddings, active, calls = real, visual, result, real_calls
                # Source proposals are already contained in the active native prefix.
                out, vectors, marker = paths(root, role, row)
                out.parent.mkdir(parents=True, exist_ok=True)
                save_prediction(out, active, (row["height"], row["width"]))
                atomic_npz(vectors, ids=item.indices, scores=item.scores, x=features(item, embeddings),
                           probabilities=item.probabilities, thresholds=cached.thresholds)
                atomic_json(marker, dict(identity=identity, role=role, image_id=row["image_id"],
                    image_sha256=row["image_sha256"], gt_at_inference=False, calls=calls, reused=reused,
                    exact=parity, seconds=time.perf_counter()-start, max_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    prediction_sha256=sha256_file(out), features_sha256=sha256_file(vectors)))
                if index % 25 == 0 or index == len(pending):
                    print(role, shard, index, len(pending), flush=True)
        finally:
            if forward is not None:
                forward.close()


def run(root, role, workers):
    _, study, _ = load_conditional_release()
    ident = protocol(study, root)
    if role == "confirmation" and not read(root / "formal_gate.json")["passed"]:
        raise ValueError("Independent capture requires passing historical regression")
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    start = time.perf_counter()
    with exclusive(root / "locks" / role / "coordinator"):
        children = []
        try:
            for shard in range(workers):
                with (logs / f"{role}_{shard}.log").open("a") as log:
                    children.append(subprocess.Popen([sys.executable, __file__, "worker", role, "--root", str(root),
                        "--workers", str(workers), "--shard", str(shard)], stdout=log, stderr=subprocess.STDOUT))
            while True:
                codes = [p.poll() for p in children]
                if any(c not in (None, 0) for c in codes):
                    raise RuntimeError(f"Capture failed for {role}: {codes}; see {logs}")
                if all(c == 0 for c in codes):
                    break
                time.sleep(1)
        finally:
            for p in children:
                if p.poll() is None:
                    p.terminate()
            for p in children:
                p.wait()
    rows = inputs(study, root, role)
    records = [receipt(root, role, row, ident) for row in rows]
    if any(record is None for record in records):
        raise ValueError("Incomplete role: " + role)
    counts = Counter()
    for record in records:
        if role != "parity":
            counts.update(record["calls"])
    result = dict(role=role, images=len(records), workers=workers, run_wall_seconds=time.perf_counter()-start,
                  summed_image_seconds=sum(r["seconds"] for r in records), calls=dict(counts),
                  fresh_images=sum(not r["reused"] for r in records), exact=all(r["exact"] for r in records)
                  if role == "parity" else None, max_worker_rss=max(r["max_rss"] for r in records),
                  receipts_sha256=digest(records))
    atomic_json(root / f"{role}.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "worker"))
    parser.add_argument("role", choices=(*COUNTS, "parity"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard < args.workers:
        parser.error("Invalid shard")
    if args.command == "run":
        run(args.root, args.role, args.workers)
    else:
        worker(args.root, args.role, args.workers, args.shard)
