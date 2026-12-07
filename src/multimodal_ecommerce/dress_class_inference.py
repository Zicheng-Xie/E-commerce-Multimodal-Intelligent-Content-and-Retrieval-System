"""Fresh, resumable annotation-free inference for the dress classification study."""

import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np

from multimodal_ecommerce.ap50_head import extract_features
from multimodal_ecommerce.dress_inference import atomic_json, instrument, read, validate_manifests
from multimodal_ecommerce.dress_quality import BranchPredictor
from multimodal_ecommerce.grounded_prompt import PromptGroundedPredictor, phrase_slots
from multimodal_ecommerce.grounded_segmentation import (
    ALIASES, GroundedPredictor, digest, file_bundle_identity, iter_rows, load_prediction,
    save_prediction, verify_input,
)
from multimodal_ecommerce.quality_adoption_release import load_current_release
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.segmentation_release import load_release


class DressPromptEngine(GroundedPredictor):
    def set_dress_phrase(self, phrase):
        self.aliases = (*ALIASES[:-1], (phrase, 3))
        self.prompt, self.prompt_slots, self.prompt_ids = phrase_slots(
            self.processor.tokenizer, self.aliases, self.dino.config.max_text_len
        )
        if phrase == "dress" and self.prompt_slots != self.slots:
            raise ValueError("Original prompt token slots differ from v4")
        self.original_prompt = phrase == "dress"

    def detect(self, image):
        if self.original_prompt:
            return super().detect(image)
        return PromptGroundedPredictor.detect(self, image)


class DressPromptPredictor(BranchPredictor):
    def __init__(self, base, phrase):
        self.engine = DressPromptEngine(base)
        self.engine.set_dress_phrase(phrase)


def prepare(root, config):
    root, config = Path(root), Path(config)
    if (root / "inference_protocol.json").exists():
        frozen = verify(root)
        if frozen["config"] != read(config):
            raise ValueError("Cannot resume with a different configuration")
        return frozen
    cfg = read(config)
    parent = Path(cfg["parent_study"])
    release = load_current_release(Path(cfg["baseline_release"]))
    base = load_release(Path(release["baseline_release"]))["parent"]["base"]
    manifests = {s: parent / "subsets" / f"{s}.jsonl" for s in cfg["counts"]}
    groups = {s: list(iter_rows(p)) for s, p in manifests.items()}
    validate_manifests(groups, cfg["counts"], list(iter_rows(cfg["reserved_manifest"])))
    files = [config, Path(__file__), Path(cfg["baseline_release"]), Path(cfg["reserved_manifest"]),
             *manifests.values(), *map(Path, release["evidence"])]
    files += [Path("src/multimodal_ecommerce") / f"{name}.py" for name in (
        "grounded_segmentation", "grounded_prompt", "dress_quality", "dress_inference",
        "ap50_head", "segmentation", "segmentation_release", "quality_adoption_release"
    )]
    models = {name: file_bundle_identity(base[f"{name}_path"]) for name in ("dino", "sam")}
    protocol = dict(config=cfg, base=base, models=models,
                    files={str(p): sha256_file(p) for p in files},
                    manifests={s: str(p) for s, p in manifests.items()}, created_unix=time.time())
    for split, p in manifests.items():
        target = root / "subsets" / f"{split}.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(p.read_bytes())
    atomic_json(root / "inference_protocol.json", protocol)
    return protocol


def verify(root):
    spec = read(root / "inference_protocol.json")
    for name, expected in spec["files"].items():
        if sha256_file(Path(name)) != expected:
            raise ValueError("Frozen input changed: " + name)
    for split, path in spec["manifests"].items():
        if sha256_file(root / "subsets" / f"{split}.jsonl") != spec["files"][path]:
            raise ValueError("Frozen manifest copy changed")
    return spec


def image_stem(root, split, arm, row):
    return root / "fresh" / split / arm / row["image_id"].replace("/", "_")


def completed(root, split, arm, row, protocol_id, batch_size=4):
    stem = image_stem(root, split, arm, row)
    path = stem.with_suffix(".json")
    if not path.exists():
        return None
    receipt = read(path)
    for key in ("image_id", "image_sha256", "annotation_sha256"):
        if receipt[key] != row[key]:
            raise ValueError("Image receipt does not match the manifest")
    n = receipt["instances"]
    if (receipt["identity"] != protocol_id or receipt["arm"] != arm or receipt["split"] != split
            or receipt["calls"] != dict(dino=1, sam_encode=int(n > 0),
                                        sam_decode=(n + batch_size - 1) // batch_size)
            or receipt["historical_prediction_reused"] or receipt["inference_gt_used"]):
        raise ValueError("Inference receipt does not match the protocol")
    for suffix, key in ((".npz", "prediction_sha256"), (".features.npz", "features_sha256")):
        if sha256_file(stem.with_suffix(suffix)) != receipt[key]:
            raise ValueError("Committed output hash mismatch: " + str(stem))
    return receipt


def load_fresh(root, split, arm, row, protocol_id):
    if completed(root, split, arm, row, protocol_id) is None:
        raise ValueError("Missing fresh result: " + row["image_id"])
    stem = image_stem(root, split, arm, row)
    pred = load_prediction(stem.with_suffix(".npz"))
    with np.load(stem.with_suffix(".features.npz"), allow_pickle=False) as arrays:
        return pred, arrays["features"]


def validate_task(root, spec, split, arm):
    if arm not in spec["config"]["prompts"] or split not in spec["manifests"]:
        raise ValueError("Unknown split or prompt")
    if split == "train" and arm != "v4":
        raise ValueError("Classifier training uses the original prompt")
    if split == "formal":
        decision = read(root / "decision.json")
        if decision["inference_identity"] != digest(spec) or not decision["selected"]:
            raise ValueError("Known 5000 requires a frozen eligible candidate")
        if arm not in ("v4", decision["selected"]["prompt"]):
            raise ValueError("Only the frozen candidate can enter known 5000")


def worker(root, split, arm, shard, workers, start, stop):
    spec = verify(root)
    validate_task(root, spec, split, arm)
    identity = digest(spec)
    rows = list(iter_rows(root / "subsets" / f"{split}.jsonl"))[start:stop][shard::workers]
    batch = spec["base"]["box_batch_size"]
    todo = [row for row in rows if completed(root, split, arm, row, identity, batch) is None]
    if not todo:
        print("ALREADY_COMPLETE", split, arm, shard, len(rows), flush=True)
        return
    for name in ("dino", "sam"):
        if file_bundle_identity(spec["base"][f"{name}_path"]) != spec["models"][name]:
            raise ValueError("Model assets changed")
    model = DressPromptPredictor(spec["base"], spec["config"]["prompts"][arm])
    calls = instrument(model)
    for row in todo:
        started = time.perf_counter()
        verify_input(row)
        for name in calls:
            calls[name] = 0
        predictions, timing = model.predict(row["image_path"], ("G0",))
        raw = predictions["G0"]
        if raw["alias_scores"].shape != (len(raw["labels"]), 10):
            raise ValueError("The v4 ten-slot feature contract changed")
        stem = image_stem(root, split, arm, row)
        stem.parent.mkdir(parents=True, exist_ok=True)
        save_prediction(stem.with_suffix(".npz"), raw, (row["height"], row["width"]))
        temp = stem.with_suffix(".features.tmp.npz")
        np.savez_compressed(temp, features=extract_features(row["image_path"], raw))
        os.replace(temp, stem.with_suffix(".features.npz"))
        record = dict(
            identity=identity, split=split, arm=arm, image_id=row["image_id"],
            image_sha256=row["image_sha256"], annotation_sha256=row["annotation_sha256"],
            instances=len(raw["labels"]), calls=dict(calls),
            prediction_sha256=sha256_file(stem.with_suffix(".npz")),
            features_sha256=sha256_file(stem.with_suffix(".features.npz")),
            timing=timing, wall_seconds=time.perf_counter()-started,
            max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            historical_prediction_reused=False, inference_gt_used=False,
        )
        atomic_json(stem.with_suffix(".json"), record)
        completed(root, split, arm, row, identity, batch)
        print("FRESH", split, arm, row["image_id"], f"{record['wall_seconds']:.2f}s", flush=True)


def run_workers(root, split, arm, start=0, stop=None):
    from module3_grounded_prompt import exclusive

    spec = verify(root)
    validate_task(root, spec, split, arm)
    workers = spec["config"]["workers"]
    with exclusive(root / "locks/forward"):
        children, logs = [], []
        started = time.time()
        try:
            for shard in range(workers):
                log = (root / f"worker_{split}_{arm}_{shard}.log").open("a", encoding="utf-8")
                logs.append(log)
                cmd = [sys.executable, "scripts/module3_dress_class.py", "worker",
                       "--output", str(root), "--split", split, "--arm", arm,
                       "--shard", str(shard), "--start", str(start)]
                if stop is not None:
                    cmd += ["--stop", str(stop)]
                children.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT))
            while any(p.poll() is None for p in children):
                if any(p.poll() not in (None, 0) for p in children):
                    raise RuntimeError(f"Worker failed: {split}/{arm}")
                time.sleep(1)
            if any(p.returncode != 0 for p in children):
                raise RuntimeError(f"Worker failed: {split}/{arm}")
        finally:
            for p in children:
                if p.poll() is None:
                    p.terminate()
                p.wait()
            for log in logs:
                log.close()
        atomic_json(root / f"batch_{split}_{arm}.json", dict(
            workers=workers, start=start, stop=stop, observed_seconds=time.time()-started
        ))


def progress(root):
    spec = read(root / "inference_protocol.json")
    return {split: {arm: len(list((root / "fresh" / split / arm).glob("*.json")))
                    for arm in spec["config"]["prompts"]}
            for split in spec["config"]["counts"]}
