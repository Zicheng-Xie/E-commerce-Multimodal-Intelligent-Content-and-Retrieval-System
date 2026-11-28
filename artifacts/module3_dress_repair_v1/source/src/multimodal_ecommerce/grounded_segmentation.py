"""Module 3: frozen coarse taxonomy, pixels-only inference and resumable artifacts."""

from __future__ import annotations
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
from multimodal_ecommerce.segmentation import polygon_mask, sha256_file

TOP_NAMES = {1: "上装", 2: "下装", 3: "连衣裙"}
LEAF_TO_TOP = {i: 1 if i <= 6 else 2 if i <= 9 else 3 for i in range(1, 14)}
ALIASES = [
    ("shirt", 1),
    ("jacket", 1),
    ("coat", 1),
    ("sweater", 1),
    ("vest", 1),
    ("camisole", 1),
    ("pants", 2),
    ("shorts", 2),
    ("skirt", 2),
    ("dress", 3),
]
PROMPT = ". ".join(a for a, _ in ALIASES) + "."


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(temp, path)


def iter_rows(path):
    with Path(path).open() as f:
        for line in f:
            yield json.loads(line)


def mapped_row(row):
    result = dict(row)
    result["objects"] = []
    if row["split"] not in ["train", "validation"]:
        raise ValueError("Unlabelled test cannot enter supervised evaluation")
    for obj in row["objects"]:
        leaf = int(obj["category_id"])
        if leaf not in LEAF_TO_TOP:
            raise ValueError("Unknown leaf category")
        result["objects"].append(
            dict(
                obj,
                leaf_category_id=leaf,
                category_id=LEAF_TO_TOP[leaf],
                category_name=TOP_NAMES[LEAF_TO_TOP[leaf]],
            )
        )
    return result


def select_validation(rows, excluded_ids, count=5000):
    import heapq

    candidates = (
        (
            hashlib.sha256(
                ("module3-grounded-v1:" + r["image_id"]).encode()
            ).hexdigest(),
            r["image_id"],
            r,
        )
        for r in rows
        if r["split"] == "validation"
        and r.get("eligible", True)
        and r["image_id"] not in excluded_ids
    )
    chosen = [r for _, _, r in heapq.nsmallest(count, candidates)]
    if len(chosen) != count or len({r["image_id"] for r in chosen}) != count:
        raise ValueError("Insufficient or duplicate validation records")
    if {o["category_id"] for r in chosen for o in r["objects"]} != set(range(1, 14)):
        raise ValueError("Fixed sample does not cover thirteen source classes")
    return chosen


def dataset_distribution(rows):
    return dict(
        images=len(rows),
        objects=sum(len(r["objects"]) for r in rows),
        top_instances=dict(
            Counter(
                str(LEAF_TO_TOP[o["category_id"]]) for r in rows for o in r["objects"]
            )
        ),
        leaf_instances=dict(
            Counter(str(o["category_id"]) for r in rows for o in r["objects"])
        ),
        multi_object_images=sum(len(r["objects"]) > 1 for r in rows),
        attributes={
            key: dict(
                Counter(str(o.get(key, "missing")) for r in rows for o in r["objects"])
            )
            for key in ["occlusion", "viewpoint", "scale", "zoom_in"]
        },
    )


def gt_arrays(row):
    labels = np.array([o["category_id"] for o in row["objects"]], dtype=np.int64)
    masks = np.array(
        [
            np.asarray(
                polygon_mask((row["width"], row["height"]), o["polygons"]), dtype=bool
            )
            for o in row["objects"]
        ]
    ).reshape(-1, row["height"], row["width"])
    boxes = np.array(
        [
            [
                o["bbox"][0],
                o["bbox"][1],
                o["bbox"][0] + o["bbox"][2],
                o["bbox"][1] + o["bbox"][3],
            ]
            for o in row["objects"]
        ],
        dtype=np.float32,
    ).reshape(-1, 4)
    return labels, masks, boxes


def validate_prediction(pred, hw):
    n = len(pred["labels"])
    if (
        pred["boxes"].shape != (n, 4)
        or pred["scores"].shape != (n,)
        or pred["masks"].shape != (n, *hw)
    ):
        raise ValueError("Prediction shape mismatch")
    if any(int(v) not in TOP_NAMES for v in pred["labels"]):
        raise ValueError("Invalid top-level label")
    if not np.isfinite(pred["boxes"]).all() or not np.isfinite(pred["scores"]).all():
        raise ValueError("Nonfinite prediction")
    if np.any(pred["scores"] < 0) or np.any(pred["scores"] > 1):
        raise ValueError("Invalid confidence")
    b = pred["boxes"]
    h, w = hw
    if n and (
        np.any(b[:, 0] < 0)
        or np.any(b[:, 1] < 0)
        or np.any(b[:, 2] > w)
        or np.any(b[:, 3] > h)
        or np.any(b[:, 2] <= b[:, 0])
        or np.any(b[:, 3] <= b[:, 1])
    ):
        raise ValueError("Invalid original-image box")


def save_prediction(path, pred, hw):
    """Lossless bit packing avoids storing N x H x W dense masks on disk."""
    validate_prediction(pred, hw)
    path = Path(path)
    temp = path.with_suffix(".tmp.npz")
    extras = {k: v for k, v in pred.items() if k != "masks"}
    np.savez_compressed(
        temp,
        **extras,
        mask_shape=np.array(pred["masks"].shape, dtype=np.int64),
        mask_bits=np.packbits(pred["masks"].reshape(-1)),
        format_version=np.array(1),
    )
    os.replace(temp, path)


def load_prediction(path):
    with np.load(path, allow_pickle=False) as data:
        result = {
            k: data[k]
            for k in data.files
            if k not in ["mask_bits", "mask_shape", "format_version"]
        }
        shape = tuple(int(v) for v in data["mask_shape"])
        size = int(np.prod(shape))
        result["masks"] = (
            np.unpackbits(data["mask_bits"], count=size).reshape(shape).astype(bool)
        )
    validate_prediction(result, shape[1:])
    return result


def clean_detections(
    boxes, scores, labels, width, height, threshold=0.25, nms_threshold=0.5, limit=20
):
    """Reject invalid boxes, clip to original pixels, class-specific stable NMS."""
    from torchvision.ops import box_iou
    import torch

    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    scores = np.asarray(scores)
    labels = np.asarray(labels, dtype=np.int64)
    if len(boxes) != len(scores) or len(boxes) != len(labels):
        raise ValueError("Detection lengths differ")
    finite = np.isfinite(boxes).all(axis=1) & np.isfinite(scores)
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height)
    valid = (
        finite
        & (scores > threshold)
        & (boxes[:, 2] > boxes[:, 0])
        & (boxes[:, 3] > boxes[:, 1])
    )
    order = [int(i) for i in np.argsort(-scores, kind="stable") if valid[i]]
    keep = []
    for i in order:
        previous = [j for j in keep if labels[j] == labels[i]]
        if (
            previous
            and float(
                box_iou(
                    torch.from_numpy(boxes[i : i + 1]),
                    torch.from_numpy(boxes[previous]),
                ).max()
            )
            > nms_threshold
        ):
            continue
        keep.append(i)
        if len(keep) == limit:
            break
    return boxes[keep], scores[keep], labels[keep], np.array(keep, dtype=np.int64)


def alias_token_indices(tokenizer):
    encoded = tokenizer(PROMPT, return_offsets_mapping=True)
    slots = []
    start = 0
    for alias, _ in ALIASES:
        begin = PROMPT.index(alias, start)
        end = begin + len(alias)
        start = end
        ids = [
            i
            for i, (a, b) in enumerate(encoded["offset_mapping"])
            if b > a and a < end and b > begin
        ]
        if not ids:
            raise ValueError("Tokenizer did not preserve alias span")
        slots.append(ids)
    return slots


def choose_alias_scores(logits, slots):
    import torch

    probs = logits.sigmoid()
    scores = torch.stack([probs[:, ids].max(-1).values for ids in slots], dim=-1)
    confidence, alias = scores.max(-1)
    labels = torch.tensor([top for _, top in ALIASES], device=logits.device)[alias]
    return confidence, labels, alias, scores


class GroundedPredictor:
    """The public prediction signature has no annotation or target argument."""

    def __init__(self, config):
        import torch
        from transformers import (
            AutoProcessor,
            AutoModelForZeroShotObjectDetection,
        )

        self.config = config
        torch.set_num_threads(config["threads"])
        self.processor = AutoProcessor.from_pretrained(
            config["dino_path"], local_files_only=True
        )
        self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(
            config["dino_path"], local_files_only=True
        ).eval()
        if config.get("sam_backend") != "native":
            raise ValueError("Formal baseline uses the original HQ-SAM predictor")
        import sys, types, importlib

        package_name = "module3_hq_native"
        if package_name not in sys.modules:
            package = types.ModuleType(package_name)
            package.__path__ = [
                str(Path(config["sam_source"]).resolve() / "segment_anything")
            ]
            sys.modules[package_name] = package
        registry = importlib.import_module(
            package_name + ".build_sam"
        ).sam_model_registry
        predictor = importlib.import_module(package_name + ".predictor").SamPredictor
        self.sam = registry["vit_b"]()
        weights = torch.load(
            Path(config["sam_path"]) / "sam_hq_vit_b.pth",
            map_location="cpu",
            weights_only=True,
        )
        self.sam.load_state_dict(weights, strict=True)
        self.sam.eval()
        self.sam_predictor = predictor(self.sam)
        self.slots = alias_token_indices(self.processor.tokenizer)
        for model in [self.dino, self.sam]:
            for p in model.parameters():
                p.requires_grad_(False)

    def detect(self, image):
        import torch

        begin = time.perf_counter()
        inputs = self.processor(images=image, text=PROMPT, return_tensors="pt")
        with torch.inference_mode():
            out = self.dino(**inputs)
        scores, labels, alias, all_scores = choose_alias_scores(
            out.logits[0], self.slots
        )
        b = out.pred_boxes[0]
        center = b[:, :2]
        half = b[:, 2:] / 2
        b = torch.cat([center - half, center + half], -1) * b.new_tensor(
            [image.width, image.height, image.width, image.height]
        )
        boxes, scores, labels, keep = clean_detections(
            b.detach().numpy(),
            scores.detach().numpy(),
            labels.detach().numpy(),
            image.width,
            image.height,
            self.config["box_threshold"],
            self.config["nms_threshold"],
            self.config["max_detections"],
        )
        return dict(
            boxes=boxes,
            scores=scores.astype(np.float32),
            labels=labels,
            alias_indices=alias.detach().numpy()[keep],
            alias_scores=all_scores.detach().numpy()[keep],
            detection_seconds=time.perf_counter() - begin,
        )

    def segment(self, image, boxes):
        import torch

        begin = time.perf_counter()
        if not len(boxes):
            return (
                np.zeros((0, image.height, image.width), bool),
                np.zeros(0, np.float32),
                0.0,
            )
        with torch.inference_mode():
            self.sam_predictor.set_image(np.asarray(image))
        transformed = self.sam_predictor.transform.apply_boxes_torch(
            torch.as_tensor(boxes, dtype=torch.float32), (image.height, image.width)
        )
        masks = []
        quality = []
        for start in range(0, len(boxes), self.config["box_batch_size"]):
            with torch.inference_mode():
                predicted, scores, _ = self.sam_predictor.predict_torch(
                    point_coords=None,
                    point_labels=None,
                    boxes=transformed[start : start + self.config["box_batch_size"]],
                    multimask_output=False,
                    hq_token_only=False,
                )
            masks.extend(predicted[:, 0].cpu().numpy())
            quality.extend(scores[:, 0].cpu().tolist())
        self.sam_predictor.reset_image()
        return (
            np.asarray(masks, dtype=bool),
            np.asarray(quality, dtype=np.float32),
            time.perf_counter() - begin,
        )

    def predict(self, image_path):
        begin = time.perf_counter()
        with Image.open(image_path) as im:
            image = im.convert("RGB")
        pred = self.detect(image)
        masks, quality, seconds = self.segment(image, pred["boxes"])
        timing = dict(
            detection_seconds=pred.pop("detection_seconds"),
            segmentation_seconds=seconds,
            total_seconds=time.perf_counter() - begin,
        )
        pred.update(
            masks=masks,
            sam_quality=quality,
            leaf_category_ids=np.full(len(masks), -1, dtype=np.int64),
        )
        validate_prediction(pred, (image.height, image.width))
        return pred, timing


class LegacyPredictor:
    def __init__(self, config):
        import torch
        from module3_instances import build

        torch.set_num_threads(config["threads"])
        state = torch.load(
            config["legacy_checkpoint"], map_location="cpu", weights_only=True
        )
        cfg = state["config"]
        self.model = build(
            freeze_policy=cfg["freeze_policy"],
            min_size=cfg["min_size"],
            max_size=cfg["max_size"],
        )
        self.model.load_state_dict(state["model"])
        self.model.eval()

    def predict(self, image_path):
        import torch
        from module3_instances import image_input

        begin = time.perf_counter()
        with torch.inference_mode():
            raw = self.model([image_input(image_path)])[0]
        leaves = raw["labels"].numpy()
        with Image.open(image_path) as image:
            width, height = image.size
        boxes = raw["boxes"].numpy().copy()
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height)
        pred = dict(
            boxes=boxes,
            labels=np.array([LEAF_TO_TOP[int(x)] for x in leaves], dtype=np.int64),
            leaf_category_ids=leaves,
            scores=raw["scores"].numpy(),
            masks=(raw["masks"][:, 0] >= 0.5).numpy(),
        )
        return pred, dict(
            total_seconds=time.perf_counter() - begin,
            detection_seconds=None,
            segmentation_seconds=None,
        )


def file_bundle_identity(folder):
    folder = Path(folder)
    metadata = json.loads((folder / "assets.json").read_text())
    for name, expected in metadata["files"].items():
        if sha256_file(folder / name) != expected:
            raise ValueError("Model asset checksum mismatch: " + name)
    weight = folder / "model.safetensors"
    if weight.exists():
        with weight.open("rb") as handle:
            header_length = int.from_bytes(handle.read(8), "little")
            header = json.loads(handle.read(header_length))
        size = (
            8
            + header_length
            + max(
                v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"
            )
        )
        if weight.stat().st_size != size:
            raise ValueError("Incomplete safetensors file")
    if "source_files" in metadata:
        for name, expected in metadata["source_files"].items():
            value = (Path(metadata["source_dir"]) / name).read_bytes()
            actual = hashlib.sha1(
                b"blob " + str(len(value)).encode() + b"\0" + value
            ).hexdigest()
            if actual != expected:
                raise ValueError("Upstream source changed: " + name)
    return metadata


def run_identity(config, manifest, backend):
    identity = dict(
        config=config,
        subset_sha256=sha256_file(manifest),
        backend=backend,
        schema_version=1,
        predictor_source_sha256=sha256_file(Path(__file__)),
        prompt=PROMPT,
        taxonomy={str(k): v for k, v in LEAF_TO_TOP.items()},
    )
    if backend == "grounded":
        identity["models"] = {
            k: file_bundle_identity(config[k + "_path"]) for k in ["dino", "sam"]
        }
    else:
        identity["legacy_checkpoint_sha256"] = sha256_file(
            Path(config["legacy_checkpoint"])
        )
    return identity


def verify_input(row):
    for key in ["image", "annotation"]:
        if sha256_file(Path(row[key + "_path"])) != row[key + "_sha256"]:
            raise ValueError("Input bytes changed: " + row["image_id"])


def resume_record(folder, row, identity_sha):
    name = row["image_id"].replace("/", "_")
    rp = folder / (name + ".json")
    pp = folder / (name + ".npz")
    if not rp.exists():
        return None
    r = json.loads(rp.read_text())
    if (
        r["identity_sha256"] != identity_sha
        or r["image_sha256"] != row["image_sha256"]
        or r["annotation_sha256"] != row["annotation_sha256"]
    ):
        raise ValueError("Resume identity mismatch")
    if not pp.exists() or sha256_file(pp) != r["prediction_sha256"]:
        raise ValueError("Committed prediction missing or corrupted")
    load_prediction(pp)
    return r
