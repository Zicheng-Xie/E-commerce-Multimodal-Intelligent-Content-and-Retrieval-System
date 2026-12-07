"""Read complementary frozen visual scores on the complete local proposal pool."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from multimodal_ecommerce.ap50_head import extract_features
from multimodal_ecommerce.dress_class_study import heads
from multimodal_ecommerce.dress_guard_model import GEOMETRY_FEATURES, whole_features
from multimodal_ecommerce.dress_guard_study import GuardFreshInference, filter_local
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.dress_protected_dual_study import _load_view, combine_dual, load_dual_heads
from multimodal_ecommerce.dress_protected_output import FIELDS, assert_protected_output
from multimodal_ecommerce.dress_protected_study import local_candidate_indices, local_predictions, supplement_scores
from multimodal_ecommerce.dress_rank_capture import ROOT as RANK_ROOT, load_capture
from multimodal_ecommerce.dress_visual_verifier import FrozenCropEncoder
from multimodal_ecommerce.grounded_segmentation import digest, load_prediction
from multimodal_ecommerce.segmentation import sha256_file


ROOT = Path("artifacts/module3_dress_admission_v1")
RAW_FIELDS = ("alias_indices", "alias_scores", "sam_quality", "prompt_boxes", "prompt_factor",
              "mask_mode_code", "leaf_category_ids")


@dataclass(frozen=True)
class AdmissionImage:
    row: dict
    base: dict
    raw: dict
    indices: np.ndarray
    probabilities: np.ndarray
    geometry: np.ndarray
    shape_features: np.ndarray
    legacy: dict
    head_pass: np.ndarray
    head_allow: np.ndarray
    scores: np.ndarray

    @property
    def strict_first(self):
        return self.head_allow[:, 0]

    @property
    def strict_second(self):
        return self.head_allow[:, 1]


def _assemble(row, base, raw, geometry, ids, visual, context, models, dress, config, legacy=None):
    probabilities = np.empty((0, 2), dtype=np.float64)
    head_allow = np.zeros((len(ids), 2), dtype=bool)
    shape = np.empty((0, len(GEOMETRY_FEATURES)), dtype=np.float32)
    if len(ids):
        fused = np.concatenate((geometry[ids], visual), axis=1)
        features = (fused, context)
        probabilities = np.column_stack([m.predict_proba(x) for m, x in zip(models, features, strict=True)])
        shape = whole_features(raw, ids, base, visual)[:, :len(GEOMETRY_FEATURES)].copy()
        n = len(base["labels"])
        for j, (model, x) in enumerate(zip(models, features, strict=True)):
            own = local_predictions(base, raw, geometry, ids, x, model, dress, config)
            head_allow[:, j] = np.isin(ids, own["linked_baseline_indices"][n:])
    head_pass = probabilities >= np.asarray([m.threshold for m in models])
    if np.any(head_allow & ~head_pass):
        raise ValueError("Standalone verifier retained a rejected proposal")
    if legacy is None:
        dual = combine_dual(base, raw, geometry, ids, visual, context, *models, dress, config)
        legacy = filter_local(base, dual, raw, ids, visual)
    assert_protected_output(base, legacy)
    if any(not np.array_equal(base[k], legacy[k][:len(base["labels"])]) for k in FIELDS):
        raise ValueError("Original v4 predictions changed")
    scores = supplement_scores(raw, geometry, ids, dress)
    return AdmissionImage(row, base, raw, ids, probabilities, geometry, shape, legacy, head_pass, head_allow, scores)


def capture_paths(root, split, row):
    stem = root / "inputs" / split / row["image_id"].replace("/", "_")
    return stem.with_suffix(".npz"), stem.with_suffix(".json")


def calibration_row(root, row):
    """Join the complete newly captured score pool to the unchanged Stage 1 masks."""
    ranked, previous = load_capture(RANK_ROOT, "calibration", row)
    legacy = {k: v for k, v in ranked.items() if k not in ("verifier_probabilities", "verifier_thresholds")}
    if not np.array_equal(np.flatnonzero(legacy["is_supplement"]),
                          np.arange(previous["instances"], len(legacy["labels"]))):
        raise ValueError("Missing unchanged native prefix")
    path, record = capture_paths(root, "calibration", row)
    marker = read(record)
    protocol = read(path.parent / "protocol.json")
    if (marker["identity"] != digest(protocol) or marker["image_id"] != row["image_id"]
            or marker["image_sha256"] != row["image_sha256"]
            or marker["rank_prediction_sha256"] != previous["prediction_sha256"]
            or marker["inference_gt_used"] or sha256_file(path) != marker["sha256"]):
        raise ValueError("Stage 2 calibration input changed: " + row["image_id"])
    base = {k: legacy[k][:previous["instances"]] for k in FIELDS}
    with np.load(path, allow_pickle=False) as parts:
        saved = {k: parts[k].copy() for k in parts.files}
    raw = dict(base, scores=saved["raw_scores"])
    raw.update({k: saved[k] for k in RAW_FIELDS if k in saved})
    return AdmissionImage(row, base, raw, saved["indices"], saved["probabilities"],
                          saved["geometry"], saved["shape_features"], legacy,
                          saved["head_pass"], saved["head_allow"], saved["scores"])


class AdmissionInputs:
    """Load verified native regions and expose probabilities before either admission gate."""

    def __init__(self, study):
        self.study = study
        self.config = study.config
        self.reference = study.reference
        protocol = read(self.reference.root / "protocol.json")
        self.dev_identities = [m["protocol"] for m in protocol["models"]]
        self.fusion_root = Path(self.config["fusion_study"])
        self.fg_root = Path(self.config["fg_study"])
        old_fusion = read(self.config["fusion_config"])
        self.train_roots = (Path(old_fusion["reference_study"]), self.fg_root)
        self.train_identities = tuple(digest(read(p / "protocol.json")) for p in self.train_roots)
        self.models = load_dual_heads(self.reference)
        self.thresholds = np.asarray([m.threshold for m in self.models])
        self.fixed, self.dress = heads(study.upstream)
        self.encoders = {}
        self._validated = set()

    def _encode(self, model_index, image, masks, boxes):
        if model_index not in self.encoders:
            prefix = "" if model_index == 0 else "second_"
            cfg = self.config
            self.encoders[model_index] = FrozenCropEncoder(cfg[prefix+"visual_checkpoint"],
                backend=cfg[prefix+"visual_backend"], batch_size=16, threads=2)
        return self.encoders[model_index].encode(image, masks, boxes)

    def calibration(self, row, root=ROOT):
        return calibration_row(root, row)

    def development(self, row):
        if row["split"] != "validation":
            raise ValueError("Development requires official validation")
        raw, geometry = self.study.prior_raw("development", "v4", row)
        base = self.study.score(raw, geometry, self.fixed, self.dress)
        ids = local_candidate_indices(raw)
        visual, context = None, None
        if len(ids):
            fused = _load_view(self.fusion_root, self.dev_identities[0], row, ids)
            context = _load_view(self.fg_root, self.dev_identities[1], row, ids)
            n_features = geometry.shape[1]
            if not np.array_equal(fused[:, :n_features], geometry[ids]):
                raise ValueError("Cached verifier geometry differs from native features")
            visual = fused[:, n_features:]
        return _assemble(row, base, raw, geometry, ids, visual, context, self.models, self.dress, self.config)

    def _train_view(self, row, raw, ids, index):
        root, identity = self.train_roots[index], self.train_identities[index]
        stem = root / "train_features" / row["image_id"].replace("/", "_")
        marker, path = stem.with_suffix(".json"), stem.with_suffix(".npz")
        cached = {}
        if marker.exists():
            receipt = read(marker)
            indices = receipt["ids"]
            if (receipt != dict(identity=identity, image_sha256=row["image_sha256"], ids=indices,
                                sha256=sha256_file(path))
                    or len(indices) != len(set(indices)) or not all(i in ids for i in indices)):
                raise ValueError("Training visual cache differs from native props")
            with np.load(path, allow_pickle=False) as value:
                cached.update(zip(indices, value["features"], strict=True))
        missing = [i for i in ids if i not in cached]
        if missing:
            with Image.open(row["image_path"]) as image:
                encoded = self._encode(index, image.convert("RGB"), raw["masks"][missing], raw["boxes"][missing])
            cached.update(zip(missing, encoded, strict=True))
        return np.stack([cached[i] for i in ids])

    def training(self, row):
        if row["split"] != "train":
            raise ValueError("Training inputs require official train")
        raw, geometry = self.study.prior_raw("train", "v4", row)
        base = self.study.score(raw, geometry, self.fixed, self.dress)
        ids = local_candidate_indices(raw)
        visual, context = (None, None) if not len(ids) else (
            self._train_view(row, raw, ids, 0), self._train_view(row, raw, ids, 1),
        )
        return _assemble(row, base, raw, geometry, ids, visual, context, self.models, self.dress, self.config)

    def _verify_historical(self, split):
        if split not in ("formal", "confirmation"):
            raise ValueError("Unexpected historical validation role")
        if split in self._validated:
            return
        reports = self.study.root / "evaluation" / split
        seal = read(reports / "seal.json")
        for name, checksum in seal["files"].items():
            if sha256_file(reports / name) != checksum:
                raise ValueError("Historical guard evaluation changed: " + name)
        expected = read(reports / "run_receipt.json")
        folder = self.study.root / "fresh" / split
        rows = self.study.rows[split]
        receipts = [
            [r["image_id"], sha256_file(folder / (r["image_id"].replace("/", "_")+".json"))]
            for r in rows
        ]
        if expected["images"] != len(rows) or digest(receipts) != expected["per_image_receipts_digest"]:
            raise ValueError("Historical guard receipts changed")
        self._validated.add(split)

    def historical(self, split, row):
        self._verify_historical(split)
        folder = self.study.root / "fresh" / split
        stem = folder / row["image_id"].replace("/", "_")
        receipt = read(stem.with_suffix(".json"))
        if (receipt["image_id"] != row["image_id"] or receipt["image_sha256"] != row["image_sha256"]
                or receipt["annotation_sha256"] != row["annotation_sha256"]
                or receipt["inference_gt_used"] or receipt["historical_prediction_reused"]):
            raise ValueError("Historical guard source differs")
        predictions = {}
        for arm in ("v4", "candidate"):
            path = stem.with_suffix(f".{arm}.npz")
            if sha256_file(path) != receipt["predictions"][arm]:
                raise ValueError(f"Historical {arm} payload changed: {row['image_id']}")
            predictions[arm] = load_prediction(path)
        base = predictions["v4"]
        raw = dict(base, scores=base["original_detection_scores"])
        geometry = extract_features(row["image_path"], raw)
        ids = local_candidate_indices(raw)
        visual, context = None, None
        if len(ids):
            if sha256_file(Path(row["image_path"])) != row["image_sha256"]:
                raise ValueError("Original image bytes changed: " + row["image_id"])
            with Image.open(row["image_path"]) as source:
                image = source.convert("RGB")
                visual, context = [self._encode(j, image, raw["masks"][ids], raw["boxes"][ids])
                                   for j in range(2)]
        for name, features in (("openclip", visual), ("fgclip2", context)):
            expected = receipt["visual_calls"][name]["features_sha256"]
            actual = None if features is None else hashlib.sha256(features.tobytes(order="C")).hexdigest()
            if actual != expected:
                raise ValueError(f"Historical {name} embeddings changed: {row['image_id']}")
        return _assemble(row, base, raw, geometry, ids, visual, context,
                         self.models, self.dress, self.config, predictions["candidate"])


class AdmissionFreshInference(GuardFreshInference):
    """Expose the unfiltered local pool from a single real forward."""

    def _capture(self, base, raw, geometry, ids, openclip, fg, *args):
        self.admission = raw, geometry, ids, openclip, fg
        return super()._capture(base, raw, geometry, ids, openclip, fg, *args)

    def __call__(self, image_path):
        base, _, legacy, receipt = super().__call__(image_path)
        raw, geometry, ids, openclip, fg = self.admission
        self.admission = None
        inputs = _assemble(dict(image_path=str(image_path)), base, raw, geometry, ids, openclip, fg,
                           (self.fusion_model, self.fg_model), self.dress, self.guard.config, legacy)
        return inputs, receipt
