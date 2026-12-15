"""Collect image-only joint-quality features with independent offline supervision."""

from __future__ import annotations

import gc
from pathlib import Path
import time

import numpy as np
from PIL import Image

from module3_class_regression import _mask_overlaps
from module3_semantic_v3_data import Data
from module3_semantic_v3_features import Features
from multimodal_ecommerce.ap50_head import extract_features
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_protected_study import atomic_npz
from multimodal_ecommerce.grounded_scoring import (
    NativeSegmenter,
    RawDetector,
    aggregate,
)
from multimodal_ecommerce.grounded_segmentation import (
    ALIASES,
    digest,
    gt_arrays,
    mapped_row,
)
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.semantic_tier_adapter import TipCacheAdapter
from multimodal_ecommerce.semantic_tier_encoder import SemanticEncoder


def subset(prediction, indices):
    n = len(prediction["labels"])
    return {
        k: (
            v[indices].copy()
            if isinstance(v, np.ndarray) and v.ndim and len(v) == n
            else v
        )
        for k, v in prediction.items()
    }


def metadata_for_boxes(raw, boxes, detector):
    """Recover real detector phrase evidence by exact geometric source association."""
    _, _, _, phrase = aggregate(raw["logits"], detector.slots, ALIASES, "max_token")
    clipped = raw["boxes"].copy()
    clipped[:, [0, 2]] = clipped[:, [0, 2]].clip(0, int(raw["width"]))
    clipped[:, [1, 3]] = clipped[:, [1, 3]].clip(0, int(raw["height"]))
    scores, phrases, links = [], [], []
    for box in boxes:
        error = np.abs(clipped - box).max(axis=1)
        j = int(error.argmin())
        if error[j] > max(0.002, max(int(raw["height"]), int(raw["width"])) * 2e-5):
            raise ValueError(
                "Saved region cannot be associated with real detector query"
            )
        links.append(j)
        phrases.append(phrase[j])
        scores.append(phrase[j].max())
    return (
        np.asarray(scores, np.float32),
        np.asarray(phrases, np.float32).reshape(-1, 10),
        links,
    )


class JointCapture:
    """Models see pixels, native regions and existing model evidence; never GT."""

    def __init__(self, config, sam_device="cpu", lora_checkpoint=None):
        self.config = config
        self.base = read("configs/module3_grounded_v1.json")
        self.base.update(hq_token_only=True, threads=2)
        self.sam_device = sam_device
        self.segmenter = None
        self.detector = None
        self.encoder = None
        self.lora_checkpoint = lora_checkpoint

    def native(self):
        if self.segmenter is None:
            import torch

            if self.sam_device == "mps" and not torch.backends.mps.is_available():
                raise RuntimeError("MPS requested but unavailable in this process")
            self.segmenter = NativeSegmenter(self.base)
            self.segmenter.sam.to(self.sam_device)
            if self.lora_checkpoint:
                from multimodal_ecommerce.dress_joint_refinement import (
                    attach_lora,
                    load_lora,
                )

                attach_lora(self.segmenter.sam, rank=self.config["lora"]["rank"])
                load_lora(self.segmenter.sam, self.lora_checkpoint)
        return self.segmenter.sam_predictor

    def semantic(self):
        if self.encoder is None:
            self.encoder = SemanticEncoder(threads=2)
        return self.encoder

    def capture(
        self,
        image_path,
        current,
        candidate_ids,
        cached_semantic,
        cached_geometry,
        margins,
        *,
        refine_masks=False,
    ):
        from multimodal_ecommerce.dress_joint_quality import build_inputs
        import torch

        tick = time.perf_counter()
        n = int(np.count_nonzero(~current["is_supplement"]))
        ids = sorted(
            set(map(int, candidate_ids))
            | set(map(int, np.flatnonzero(current["labels"][:n] == 3)))
        )
        ids = [i for i in ids if current["masks"][i].any()]
        output = dict(
            ids=np.asarray(ids, np.int64),
            branches=np.asarray(["G0"] * len(ids)),
            masks=current["masks"][ids].copy(),
            boxes=current["boxes"][ids].copy(),
        )
        calls = dict(dino=0, sam_encode=0, sam_decode=0, fg_regions=0)
        evidence = dict(
            image_sha256=sha256_file(Path(image_path)),
            prediction_gt_used=False,
            device=self.sam_device,
            metadata_source={},
            calls=calls,
        )
        if not ids:
            output["x"] = np.empty((0, 2596), np.float32)
            evidence["seconds"] = time.perf_counter() - tick
            return output, evidence
        cached_positions = {int(i): j for j, i in enumerate(candidate_ids)}
        geometry = np.empty((len(ids), 36), np.float32)
        semantic = np.empty((len(ids), 2304), np.float32)
        missing = [i for i in ids if i not in cached_positions]
        existing = set(
            map(int, current["linked_baseline_indices"][current["is_supplement"]])
        )
        repair = sorted(
            [
                int(i)
                for i in candidate_ids
                if int(i) not in existing
                and current["labels"][int(i)] in (1, 2)
                and margins.get(int(i), -1) > 0
            ],
            key=lambda i: (-margins[i], -float(current["scores"][i]), i),
        )[: self.config["max_repair_candidates"]]
        predictor = None
        image = None
        if missing or (refine_masks and repair):
            with Image.open(image_path) as im:
                image = np.asarray(im.convert("RGB"))
            predictor = self.native()
            with torch.inference_mode():
                predictor.set_image(image)
            calls["sam_encode"] += 1
        if missing:
            if self.detector is None:
                self.detector = RawDetector(self.base, ALIASES)
            raw, seconds = self.detector.predict(str(image_path))
            calls["dino"] += 1
            original, phrase, queries = metadata_for_boxes(
                raw, current["boxes"][missing], self.detector
            )
            transformed = predictor.transform.apply_boxes_torch(
                torch.as_tensor(
                    current["boxes"][missing],
                    dtype=torch.float32,
                    device=predictor.device,
                ),
                predictor.original_size,
            )
            qs = []
            for start in range(0, len(missing), 4):
                with torch.inference_mode():
                    _, q, _ = predictor.predict_torch(
                        point_coords=None,
                        point_labels=None,
                        boxes=transformed[start : start + 4],
                        multimask_output=False,
                        hq_token_only=True,
                    )
                qs.extend(q[:, 0].cpu().tolist())
                calls["sam_decode"] += 1
            native = subset(current, np.asarray(missing))
            native.update(
                scores=original,
                alias_scores=phrase,
                sam_quality=np.asarray(qs, np.float32),
            )
            gx = extract_features(str(image_path), native)
            sx = self.semantic().encode(image_path, native["masks"], native["boxes"])[
                "features"
            ]
            calls["fg_regions"] += len(missing)
            recovered = {i: (gx[j], sx[j]) for j, i in enumerate(missing)}
            evidence["metadata_source"] = dict(
                real_query_indices=queries,
                query_boxes_sha256=digest(raw["boxes"].tolist()),
                raw_logits_sha256=__import__("hashlib")
                .sha256(raw["logits"].tobytes())
                .hexdigest(),
                dino_seconds=seconds,
                original_quality_is_not_refined_mask_iou=True,
            )
        else:
            recovered = {}
        for j, i in enumerate(ids):
            if i in cached_positions:
                pos = cached_positions[i]
                geometry[j] = cached_geometry[pos]
                semantic[j] = cached_semantic[pos]
            else:
                geometry[j], semantic[j] = recovered[i]
        output["x"] = build_inputs(semantic, geometry, output["masks"])
        branch_inputs = [output["x"]]
        branch_ids = [output["ids"]]
        branch_names = [output["branches"]]
        branch_masks = [output["masks"]]
        branch_boxes = [output["boxes"]]
        if refine_masks and repair:
            from multimodal_ecommerce.dress_joint_refinement import refine

            refined = refine(
                predictor,
                image,
                current["masks"][repair],
                current["boxes"][repair],
                iterations=tuple(self.config["refiner"]["iterations"]),
                set_image=False,
            )
            evidence["refinement"] = refined["receipt"]
            calls["sam_decode"] += int(refined["receipt"]["mask_decoder_calls"])
            id_geometry = {i: geometry[ids.index(int(i))] for i in repair}
            for name in ("R1", "R2"):
                value = refined[name]
                good = np.flatnonzero(value["masks"].any(axis=(1, 2)))
                if not len(good):
                    continue
                rid = np.asarray(repair, dtype=np.int64)[good]
                pred = subset(current, rid)
                pred["masks"] = value["masks"][good]
                pred["scores"] = np.asarray(
                    [id_geometry[i][0] for i in rid], np.float32
                )
                pred["alias_scores"] = np.asarray(
                    [id_geometry[i][2:12] for i in rid], np.float32
                )
                pred["sam_quality"] = np.asarray(value["quality"])[good]
                gx = extract_features(str(image_path), pred)
                sx = self.semantic().encode(image_path, pred["masks"], pred["boxes"])[
                    "features"
                ]
                calls["fg_regions"] += len(good)
                branch_inputs.append(build_inputs(sx, gx, pred["masks"]))
                branch_ids.append(rid)
                branch_names.append(np.full(len(good), name))
                branch_masks.append(pred["masks"])
                branch_boxes.append(pred["boxes"])
        if predictor is not None:
            predictor.reset_image()
        output = dict(
            x=np.concatenate(branch_inputs),
            ids=np.concatenate(branch_ids),
            branches=np.concatenate(branch_names),
            masks=np.concatenate(branch_masks),
            boxes=np.concatenate(branch_boxes),
        )
        evidence["seconds"] = time.perf_counter() - tick
        return output, evidence

    def close(self):
        if self.encoder is not None:
            self.encoder.close()
        self.segmenter = self.detector = self.encoder = None
        gc.collect()


def cache_paths(root, arm, role, image_id):
    stem = Path(root) / "features" / arm / role / image_id.replace("/", "_")
    return stem.with_suffix(".npz"), stem.with_suffix(".json")


def load_cache(root, arm, role, record, protocol_id):
    path, marker = cache_paths(root, arm, role, record["image_id"])
    if not marker.exists():
        return None
    receipt = read(marker)
    if (
        receipt["protocol_id"] != protocol_id
        or receipt["catalog_sha256"] != digest(record)
        or receipt["sha256"] != sha256_file(path)
    ):
        raise ValueError("Joint feature cache identity changed")
    if (
        receipt.get("lora_checkpoint")
        and sha256_file(Path(receipt["lora_checkpoint"])) != receipt["lora_sha256"]
    ):
        raise ValueError("Feature cache adapter weights changed")
    with np.load(path, allow_pickle=False) as a:
        value = {k: a[k].copy() for k in a.files}
    hw = tuple(map(int, value.pop("hw")))
    value["masks"] = np.unpackbits(
        value.pop("packed_masks"), axis=-1, count=hw[1]
    ).astype(bool)
    return value, receipt


def collect(
    root,
    config,
    protocol_id,
    role,
    arm,
    *,
    limit=None,
    device="cpu",
    lora_checkpoint=None,
):
    if arm not in ("A", "B", "C"):
        raise ValueError("Unknown joint arm")
    if arm == "C" and (lora_checkpoint is None or not Path(lora_checkpoint).is_file()):
        raise ValueError("C features require a real trained adapter checkpoint")
    if (
        role in ("formal", "confirmation")
        and not (Path(root) / "frozen_candidate.json").exists()
    ):
        raise ValueError("Regression requires a unique frozen candidate first")
    if role in ("formal", "confirmation"):
        frozen = read(Path(root) / "frozen_candidate.json")
        if frozen["candidate"] != arm or frozen["protocol_id"] != protocol_id:
            raise ValueError("Regression feature branch differs from frozen protocol")
        if sha256_file(Path(frozen["checkpoint"])) != frozen["checkpoint_sha256"]:
            raise ValueError("Frozen quality weights changed")
        if (
            arm == "C"
            and sha256_file(Path(lora_checkpoint)) != frozen["lora_checkpoint_sha256"]
        ):
            raise ValueError("Regression adapter differs from frozen weights")
    data = Data()
    features = Features(data)
    capture = JointCapture(config, device, lora_checkpoint)
    adapter = TipCacheAdapter.load(Path(config["source_study"]) / "models/free.npz")
    lookup = {r["image_id"]: r for r in data.rows(role)}
    completed = []
    start = time.perf_counter()
    try:
        records = list(data.records(role))
        if limit is not None:
            records = records[:limit]
        for index, record in enumerate(records, 1):
            saved = load_cache(root, arm, role, record, protocol_id)
            if saved is not None:
                expected = (
                    None
                    if lora_checkpoint is None
                    else sha256_file(Path(lora_checkpoint))
                )
                if (
                    saved[1].get("lora_sha256") != expected
                    or saved[1]["device"] != device
                ):
                    raise ValueError(
                        "Requested adapter/device differs from feature cache"
                    )
                completed.append(saved[1])
                continue
            row = lookup[record["image_id"]]
            if sha256_file(Path(row["image_path"])) != row["image_sha256"]:
                raise ValueError("Image bytes changed")
            _, v, current, *_ = data.load(role, row)
            vectors = features.load(role, record)
            if not np.array_equal(v["ids"], vectors["ids"]):
                raise ValueError("Geometry and semantic source region order differ")
            scores = adapter.predict_logits(
                vectors["features"], vectors["base_logits"], 4, 5
            )
            margins = dict(
                zip(
                    map(int, vectors["ids"]),
                    map(float, (scores[:, 0] - scores[:, 1]) / 100),
                    strict=True,
                )
            )
            shared = (
                load_cache(root, "A", role, record, protocol_id) if arm != "A" else None
            )
            if shared is not None:
                prior = shared[0]
                selected = np.flatnonzero(prior["branches"] == "G0")
                for j in selected:
                    if not np.array_equal(
                        prior["masks"][j], current["masks"][int(prior["ids"][j])]
                    ):
                        raise ValueError(
                            "Shared G0 geometry differs from retained parent"
                        )
                feature_ids = prior["ids"][selected]
                semantic = prior["x"][selected, :2304]
                geometry = prior["x"][selected, 2304:2340]
            else:
                feature_ids = vectors["ids"]
                semantic = vectors["features"]
                geometry = v["x"][:, :36]
            output, receipt = capture.capture(
                row["image_path"],
                current,
                feature_ids,
                semantic,
                geometry,
                margins,
                refine_masks=arm != "A",
            )
            receipt["shared_g0_cache_sha256"] = (
                shared[1]["sha256"] if shared is not None else None
            )
            # Supervision/metric metadata is attached AFTER the image-only model boundary.
            if arm == "A":
                overlaps = np.asarray(record["mask_ious"], np.float32).reshape(
                    record["native_count"], len(record["gt_labels"])
                )[output["ids"]]
            else:
                gt_labels, gt_masks, _ = gt_arrays(mapped_row(row))
                overlaps = _mask_overlaps(output["masks"], gt_masks)
                if list(gt_labels) != record["gt_labels"]:
                    raise ValueError("GT mapping changed")
            path, marker = cache_paths(root, arm, role, record["image_id"])
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_npz(
                path,
                x=output["x"],
                ids=output["ids"],
                branches=output["branches"],
                boxes=output["boxes"],
                packed_masks=np.packbits(output["masks"], axis=-1),
                hw=np.asarray((row["height"], row["width"])),
                mask_ious=overlaps,
                gt_labels=np.asarray(record["gt_labels"], np.int64),
            )
            receipt.update(
                protocol_id=protocol_id,
                catalog_sha256=digest(record),
                sha256=sha256_file(path),
                arm=arm,
                role=role,
                image_id=row["image_id"],
                feature_rows=len(output["ids"]),
                lora_checkpoint=(
                    str(lora_checkpoint) if lora_checkpoint is not None else None
                ),
                lora_sha256=(
                    sha256_file(Path(lora_checkpoint))
                    if lora_checkpoint is not None
                    else None
                ),
                mask_sha256=__import__("hashlib")
                .sha256(np.packbits(output["masks"]).tobytes())
                .hexdigest(),
            )
            atomic_json(marker, receipt)
            completed.append(receipt)
            if index % 20 == 0:
                print("JOINT_CAPTURE", arm, role, index, "/", len(records), flush=True)
        summary = dict(
            arm=arm,
            role=role,
            images=len(completed),
            expected_images=config["counts"][role],
            complete=len(completed) == config["counts"][role],
            new_resume_seconds=time.perf_counter() - start,
            receipt_sha256=digest(completed),
            feature_rows=sum(r["feature_rows"] for r in completed),
        )
        atomic_json(Path(root) / f"{arm}_{role}_features.json", summary)
        return summary
    finally:
        capture.close()
        features.close()
        data.close()


def quality_arrays(root, arm, role, protocol_id):
    from multimodal_ecommerce.dress_joint_quality import make_targets

    data = Data()
    xs = []
    ys = []
    try:
        for record in data.records(role):
            saved = load_cache(root, arm, role, record, protocol_id)
            if saved is None:
                raise ValueError("Full original cohort features required")
            value, _ = saved
            xs.append(value["x"])
            ys.append(make_targets(value["mask_ious"], value["gt_labels"]))
    finally:
        data.close()
    return np.concatenate(xs), np.concatenate(ys)
