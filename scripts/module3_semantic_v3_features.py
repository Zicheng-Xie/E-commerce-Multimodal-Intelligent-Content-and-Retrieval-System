"""Collect pinned FG-CLIP2 text, native ROI and masked-region features."""

from pathlib import Path
import resource
import time

import numpy as np

from module3_semantic_v3_data import CONFIG, ROOT, Data
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_protected_study import atomic_npz
from multimodal_ecommerce.grounded_segmentation import digest, gt_arrays, mapped_row
from multimodal_ecommerce.semantic_tier_encoder import SemanticEncoder
from multimodal_ecommerce.segmentation import sha256_file


def base_logits(scores):
    """Convert six fixed semantic similarities to dress/other logits."""
    scores = np.asarray(scores, dtype=np.float32)
    if scores.ndim != 2 or scores.shape[1] != 6:
        raise ValueError("Expected six aligned semantic groups")
    return 100 * np.column_stack(
        (scores[:, 2], np.max(scores[:, [0, 1, 3, 4, 5]], axis=1))
    )


class Features:
    """Create independently resumable image evidence and paired training features."""

    def __init__(self, data):
        self.data = data
        self.root = data.root
        self.encoder = None

    def _encoder(self):
        if self.encoder is None:
            self.encoder = SemanticEncoder()
        return self.encoder

    def prepare(self):
        encoder = self._encoder()
        bank = encoder.text_bank()
        value = dict(
            encoder=encoder.identity,
            text_sha256=bank["text_sha256"],
            config_sha256=sha256_file(CONFIG),
            source_sha256=sha256_file(Path(__file__)),
            gt_pairing="train_only_iou_at_least_0.75",
            prediction_gt_used=False,
        )
        marker = self.root / "feature_protocol.json"
        if marker.exists() and read(marker) != value:
            raise ValueError("Semantic encoder protocol changed")
        if not marker.exists():
            atomic_json(marker, value)
            atomic_npz(
                self.root / "text_prototypes.npz",
                groups=np.asarray(bank["groups"]),
                short=bank["short"],
                box=bank["box"],
                long=bank["long"],
            )
            atomic_json(
                self.root / "text_bank.json",
                dict(
                    groups=bank["groups"],
                    texts=bank["texts"],
                    sha256=bank["text_sha256"],
                ),
            )
        return digest(value)

    def paths(self, role, image_id):
        stem = self.root / "features" / role / image_id.replace("/", "_")
        return stem.with_suffix(".npz"), stem.with_suffix(".json")

    def receipt(self, role, record, identity):
        output, marker = self.paths(role, record["image_id"])
        if not marker.exists():
            return None
        saved = read(marker)
        if (
            saved["identity"] != identity
            or saved["source_sha256"] != digest(record)
            or saved["sha256"] != sha256_file(output)
        ):
            raise ValueError("Semantic feature cache changed " + record["image_id"])
        return saved

    def collect(self, role, limit=None):
        self.data.catalog(role)
        identity = self.prepare()
        selected = list(self.data.records(role))
        if limit is not None:
            selected = selected[:limit]
        lookup = {r["image_id"]: r for r in self.data.rows(role)}
        records = []
        started = time.perf_counter()
        for number, record in enumerate(selected, 1):
            existing = self.receipt(role, record, identity)
            if existing:
                records.append(existing)
                continue
            row = lookup[record["image_id"]]
            prediction, vectors, _, _, _, _, _ = self.data.load(role, row)
            ids = np.asarray(record["candidate_ids"], dtype=np.int64)
            fg = (
                vectors["x"][:, 1060:2596]
                if len(ids)
                else np.empty((0, 1536), dtype=np.float32)
            )
            if fg.shape != (len(ids), 1536):
                raise ValueError(
                    "Original FG-CLIP2 features differ from the frozen layout"
                )
            tick = time.perf_counter()
            result = self._encoder().encode(
                row["image_path"],
                prediction["masks"][ids],
                prediction["boxes"][ids],
                cached_fg=fg,
            )
            paired = np.full_like(result["features"], np.nan)
            paired_logits = np.full((len(ids), 2), np.nan, dtype=np.float32)
            paired_count = 0
            if role == "train" and len(ids):
                overlaps = np.asarray(record["mask_ious"], dtype=np.float32)
                targets = np.asarray(record["targets"])
                valid = np.isin(targets, [1, 2, 3]) & (
                    overlaps[ids].max(axis=1) >= 0.75
                )
                positions = np.flatnonzero(valid)
                if len(positions):
                    gt_ids = overlaps[ids[positions]].argmax(axis=1)
                    unique, inverse = np.unique(gt_ids, return_inverse=True)
                    _, masks, boxes = gt_arrays(mapped_row(row))
                    gt_result = self._encoder().encode(
                        row["image_path"], masks[unique], boxes[unique]
                    )
                    paired[positions] = gt_result["features"][inverse]
                    paired_logits[positions] = base_logits(gt_result["scores"])[inverse]
                    paired_count = len(positions)
            output, marker = self.paths(role, row["image_id"])
            output.parent.mkdir(parents=True, exist_ok=True)
            atomic_npz(
                output,
                ids=ids,
                features=result["features"],
                scores=result["scores"],
                margin=result["margin"],
                roi_boxes=result["roi_boxes"],
                base_logits=base_logits(result["scores"]),
                paired_gt_features=paired,
                paired_gt_logits=paired_logits,
            )
            value = dict(
                identity=identity,
                source_sha256=digest(record),
                image_id=row["image_id"],
                sha256=sha256_file(output),
                regions=len(ids),
                paired_rows=paired_count,
                cached_fg_reused=result["cached_fg_reused"],
                parity=result["cache_parity"],
                seconds=time.perf_counter() - tick,
                max_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                prediction_gt_used=False,
                gt_training_pairs_used=role == "train",
            )
            atomic_json(marker, value)
            records.append(value)
            if number % 100 == 0:
                print("SEMANTIC_FEATURES", role, number, "/", len(selected), flush=True)
        summary = dict(
            role=role,
            identity=identity,
            images=len(records),
            regions=sum(v["regions"] for v in records),
            paired_rows=sum(v["paired_rows"] for v in records),
            cached_regions=sum(v["regions"] for v in records if v["cached_fg_reused"]),
            receipts_sha256=digest(records),
            summed_image_seconds=sum(v["seconds"] for v in records),
            max_rss=max((v["max_rss"] for v in records), default=0),
            elapsed_this_resume_seconds=time.perf_counter() - started,
        )
        path = self.root / (
            f"{role}_features.json"
            if limit is None
            else f"{role}_features_{limit}.json"
        )
        if path.exists():
            old = read(path)
            if any(
                old[k] != summary[k]
                for k in ("identity", "images", "regions", "receipts_sha256")
            ):
                raise ValueError("Completed semantic feature cohort changed")
            return old
        atomic_json(path, summary)
        return summary

    def load(self, role, record):
        path, marker = self.paths(role, record["image_id"])
        saved = read(marker)
        protocol = read(self.root / "feature_protocol.json")
        if (
            saved["identity"] != digest(protocol)
            or saved["source_sha256"] != digest(record)
            or saved["sha256"] != sha256_file(path)
        ):
            raise ValueError("Semantic feature evidence changed")
        with np.load(path, allow_pickle=False) as data:
            return {k: data[k].copy() for k in data.files}

    def close(self):
        if self.encoder is not None:
            self.encoder.close()
            self.encoder = None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "role",
        choices=(
            "train",
            "calibration",
            "mining",
            "development",
            "formal",
            "confirmation",
        ),
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    data = Data(args.root)
    collector = Features(data)
    try:
        print(collector.collect(args.role, args.limit))
    finally:
        collector.close()
        data.close()
