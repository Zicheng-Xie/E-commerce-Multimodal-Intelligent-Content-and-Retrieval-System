"""Reproducible official-train score learning with a fixed H1 development cache."""

from __future__ import annotations

import gc
import hashlib
import heapq
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np

from multimodal_ecommerce.ap50_head import FEATURE_NAMES, ap50_targets, extract_features
from multimodal_ecommerce.grounded_segmentation import (
    digest,
    dump,
    gt_arrays,
    iter_rows,
    load_prediction,
    mapped_row,
    resume_record,
    save_prediction,
    verify_input,
)
from multimodal_ecommerce.mask_mode_run import MaskModeStudy
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.selected_segmentation import SelectedPredictor, load_selection


def _read(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _immutable(path: Path, value: dict) -> None:
    if path.exists() and _read(path) != value:
        raise ValueError("Frozen AP50 experiment changed: " + str(path))
    if not path.exists():
        dump(path, value)


def select_train(path: Path, validation_hashes: set, settings: dict) -> list:
    """Stream a hash-ordered train-only subset with no validation pixel overlap.

    Args:
        path: Original v2 official train JSONL.
        validation_hashes: Pixel hashes of the entire official validation split.
        settings: Frozen image count and namespace.

    Returns:
        Complete original train records; repeated pixels use first source occurrence.
    """
    seen = set()

    def _eligible():
        for row in iter_rows(path):
            if row["split"] != "train":
                raise ValueError("Non-train row in training source")
            image_hash = row["image_sha256"]
            if (
                row.get("eligible")
                and image_hash not in validation_hashes
                and image_hash not in seen
            ):
                seen.add(image_hash)
                yield row

    def _key(row):
        return (
            hashlib.sha256(
                (settings["train_namespace"] + row["image_id"]).encode()
            ).hexdigest(),
            row["image_id"],
        )

    selected = heapq.nsmallest(settings["train_images"], _eligible(), key=_key)
    if len(selected) != settings["train_images"]:
        raise ValueError("Insufficient fixed train records")
    for row in selected:
        mapped_row(row)
    return selected


class AP50Study:
    """Own one bounded head experiment without replacing the adopted H1 runtime."""

    def __init__(self, root: Path, config: Path) -> None:
        """Retain locations for immutable experiment settings.

        Args:
            root: Independent artifact directory.
            config: Fixed data, training and selection settings.
        """
        self.root, self.config = root, config

    def prepare(self) -> dict:
        """Freeze train sampling and the already measured 500-image baseline.

        Returns:
            Protocol with model/source identities and isolated split records.
        """
        from module3_grounded_prompt import checked_predictions

        cfg = _read(self.config)
        if (
            cfg["train_images"] != 512
            or cfg["seeds"] != [42, 7]
            or cfg["architectures"] != ["linear", "mlp16"]
            or cfg["threads"] != 2
            or cfg["score_blend"] != 0.5
            or cfg["epochs"] != 100
        ):
            raise ValueError("Bounded experiment settings changed")
        if (
            cfg["confirmation_allowed"]
            or cfg["test_allowed"]
            or cfg["automatic_adoption"]
        ):
            raise ValueError(
                "Training experiment cannot open holdout/test or auto-adopt"
            )
        selection = load_selection(Path(cfg["selection"]))
        if (
            selection["selected_candidate"] != "H1"
            or selection["effective_mask_mode"] != "hq_only"
        ):
            raise ValueError("Current adopted H1 required")
        MaskModeStudy(
            Path("artifacts/module3_mask_mode_v1"),
            Path("configs/module3_mask_mode_v1.json"),
        ).verify()
        data = Path(cfg["official_data"])
        manifest = _read(data / "manifest.json")
        for name in ("train.jsonl", "validation.jsonl"):
            if sha256_file(data / name) != manifest["files"][name]:
                raise ValueError("Official release changed")
        validation_hashes = set()
        for row in iter_rows(data / "validation.jsonl"):
            if row["split"] != "validation":
                raise ValueError("Official validation source mismatch")
            validation_hashes.add(row["image_sha256"])
        train = select_train(data / "train.jsonl", validation_hashes, cfg)
        for row in train:
            verify_input(row)
        validation = list(iter_rows(cfg["development_manifest"]))
        if len(validation) != 500 or any(
            r["split"] != "validation" for r in validation
        ):
            raise ValueError("Expected unchanged 500-image development list")
        if {r["image_sha256"] for r in train} & {r["image_sha256"] for r in validation}:
            raise ValueError("Train/development pixel overlap")
        subsets = self.root / "subsets"
        subsets.mkdir(parents=True, exist_ok=True)
        train_bytes = "".join(
            json.dumps(r, ensure_ascii=False) + "\n" for r in train
        ).encode()
        for name, value in (
            ("train.jsonl", train_bytes),
            ("validation.jsonl", Path(cfg["development_manifest"]).read_bytes()),
        ):
            p = subsets / name
            if p.exists() and p.read_bytes() != value:
                raise ValueError("Frozen subset changed")
            if not p.exists():
                p.write_bytes(value)
        records = checked_predictions(
            Path(cfg["development_predictions"]), Path(cfg["development_manifest"])
        )
        paths = [
            self.config,
            Path(cfg["selection"]),
            Path(selection["base_config"]),
            data / "manifest.json",
            data / "train.jsonl",
            data / "validation.jsonl",
            Path(cfg["development_manifest"]),
            Path(cfg["development_curves"]),
            Path(cfg["development_compact"]),
            subsets / "train.jsonl",
            subsets / "validation.jsonl",
        ]
        source = [
            Path("src/multimodal_ecommerce") / n
            for n in (
                "ap50_head.py",
                "ap50_run.py",
                "ap50_experiment.py",
                "grounded_segmentation.py",
                "selected_segmentation.py",
                "mask_mode.py",
                "regression_metrics.py",
                "instance_accumulator.py",
            )
        ] + [
            Path("scripts/module3_ap50.py"),
            Path("scripts/module3_class_regression.py"),
        ]
        paths += source
        spec = dict(
            config=cfg,
            selection=selection,
            feature_names=FEATURE_NAMES,
            files={str(p): sha256_file(p) for p in paths},
            validation_predictions={
                r["image_id"]: r["prediction_sha256"] for r in records
            },
            purpose="train_only_ap50_heads",
            target="predicted class matches GT and mask IoU>=0.5; good duplicates may both be positive",
            train_pixel_policy="exclude full official validation hashes; first eligible source occurrence per pixel hash; then fixed ID hash order",
            train_counts=dict(
                Counter(
                    o["category_id"] for r in train for o in mapped_row(r)["objects"]
                )
            ),
            validation_images=500,
            confirmation_inference_images=0,
            test_used=False,
            large_models_trainable=False,
        )
        _immutable(self.root / "protocol.json", spec)
        for p in source + [self.config]:
            target = self.root / "source" / p
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(p, target)
            elif sha256_file(target) != sha256_file(p):
                raise ValueError("Source snapshot differs")
        print("PREPARED", len(train), len(validation), spec["train_counts"], flush=True)
        return spec

    def verify(self) -> dict:
        """Verify provenance before cache reuse without loading model weights.

        Returns:
            Frozen experiment identity.
        """
        spec = _read(self.root / "protocol.json")
        for name, expected in spec["files"].items():
            if sha256_file(Path(name)) != expected:
                raise ValueError("AP50 frozen dependency changed: " + name)
        load_selection(Path(spec["config"]["selection"]))
        MaskModeStudy(
            Path("artifacts/module3_mask_mode_v1"),
            Path("configs/module3_mask_mode_v1.json"),
        ).verify()
        return spec

    def _collect(self, spec: dict, split: str) -> dict:
        from module3_class_regression import _mask_overlaps

        rows = list(iter_rows(self.root / "subsets" / (split + ".jsonl")))
        key = digest(spec)
        cfg = spec["config"]
        hashes = {}
        predictor = None
        try:
            for i, row in enumerate(rows):
                verify_input(row)
                stem = row["image_id"].replace("/", "_")
                folder = self.root / "features" / split
                file = folder / (stem + ".npz")
                receipt = file.with_suffix(".json")
                prediction_path = (
                    self.root / "train_predictions"
                    if split == "train"
                    else Path(cfg["development_predictions"]) / "predictions"
                ) / (stem + ".npz")
                if receipt.exists():
                    previous = _read(receipt)
                    if (
                        previous["identity_sha256"] != key
                        or previous["image_sha256"] != row["image_sha256"]
                        or previous["annotation_sha256"] != row["annotation_sha256"]
                        or sha256_file(file) != previous["features_sha256"]
                        or sha256_file(prediction_path) != previous["prediction_sha256"]
                    ):
                        raise ValueError("Feature cache mismatch")
                else:
                    if split == "train":
                        committed = resume_record(
                            self.root / "train_predictions", row, key
                        )
                        if committed is None:
                            if predictor is None:
                                predictor = SelectedPredictor(spec["selection"])
                            pred, timing = predictor.predict(row["image_path"])
                            prediction_path.parent.mkdir(parents=True, exist_ok=True)
                            save_prediction(
                                prediction_path, pred, (row["height"], row["width"])
                            )
                            dump(
                                prediction_path.with_suffix(".json"),
                                dict(
                                    image_id=row["image_id"],
                                    identity_sha256=key,
                                    image_sha256=row["image_sha256"],
                                    annotation_sha256=row["annotation_sha256"],
                                    prediction_sha256=sha256_file(prediction_path),
                                    timing=timing,
                                    model_inputs="image_pixels_only",
                                ),
                            )
                        pred = load_prediction(prediction_path)
                    else:
                        if (
                            sha256_file(prediction_path)
                            != spec["validation_predictions"][row["image_id"]]
                        ):
                            raise ValueError("Original H1 prediction changed")
                        pred = load_prediction(prediction_path)
                    if pred["mask_mode_code"].item() != 1:
                        raise ValueError("HQ-only predictions required")
                    features = extract_features(row["image_path"], pred)
                    arrays = dict(features=features, predicted_labels=pred["labels"])
                    if split == "train":
                        labels, masks, _ = gt_arrays(mapped_row(row))
                        arrays["targets"] = ap50_targets(
                            pred["labels"], labels, _mask_overlaps(pred["masks"], masks)
                        )
                    folder.mkdir(parents=True, exist_ok=True)
                    temp = file.with_suffix(".tmp.npz")
                    np.savez_compressed(temp, **arrays)
                    os.replace(temp, file)
                    dump(
                        receipt,
                        dict(
                            identity_sha256=key,
                            split=split,
                            image_id=row["image_id"],
                            image_sha256=row["image_sha256"],
                            annotation_sha256=row["annotation_sha256"],
                            prediction_sha256=sha256_file(prediction_path),
                            features_sha256=sha256_file(file),
                            instances=len(pred["labels"]),
                            targets_present=split == "train",
                        ),
                    )
                hashes[row["image_id"]] = sha256_file(file)
                dump(
                    self.root / "state.json",
                    dict(
                        status="running",
                        stage="features_" + split,
                        completed=i + 1,
                        requested=len(rows),
                    ),
                )
                if (i + 1) % 10 == 0 or i == 0:
                    print("FEATURES", split, i + 1, "/", len(rows), flush=True)
        finally:
            del predictor
            gc.collect()
        dump(self.root / (split + "_feature_hashes.json"), hashes)
        return hashes

    def report(self) -> None:
        """Render current committed experiment results without new inference."""
        from multimodal_ecommerce.ap50_experiment import write_report

        write_report(self.root)

    def run(self) -> None:
        """Generate train candidates, fit small heads and evaluate cached validation."""
        from multimodal_ecommerce.ap50_experiment import train_and_evaluate

        if not (self.root / "protocol.json").exists():
            self.prepare()
        spec = self.verify()
        started = time.time()
        try:
            self._collect(spec, "train")
            self._collect(spec, "validation")
            dump(
                self.root / "state.json",
                dict(status="running", stage="fit_and_evaluate"),
            )
            result = train_and_evaluate(self.root, spec)
            self.verify()
            dump(
                self.root / "state.json",
                dict(
                    status="completed",
                    stage="finished",
                    result=result,
                    train_images=512,
                    validation_images=500,
                    large_models_trained=False,
                    small_heads_trained=True,
                    current_adopted_candidate="H1",
                    automatic_adoption=False,
                    confirmation_inference_images=0,
                    test_used=False,
                    github_uploaded=False,
                    seconds_this_attempt=time.time() - started,
                ),
            )
            self.report()
        except Exception as exc:
            dump(
                self.root / "state.json",
                dict(status="failed", error_type=type(exc).__name__, error=str(exc)),
            )
            self.report()
            raise
