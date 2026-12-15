"""Run a frozen class-specific candidate after the complete B1 predictor."""

import argparse
from pathlib import Path
import threading

import numpy as np
from PIL import Image

from module3_upper_lower_predict import save
from multimodal_ecommerce.classwise_quality import (
    apply_scores,
    lower_mask_features,
    quality_value,
)
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.joint_storage import StorageGuard
from multimodal_ecommerce.module3_lower_release import (
    CURRENT_DEFAULT,
    CurrentLowerPredictor,
)
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.upper_lower_quality import predict


class ClasswisePredictor:
    def __init__(self, config):
        import torch

        self.path = Path(config)
        self.config_sha256 = sha256_file(self.path)
        self.config = read(self.path)
        self.verify()
        self.heads = {
            branch["category"]: torch.load(
                branch["checkpoint"], map_location="cpu", weights_only=True
            )
            for branch in self.config["branches"]
        }
        self.base = CurrentLowerPredictor(CURRENT_DEFAULT)
        self._lock = threading.Lock()
        self.last_baseline = None

    def verify(self):
        if (
            self.config.get("kind") != "module3_classwise_candidate"
            or self.config["baseline_sha256"] != sha256_file(CURRENT_DEFAULT)
            or sha256_file(self.path) != self.config_sha256
        ):
            raise ValueError("Classwise selection or B1 baseline changed")
        for path, checksum in self.config["evidence"].items():
            if sha256_file(Path(path)) != checksum:
                raise ValueError(f"Classwise evidence changed: {path}")
        seen = set()
        for branch in self.config["branches"]:
            cat = branch["category"]
            if (
                cat not in (1, 2)
                or cat in seen
                or branch["method"][0] != {1: "U", 2: "L"}[cat]
            ):
                raise ValueError("Misassigned or duplicated classwise branch")
            if sha256_file(Path(branch["checkpoint"])) != branch["checkpoint_sha256"]:
                raise ValueError("Classwise score weights changed")
            seen.add(cat)
        if not seen:
            raise ValueError("At least one evaluated classwise branch is required")

    @property
    def last_supplemental(self):
        return self.base.last_supplemental

    def predict(self, image_path):
        with self._lock:
            self.verify()
            baseline, receipt = self.base.predict(image_path)
            output = baseline
            before_lower = self.base.predictor.last_baseline
            features = self.base.predictor.base.predictor.last_features
            for branch in self.config["branches"]:
                cat, method = branch["category"], branch["method"]
                ids = np.flatnonzero(baseline["labels"] == cat)
                part = baseline["labels"][features["ids"]] == cat
                if not np.array_equal(features["ids"][part], ids):
                    raise ValueError(
                        "Live quality features differ from prediction slots"
                    )
                x = features["x"][part]
                if method == "L-B":
                    x = lower_mask_features(
                        image_path,
                        x,
                        baseline["boxes"][ids],
                        before_lower["masks"][ids],
                        baseline["masks"][ids],
                    )
                qualities = quality_value(predict(self.heads[cat], x), method)
                output = apply_scores(output, cat, ids, qualities, branch["alpha"])
            self.verify()
            self.last_baseline = baseline
            return output, dict(
                baseline=receipt,
                configuration_sha256=self.config_sha256,
                methods={
                    str(b["category"]): b["method"] for b in self.config["branches"]
                },
                only_scores_changed=True,
                gt_used=False,
            )

    def close(self):
        self.base.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    guard = StorageGuard(args.output / "storage")
    model = ClasswisePredictor(args.config)
    try:
        for image_path in args.images:
            checksum = sha256_file(image_path)
            stem = args.output / checksum
            prediction = stem.with_suffix(".npz")
            supplemental = stem.with_suffix(".supplemental.npz")
            receipt_path = stem.with_suffix(".json")
            if any(p.exists() for p in (prediction, supplemental, receipt_path)):
                raise ValueError("Refusing to overwrite an existing prediction")
            output, receipt = model.predict(str(image_path))
            if sha256_file(image_path) != checksum:
                raise ValueError("Image changed during inference")
            with Image.open(image_path) as image:
                shape = image.height, image.width
            save(prediction, output, shape, guard)
            save(supplemental, model.last_supplemental, shape, guard)
            guard.atomic_json(
                receipt_path,
                dict(
                    image_sha256=checksum,
                    prediction_sha256=sha256_file(prediction),
                    supplemental_sha256=sha256_file(supplemental),
                    timing=receipt,
                ),
            )
            print("Predicted", prediction, flush=True)
    finally:
        model.close()


if __name__ == "__main__":
    main()
