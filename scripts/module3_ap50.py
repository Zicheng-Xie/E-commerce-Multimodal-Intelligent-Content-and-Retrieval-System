"""Prepare, run or inspect the focused official-train AP50 scoring experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from module3_grounded_prompt import exclusive
from multimodal_ecommerce.ap50_head import FocusedPredictor
from multimodal_ecommerce.ap50_run import AP50Study
from multimodal_ecommerce.grounded_segmentation import digest, dump, save_prediction
from multimodal_ecommerce.segmentation import sha256_file


def main() -> None:
    """Dispatch a resumable bounded experiment without opening holdout data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("prepare", "run", "report", "verify", "predict")
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/module3_ap50_v1.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/module3_ap50_v1")
    )
    parser.add_argument("--images", nargs="*", type=Path)
    parser.add_argument("--prediction-output", type=Path)
    args = parser.parse_args()
    study = AP50Study(args.output, args.config)
    with exclusive(args.output):
        if args.command == "prepare":
            study.prepare()
            study.report()
        elif args.command == "run":
            study.run()
        elif args.command == "report":
            study.verify()
            study.report()
        elif args.command == "predict":
            _predict(study, args)
        else:
            study.verify()
            print("VERIFIED AP50 experiment", flush=True)


def _predict(study, args):
    import torch

    spec = study.verify()
    bundle = json.loads((args.output / "candidate_heads.json").read_text())
    if not args.images or bundle["study_sha256"] != digest(spec):
        raise ValueError("Images and a verified upper-priority candidate are required")
    heads = {}
    for category, record in bundle["heads"].items():
        path = Path(record["path"])
        if sha256_file(path) != record["sha256"]:
            raise ValueError("Head weight checksum mismatch")
        heads[category] = torch.load(path, map_location="cpu", weights_only=True)
    if "1" not in heads:
        raise ValueError("No replicated upper AP50 candidate")
    model = FocusedPredictor(spec["selection"], heads, bundle["blend"])
    folder = args.prediction_output or args.output / "inference"
    for image_path in args.images:
        fingerprint = sha256_file(image_path)
        target = folder / (fingerprint + ".npz")
        if target.exists():
            raise ValueError("Refusing to overwrite an existing focused prediction")
        result, timing = model.predict(str(image_path))
        target.parent.mkdir(parents=True, exist_ok=True)
        save_prediction(target, result, result["masks"].shape[1:])
        dump(
            target.with_suffix(".json"),
            dict(
                image_sha256=fingerprint,
                prediction_sha256=sha256_file(target),
                head_bundle_sha256=sha256_file(args.output / "candidate_heads.json"),
                timing=timing,
                gt_used=False,
                purpose="experimental_not_adopted",
            ),
        )
        print("PREDICTED", target, flush=True)


if __name__ == "__main__":
    main()
