"""Seal a completed order experiment with input, state and environment receipts."""

import argparse
import json
import math
import platform
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision

from module3_learning import dump
from multimodal_ecommerce.segmentation import sha256_file


def main(root):
    protocol = json.loads((root / "protocol.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    cfg = protocol["configuration"]
    reference_receipt = json.loads(
        (Path(cfg["reference"]["folder"]).parent.parent / "receipt.json").read_text()
    )
    if reference_receipt["torch"] != str(torch.__version__):
        raise ValueError("Torch version differs from the fixed-order reference")
    result = summary["experiments"][0]
    if result["status"] != "completed" or len(result["epochs"]) != 9:
        raise ValueError("Receipt requires all nine complete epochs")
    source_path = Path(cfg["subsets"])
    if sha256_file(source_path) != protocol["identity"]["parent"]["subsets"]:
        raise ValueError("Subset changed")
    source = json.loads(source_path.read_text())
    for row in source["train"] + source["validation"]:
        for key in ["image", "annotation"]:
            if sha256_file(Path(row[key + "_path"])) != row[key + "_sha256"]:
                raise ValueError("Input changed")
    if sha256_file(Path(cfg["weights"])) != protocol["identity"]["parent"]["weights"]:
        raise ValueError("Initialization changed")
    trainer = Path("scripts/module3_config_comparison.py")
    if sha256_file(trainer) != protocol["source_sha256"]:
        raise ValueError("Trainer source changed during execution")
    checkpoints = []
    for epoch in result["epochs"]:
        path = Path(epoch["checkpoint"])
        report = json.loads((path.parent / "report.json").read_text())
        if not report["batchnorm"]["unchanged"] or len(report["training_log"]) != 1000:
            raise ValueError("BN or update count mismatch")
        if any(
            not all(math.isfinite(v) for v in row["losses"].values())
            or not math.isfinite(row["classifier_gradient_norm"])
            for row in report["training_log"]
        ):
            raise ValueError("Nonfinite loss or classifier gradient")
        checkpoints.append(
            dict(
                path=str(path),
                epoch=epoch["epoch"],
                sha256=sha256_file(path),
                bytes=path.stat().st_size,
            )
        )
    path = Path(result["epochs"][-1]["checkpoint"])
    state = torch.load(path, map_location="cpu", weights_only=True)
    control = torch.load(
        Path(cfg["reference"]["folder"]) / "checkpoint.pt",
        map_location="cpu",
        weights_only=True,
    )
    frozen = [k for k in state["model"] if k.startswith("backbone.")]
    if not all(torch.equal(state["model"][k], control["model"][k]) for k in frozen):
        raise ValueError("Frozen backbone differs from the fixed-order reference")
    bn = [
        k
        for k in frozen
        if k.endswith(("running_mean", "running_var", "num_batches_tracked"))
    ]
    if state["step"] != 9000 or state["epoch"] != 9 or state["pending_validation"]:
        raise ValueError("Final state incomplete")
    dump(
        root / "checkpoint_manifest.json",
        dict(
            checkpoints=checkpoints,
            official_initialization_sha256=protocol["identity"]["parent"]["weights"],
        ),
    )
    dump(
        root / "environment.json",
        dict(
            python=sys.version,
            platform=platform.platform(),
            machine=platform.machine(),
            torch=torch.__version__,
            torchvision=torchvision.__version__,
            numpy=np.__version__,
            training_device="cpu",
            training_threads=2,
            batch_size=1,
            reference_torch=reference_receipt["torch"],
            reference_python=reference_receipt["python"],
            reference_platform=reference_receipt["platform"],
        ),
    )
    dump(
        root / "receipt.json",
        dict(
            status="completed",
            train_images=len(source["train"]),
            validation_images=len(source["validation"]),
            verified_image_annotation_pairs=1106,
            epochs=9,
            updates=9000,
            checkpoint=str(path),
            checkpoint_sha256=sha256_file(path),
            frozen_backbone_tensors_unchanged_vs_reference=len(frozen),
            batchnorm_buffers_unchanged_vs_reference=len(bn),
            fixed_comparison=summary["fixed_comparisons"]["order_shuffle"],
            elapsed_seconds=summary["elapsed_seconds"],
            budget_seconds=cfg["budget_seconds"],
            test_used=False,
            github_uploaded=False,
            cloud_training=False,
        ),
    )
    final = root / "final_source"
    final.mkdir()
    paths = [
        trainer,
        Path("scripts/module3_scale_training_report.py"),
        Path("scripts/module3_order_diagnosis.py"),
        Path(__file__),
        Path("scripts/module3_learning.py"),
        Path("scripts/module3_instances.py"),
        Path("scripts/module3_freeze_experiment.py"),
        Path("src/multimodal_ecommerce/segmentation_order.py"),
        Path("src/multimodal_ecommerce/segmentation_probe.py"),
        Path("tests/test_module3_epoch_order.py"),
        Path("tests/test_module3_class3_probe.py"),
        Path("configs/module3_order_shuffle_seed42.json"),
    ]
    for p in paths:
        shutil.copy2(p, final / p.name)
    dump(
        final / "manifest.json",
        [dict(path=str(p), sha256=sha256_file(p)) for p in paths],
    )
    print(json.dumps(dict(status="sealed", epochs=9, updates=9000, bn_buffers=len(bn))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
