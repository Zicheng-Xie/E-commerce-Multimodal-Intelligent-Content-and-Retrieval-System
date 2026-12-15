"""Real fixed-20-image CPU/MPS HQ-only timing and two-image LoRA gradient pilot.

The benchmark uses existing model-produced regions. Ground truth is accessed
only in the separately named training-gradient pilot, never prompt inference.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch

from module3_semantic_v3_data import Data
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_joint_refinement import (
    _frozen_sha,
    attach_lora,
    cache_image,
    construct_prompts,
    decode_train,
    refine,
    segmentation_loss,
)
from multimodal_ecommerce.dress_protected_study import atomic_npz
from multimodal_ecommerce.grounded_scoring import NativeSegmenter
from multimodal_ecommerce.grounded_segmentation import (
    digest,
    gt_arrays,
    load_prediction,
    mapped_row,
)
from multimodal_ecommerce.segmentation import sha256_file

ROOT = Path("artifacts/module3_dress_joint_quality_v1")
CONFIG = Path("configs/module3_grounded_v1.json")
MODULE = Path("src/multimodal_ecommerce/dress_joint_refinement.py")


def freeze(path, value):
    if path.exists() and read(path) != value:
        raise ValueError("Benchmark identity changed: " + str(path))
    if not path.exists():
        atomic_json(path, value)
    return value


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    data = Data()
    rows = {r["image_id"]: r for r in data.rows("train")}
    cases, pilot = [], []
    try:
        for record in data.records("train"):
            image_id = record["image_id"]
            path = Path(record["prediction_path"])
            current = load_prediction(path)
            ids = sorted(
                int(i) for i in record["candidate_ids"] if current["masks"][i].any()
            )
            if len(cases) < 20 and ids:
                row = rows[image_id]
                cases.append(
                    dict(
                        image_id=image_id,
                        split="train",
                        image_path=row["image_path"],
                        image_sha256=row["image_sha256"],
                        prediction_path=str(path),
                        prediction_sha256=sha256_file(path),
                        candidate_ids=ids[:4],
                        catalog_sha256=digest(record),
                    )
                )
            if len(pilot) < 2:
                gt = np.asarray(record["gt_labels"])
                dress = np.flatnonzero(gt == 3)
                if len(dress):
                    ious = np.asarray(record["mask_ious"]).reshape(
                        record["native_count"], len(gt)
                    )
                    eligible = [
                        (i, int(dress[np.argmax(ious[i, dress])]))
                        for i in ids
                        if ious[i, dress].max() >= 0.1
                    ]
                    if eligible:
                        index, target = eligible[0]
                        row = rows[image_id]
                        labels, masks, _ = gt_arrays(mapped_row(row))
                        pilot.append(
                            dict(
                                image_id=image_id,
                                split="train",
                                image_path=row["image_path"],
                                image_sha256=row["image_sha256"],
                                prediction_path=str(path),
                                prediction_sha256=sha256_file(path),
                                candidate_id=index,
                                target=target,
                                annotation_path=row["annotation_path"],
                                annotation_sha256=row["annotation_sha256"],
                                target_mask_sha256=__import__("hashlib")
                                .sha256(masks[target].tobytes())
                                .hexdigest(),
                                target_category=int(labels[target]),
                                selection_gt_used=True,
                            )
                        )
            if len(cases) == 20 and len(pilot) == 2:
                break
        if len(cases) != 20 or len(pilot) != 2:
            raise ValueError(
                "The real frozen training pool lacks benchmark/pilot cases"
            )
        training_pairs = training_images = 0
        for record in data.records("train"):
            targets = np.flatnonzero(np.asarray(record["gt_labels"]) == 3)
            ids = np.asarray(record["candidate_ids"], np.int64)
            if not len(targets) or not len(ids):
                continue
            overlaps = np.asarray(record["mask_ious"]).reshape(
                record["native_count"], len(record["gt_labels"])
            )
            accepted = int((overlaps[np.ix_(ids, targets)] >= 0.1).any(axis=0).sum())
            training_pairs += accepted
            training_images += int(accepted > 0)
        cfg = read(CONFIG)
        files = [
            Path(__file__),
            MODULE,
            CONFIG,
            Path(cfg["sam_path"]) / "sam_hq_vit_b.pth",
            Path(cfg["sam_source"]) / "segment_anything/predictor.py",
            Path(cfg["sam_source"]) / "segment_anything/modeling/mask_decoder_hq.py",
        ]
        value = dict(
            schema_version=1,
            cases=cases,
            pilot=pilot,
            input_sha256={str(p): sha256_file(p) for p in files},
            recipe=dict(
                iterations=[1, 2],
                original_box=True,
                gamma=4.0,
                strength=30,
                hq_token_only=True,
                max_candidates=4,
            ),
            comparison_tolerances=dict(
                minimum_mask_iou=0.995, maximum_quality_abs_error=0.001
            ),
            inference_gt_used=False,
            training_pilot_gt_used=True,
            training_pairs_estimate=training_pairs,
            training_images_estimate=training_images,
            benchmark_selection="first_20_nonempty_candidates_in_original_train_image_id_order",
            pilot_selection="first_two_training_images_with_partial_or_complete_dress_overlap",
        )
        freeze(ROOT / "benchmark_manifest.json", value)
        return value
    finally:
        data.close()


def verified_manifest():
    value = read(ROOT / "benchmark_manifest.json")
    for filename, expected in value["input_sha256"].items():
        if sha256_file(Path(filename)) != expected:
            raise ValueError(
                "Benchmark code, weights, or configuration changed: " + filename
            )
    return value


def _pixels(case):
    path = Path(case["image_path"])
    if sha256_file(path) != case["image_sha256"]:
        raise ValueError("Original image bytes changed")
    if sha256_file(Path(case["prediction_path"])) != case["prediction_sha256"]:
        raise ValueError("Predicted prompt geometry changed")
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"))
    return pixels, load_prediction(case["prediction_path"])


def _sync(device):
    if device == "mps":
        torch.mps.synchronize()


def _load(device):
    if device not in ("cpu", "mps"):
        raise ValueError("This experiment uses local CPU/MPS only")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not accessible in this process")
    cfg = read(CONFIG)
    cfg.update(threads=2, hq_token_only=True, multimask_output=False)
    before = time.perf_counter()
    segmenter = NativeSegmenter(cfg)
    segmenter.sam.to(device)
    _sync(device)
    return segmenter, time.perf_counter() - before


def device_benchmark(device):
    manifest = verified_manifest()
    identity = digest(manifest)
    output = ROOT / f"benchmark_{device}.json"
    if output.exists() and read(output).get("status") == "complete":
        result = read(output)
        if result["identity"] != identity:
            raise ValueError("Completed device benchmark changed")
        return result
    segmenter, load_seconds = _load(device)
    predictor = segmenter.sam_predictor
    counts = dict(image_encoder_calls=0, mask_decoder_calls=0)
    hooks = [
        obj.register_forward_pre_hook(
            lambda *args, key=key: counts.__setitem__(key, counts[key] + 1)
        )
        for obj, key in (
            (segmenter.sam.image_encoder, "image_encoder_calls"),
            (segmenter.sam.mask_decoder, "mask_decoder_calls"),
        )
    ]
    cases = []
    started = time.perf_counter()
    new_calls = dict(image_encoder_calls=0, mask_decoder_calls=0)
    try:
        for number, case in enumerate(manifest["cases"], 1):
            stem = ROOT / f"benchmark_{device}_{number:02}"
            marker, path = stem.with_suffix(".json"), stem.with_suffix(".npz")
            if marker.exists():
                value = read(marker)
                if (
                    value["identity"] != identity
                    or value["case"] != case
                    or value["arrays_sha256"] != sha256_file(path)
                ):
                    raise ValueError("Cached benchmark output changed")
                cases.append(value)
                continue
            pixels, current = _pixels(case)
            ids = np.asarray(case["candidate_ids"], np.int64)
            prior = counts.copy()
            _sync(device)
            before = time.perf_counter()
            result = refine(
                predictor, pixels, current["masks"][ids], current["boxes"][ids]
            )
            _sync(device)
            seconds = time.perf_counter() - before
            actual = {key: counts[key] - prior[key] for key in counts}
            if any(actual[key] != result["receipt"][key] for key in actual):
                raise ValueError(
                    "Refinement receipt differs from actual native model hooks"
                )
            arrays = {"mask_shape": np.asarray(result["R1"]["masks"].shape)}
            for branch in ("R1", "R2"):
                arrays[branch + "_mask_bits"] = np.packbits(
                    result[branch]["masks"].reshape(-1)
                )
                arrays[branch + "_quality"] = result[branch]["quality"]
            atomic_npz(path, **arrays)
            value = dict(
                identity=identity,
                case=case,
                seconds=seconds,
                actual_calls=actual,
                receipt=result["receipt"],
                arrays_sha256=sha256_file(path),
                process_peak_rss_bytes=resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss,
                mps_driver_allocated_bytes=(
                    int(torch.mps.driver_allocated_memory())
                    if device == "mps"
                    else None
                ),
            )
            atomic_json(marker, value)
            for key in actual:
                new_calls[key] += actual[key]
            cases.append(value)
            predictor.reset_image()
            print(
                "JOINT_DEVICE_BENCHMARK",
                device,
                number,
                "/",
                len(manifest["cases"]),
                seconds,
                flush=True,
            )
        result = dict(
            identity=identity,
            device=device,
            status="complete",
            images=len(cases),
            model_load_seconds=load_seconds,
            per_image_seconds=[c["seconds"] for c in cases],
            summed_image_seconds=sum(c["seconds"] for c in cases),
            elapsed_this_resume_seconds=time.perf_counter() - started,
            actual_calls={
                key: sum(c["actual_calls"][key] for c in cases) for key in counts
            },
            new_actual_calls_this_resume=new_calls,
            median_image_seconds=float(np.median([c["seconds"] for c in cases])),
            max_process_peak_rss_bytes=max(c["process_peak_rss_bytes"] for c in cases),
            cases_sha256=digest(cases),
            inference_gt_used=False,
            actual_dino_calls=0,
        )
        atomic_json(output, result)
        return result
    finally:
        for handle in hooks:
            handle.remove()
        predictor.reset_image()
        del predictor, segmenter
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()


def gradient_pilot(device):
    manifest = verified_manifest()
    identity = digest(manifest)
    path = ROOT / f"benchmark_pilot_{device}.json"
    if path.exists() and read(path).get("status") == "complete":
        result = read(path)
        if result["identity"] != identity:
            raise ValueError("Completed gradient pilot changed")
        return result
    segmenter, load_seconds = _load(device)
    predictor, sam = segmenter.sam_predictor, segmenter.sam
    data = Data()
    rows = {r["image_id"]: r for r in data.rows("train")}
    samples = []
    try:
        for case in manifest["pilot"]:
            pixels, current = _pixels(case)
            row = rows[case["image_id"]]
            if sha256_file(Path(row["annotation_path"])) != case["annotation_sha256"]:
                raise ValueError("Training-only ground-truth bytes changed")
            _, masks, _ = gt_arrays(mapped_row(row))
            target = masks[case["target"]]
            if (
                __import__("hashlib").sha256(target.tobytes()).hexdigest()
                != case["target_mask_sha256"]
            ):
                raise ValueError("Training-only target mask changed")
            index = case["candidate_id"]
            prompts = construct_prompts(
                current["masks"][index], current["boxes"][index], predictor
            )
            _sync(device)
            before = time.perf_counter()
            cache = cache_image(predictor, pixels)
            _sync(device)
            samples.append(
                dict(
                    case=case,
                    encoder_cache=cache,
                    target=target.astype(np.float32),
                    boxes=current["boxes"][index : index + 1],
                    prompts=prompts,
                    encode_seconds=time.perf_counter() - before,
                )
            )
        torch.manual_seed(42)
        with torch.no_grad():
            sample = samples[0]
            before = (
                decode_train(
                    predictor,
                    sample["encoder_cache"],
                    sample["boxes"],
                    sample["prompts"]["mask_input"],
                    sample["prompts"]["point_coords"],
                    sample["prompts"]["point_labels"],
                )
                .detach()
                .cpu()
            )
        injections = attach_lora(sam, 8)
        base_sha = _frozen_sha(sam)
        with torch.no_grad():
            after = (
                decode_train(
                    predictor,
                    sample["encoder_cache"],
                    sample["boxes"],
                    sample["prompts"]["mask_input"],
                    sample["prompts"]["point_coords"],
                    sample["prompts"]["point_labels"],
                )
                .detach()
                .cpu()
            )
        parity = float((before - after).abs().max())
        if parity > 1e-5:
            raise ValueError("Zero-initialized decoder adapter failed output parity")
        parameters = {
            name: value for name, value in sam.named_parameters() if value.requires_grad
        }
        optimizer = torch.optim.AdamW(
            parameters.values(), lr=0.0001, weight_decay=0.0001
        )
        steps = []
        for sample in samples:
            optimizer.zero_grad(set_to_none=True)
            _sync(device)
            started = time.perf_counter()
            prompts = sample["prompts"]
            logits = decode_train(
                predictor,
                sample["encoder_cache"],
                sample["boxes"],
                prompts["mask_input"],
                prompts["point_coords"],
                prompts["point_labels"],
            )
            loss = segmentation_loss(logits, sample["target"])
            loss.backward()
            _sync(device)
            if not torch.isfinite(loss) or any(
                p.grad is None or not torch.isfinite(p.grad).all()
                for p in parameters.values()
            ):
                raise ValueError("Native adapter gradient is missing or nonfinite")
            if not any(torch.count_nonzero(p.grad) for p in parameters.values()):
                raise ValueError("No decoder adapter receives a real gradient")
            if any(p.grad is not None for p in sam.parameters() if not p.requires_grad):
                raise ValueError("An original frozen HQ parameter received a gradient")
            optimizer.step()
            _sync(device)
            steps.append(
                dict(
                    image_id=sample["case"]["image_id"],
                    loss=float(loss.detach().cpu()),
                    update_seconds=time.perf_counter() - started,
                    encoder_seconds=sample["encode_seconds"],
                    all_adapter_gradients_finite=True,
                    frozen_gradients_absent=True,
                )
            )
            print(
                "JOINT_REAL_GRADIENT",
                device,
                len(steps),
                "/",
                len(samples),
                steps[-1],
                flush=True,
            )
        unchanged = _frozen_sha(sam) == base_sha
        if not unchanged:
            raise ValueError("Frozen HQ model weights changed in the two-image pilot")
        result = dict(
            status="complete",
            identity=identity,
            device=device,
            images=2,
            updates=2,
            actual_image_encoder_calls=2,
            actual_gradient_decoder_calls=2,
            actual_parity_decoder_calls=2,
            model_load_seconds=load_seconds,
            rank=8,
            projections=injections,
            zero_adapter_max_abs_error=parity,
            trainable_parameters=sum(v.numel() for v in parameters.values()),
            frozen_backbone_unchanged=unchanged,
            steps=steps,
            mean_update_seconds=float(np.mean([s["update_seconds"] for s in steps])),
            max_process_peak_rss_bytes=resource.getrusage(
                resource.RUSAGE_SELF
            ).ru_maxrss,
            inference_gt_used=False,
            training_loss_gt_used=True,
            full_training_completed=False,
        )
        atomic_json(path, result)
        return result
    finally:
        data.close()
        predictor.reset_image()
        del predictor, segmenter
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()


def report():
    manifest = verified_manifest()
    identity = digest(manifest)
    devices, pilots = {}, {}
    for device in ("cpu", "mps"):
        for store, name in (
            (devices, f"benchmark_{device}.json"),
            (pilots, f"benchmark_pilot_{device}.json"),
        ):
            p = ROOT / name
            if p.exists():
                value = read(p)
                if value["identity"] != identity:
                    raise ValueError(
                        "Device evidence differs from the frozen benchmark"
                    )
                store[device] = value
    if devices.get("cpu", {}).get("status") != "complete":
        raise ValueError("A complete CPU benchmark is required before selecting MPS")
    comparison = dict(status="mps_not_complete")
    if devices.get("mps", {}).get("status") == "complete":
        overlaps, quality_errors, bit_differences = [], [], 0
        for number in range(1, 21):
            with (
                np.load(
                    ROOT / f"benchmark_cpu_{number:02}.npz", allow_pickle=False
                ) as left,
                np.load(
                    ROOT / f"benchmark_mps_{number:02}.npz", allow_pickle=False
                ) as right,
            ):
                shape = tuple(map(int, left["mask_shape"]))
                if shape != tuple(right["mask_shape"]):
                    raise ValueError("CPU/MPS output mask geometry differs")
                for branch in ("R1", "R2"):
                    a = (
                        np.unpackbits(
                            left[branch + "_mask_bits"], count=int(np.prod(shape))
                        )
                        .reshape(shape)
                        .astype(bool)
                    )
                    b = (
                        np.unpackbits(
                            right[branch + "_mask_bits"], count=int(np.prod(shape))
                        )
                        .reshape(shape)
                        .astype(bool)
                    )
                    intersection = np.count_nonzero(a & b, axis=(1, 2))
                    union = np.count_nonzero(a | b, axis=(1, 2))
                    overlaps.extend(
                        np.where(union, intersection / np.maximum(union, 1), 1).tolist()
                    )
                    bit_differences += int(np.count_nonzero(a != b))
                    quality_errors.append(
                        float(
                            np.max(
                                np.abs(
                                    left[branch + "_quality"]
                                    - right[branch + "_quality"]
                                )
                            )
                        )
                    )
        comparison = dict(
            status="complete",
            minimum_mask_iou=min(overlaps),
            mean_mask_iou=float(np.mean(overlaps)),
            different_mask_pixels=bit_differences,
            maximum_quality_abs_error=max(quality_errors),
            compatible=min(overlaps) >= 0.995 and max(quality_errors) <= 0.001,
        )
    mps_ok = comparison.get("compatible", False)
    sam_device = (
        "mps"
        if mps_ok
        and devices["mps"]["summed_image_seconds"]
        < 0.9 * devices["cpu"]["summed_image_seconds"]
        else "cpu"
    )
    mps_train = pilots.get("mps", {}).get("status") == "complete"
    cpu_train = pilots.get("cpu", {}).get("status") == "complete"
    training_device = (
        "mps"
        if mps_train
        and mps_ok
        and (
            not cpu_train
            or pilots["mps"]["mean_update_seconds"]
            < 0.9 * pilots["cpu"]["mean_update_seconds"]
        )
        else "cpu"
    )
    pilot = pilots.get(training_device, {})
    estimate = None
    if pilot.get("status") == "complete":
        encode_mean = float(np.mean([s["encoder_seconds"] for s in pilot["steps"]]))
        estimate = (
            5 * manifest["training_pairs_estimate"] * pilot["mean_update_seconds"]
            + manifest["training_images_estimate"] * encode_mean
        )
    result = dict(
        status="complete",
        identity=identity,
        sam_device=sam_device,
        selected_device=sam_device,
        selected_sam_device=sam_device,
        lora_device=training_device,
        gradient_device=training_device,
        quality_device="cpu",
        semantic_device="cpu",
        lora_feasible=estimate is not None and estimate <= 8 * 3600,
        estimated_five_epoch_lora_seconds=estimate,
        training_pairs_estimate=manifest["training_pairs_estimate"],
        training_images_estimate=manifest["training_images_estimate"],
        device_comparison=comparison,
        actual_benchmark_images_per_completed_device=20,
        devices=devices,
        gradient_pilots=pilots,
        cuda_used=False,
        source_sha256={str(p): sha256_file(p) for p in (Path(__file__), MODULE)},
        note="Device selection uses measured timings and pixel agreement; no dataset AP claim is made.",
    )
    atomic_json(ROOT / "benchmark_selection.json", result)
    atomic_json(ROOT / "benchmark.json", result)
    print("JOINT_DEVICE_SELECTED", sam_device, "LORA", training_device, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("prepare", "device", "pilot", "report", "run")
    )
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    if args.command == "prepare":
        print("BENCHMARK_PREPARED", len(prepare()["cases"]), flush=True)
    elif args.command == "device":
        device_benchmark(args.device)
    elif args.command == "pilot":
        gradient_pilot(args.device)
    elif args.command == "report":
        report()
    else:
        prepare()
        for command, device in (
            ("device", "cpu"),
            ("device", "mps"),
            ("pilot", "cpu"),
            ("pilot", "mps"),
        ):
            result = subprocess.run(
                [sys.executable, __file__, command, "--device", device]
            )
            if result.returncode:
                path = ROOT / (
                    f"benchmark_{device}.json"
                    if command == "device"
                    else f"benchmark_pilot_{device}.json"
                )
                atomic_json(
                    path,
                    dict(
                        status="failed",
                        identity=digest(verified_manifest()),
                        device=device,
                        returncode=result.returncode,
                        error="See benchmark_run.log for the original exception",
                    ),
                )
                if command == "device" and device == "cpu":
                    raise RuntimeError("CPU benchmark failed")
        report()


if __name__ == "__main__":
    main()
