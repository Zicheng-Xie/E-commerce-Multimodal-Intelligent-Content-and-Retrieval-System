"""Storage-only recovery of C; immutable A/B results and original science protocol."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
from pathlib import Path
import time

import numpy as np

import module3_dress_joint_quality as original
from module3_joint_protocol import (
    BudgetLedger,
    validate_protocol,
    choose_candidate,
    selection_checks,
    regression_acceptance,
)
from module3_grounded_prompt import exclusive
from module3_semantic_v3_data import Data
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_segmentation import (
    digest,
    mapped_row,
    gt_arrays,
    load_prediction,
)
from multimodal_ecommerce.segmentation import polygon_mask
from multimodal_ecommerce.joint_storage import (
    StorageGuard,
    StorageReserveError,
    compact_cache,
    cache_metadata,
    migrate_file,
    file_hash,
    TensorLRU,
    LazyEncoder,
    LazySample,
)

ROOT = original.ROOT
RECOVERY = ROOT / "storage_recovery"


def protected_files():
    files = []
    for arm in ("A", "B"):
        files += list((ROOT / "features" / arm).rglob("*.json")) + list(
            (ROOT / "features" / arm).rglob("*.npz")
        )
        files += list((ROOT / "models").glob(arm + "_*"))
        files += list((ROOT / "evaluation").glob(arm + "_*"))
        files += list(ROOT.glob(arm + "_*"))
    return sorted({p for p in files if p.is_file()})


def preserve_ab(guard):
    p = RECOVERY / "ab_preservation.json"
    if p.exists():
        saved = read(p)
        if any(
            not Path(f).is_file() or file_hash(f) != h
            for f, h in saved["files"].items()
        ):
            raise ValueError("An A/B result changed during recovery")
        if saved["default_marker_sha256"] != file_hash(
            original.CONFIG.parent / "module3_selected_semantic_tiers.json"
        ):
            raise ValueError("The adopted default changed during C recovery")
        return saved
    saved = dict(
        files={str(p): file_hash(p) for p in protected_files()},
        default_marker_sha256=file_hash(
            original.CONFIG.parent / "module3_selected_semantic_tiers.json"
        ),
    )
    guard.atomic_json(p, saved)
    return saved


def install_guard(guard):
    """Replace I/O functions in this process only; frozen source files stay intact."""
    import module3_joint_data
    import module3_joint_evaluation
    import module3_joint_protocol
    import multimodal_ecommerce.dress_joint_quality as quality
    import multimodal_ecommerce.dress_joint_refinement as refinement

    for module in (
        original,
        module3_joint_data,
        module3_joint_evaluation,
        module3_joint_protocol,
    ):
        if hasattr(module, "atomic_json"):
            module.atomic_json = guard.atomic_json
    module3_joint_data.atomic_npz = guard.atomic_npz
    quality._atomic_torch = guard.atomic_torch
    quality._atomic_json = guard.atomic_json
    refinement._atomic_torch = guard.atomic_torch


def equality_proof(guard):
    """Two real training images: full versus retained-layer logits and gradients."""
    import torch
    from multimodal_ecommerce.grounded_scoring import NativeSegmenter
    from multimodal_ecommerce.dress_joint_refinement import (
        attach_lora,
        decode_train,
        segmentation_loss,
    )

    proof = RECOVERY / "real_equivalence.json"
    if proof.exists():
        return read(proof)
    data = Data()
    rows = {r["image_id"]: r for r in data.rows("train")}
    records = {r["image_id"]: r for r in data.records("train")}
    engine = NativeSegmenter(read("configs/module3_grounded_v1.json"))
    torch.manual_seed(42)
    attach_lora(engine.sam, 8)
    parameters = {k: v for k, v in engine.sam.named_parameters() if v.requires_grad}
    results = []
    try:
        for p in sorted((ROOT / "lora_embeddings").glob("train_*.pt"))[:2]:
            saved = torch.load(p, map_location="cpu", weights_only=False)
            full = saved["cache"]
            small = compact_cache(full)
            image_id = p.stem.replace("train_", "train/", 1)
            record = records[image_id]
            row = rows[image_id]
            overlaps = np.asarray(record["mask_ious"], float).reshape(
                record["native_count"], len(record["gt_labels"])
            )
            target = int(np.flatnonzero(np.asarray(record["gt_labels"]) == 3)[0])
            source = int(overlaps[:, target].argmax())
            pred = load_prediction(record["prediction_path"])
            _, masks, _ = gt_arrays(mapped_row(row))
            snapshots = []
            losses = []
            logits = []
            for cache in (full, small):
                engine.sam.zero_grad(set_to_none=True)
                raw = decode_train(
                    engine.sam_predictor, cache, pred["boxes"][source : source + 1]
                )
                loss = segmentation_loss(raw, masks[target])
                loss.backward()
                snapshots.append(
                    {k: v.grad.detach().clone() for k, v in parameters.items()}
                )
                losses.append(float(loss.detach()))
                logits.append(raw.detach().clone())
            gradients = all(
                torch.equal(snapshots[0][k], snapshots[1][k]) for k in parameters
            )
            result = dict(
                image_id=image_id,
                logits_exact=torch.equal(*logits),
                gradient_exact=gradients,
                loss_exact=losses[0] == losses[1],
                full_layers=len(full["intermediate"]),
                compact_layers=1,
            )
            if not all(
                result[k] for k in ("logits_exact", "gradient_exact", "loss_exact")
            ):
                raise ValueError("Lossless recovery numerical equivalence failed")
            results.append(result)
        value = dict(
            status="passed",
            images=results,
            optimizer_updates=0,
            full_training_completed=False,
        )
        guard.atomic_json(proof, value)
        return value
    finally:
        data.close()
        engine = None
        gc.collect()


def compact_existing(guard, protocol_id):

    data = Data()
    rows = {r["image_id"]: r for r in data.rows("train")}
    weight_sha = file_hash(".cache/module3_grounded/hqsam_native/sam_hq_vit_b.pth")
    entries = []
    start = time.perf_counter()
    try:
        paths = [
            p
            for p in sorted((ROOT / "lora_embeddings").glob("train_*.pt"))
            if p.name.count(".") == 1
        ]
        for number, p in enumerate(paths, 1):
            image_id = p.stem.replace("train_", "train/", 1)
            row = rows[image_id]
            expected = dict(
                protocol_id=protocol_id,
                image_sha256=row["image_sha256"],
                sam_weight_sha256=weight_sha,
            )
            entries.append(migrate_file(p, guard, RECOVERY / "cache_audit", expected))
            if number % 40 == 0:
                guard.atomic_json(
                    RECOVERY / "progress.json",
                    dict(
                        stage="compact",
                        completed=number,
                        total=len(paths),
                        free_bytes=guard.free(),
                    ),
                )
                print(
                    "COMPACT",
                    number,
                    "/",
                    len(paths),
                    "free_GB",
                    round(guard.free() / 1e9, 2),
                    flush=True,
                )
        # The failed writer never committed this owned temporary as an input.
        tmp = ROOT / "lora_embeddings/train_134403.tmp"
        if tmp.exists() and not tmp.is_symlink():
            guard.atomic_json(
                RECOVERY / "discarded_failed_temporary.json",
                dict(
                    path=str(tmp),
                    bytes=tmp.stat().st_size,
                    sha256=file_hash(tmp),
                    reason="uncommitted failed torch.save; no caller reads .tmp",
                ),
            )
            tmp.unlink()
        summary = dict(
            status="complete",
            files=len(entries),
            old_bytes=sum(e["old_bytes"] for e in entries),
            new_bytes=sum(e["new_bytes"] for e in entries),
            free_bytes=guard.free(),
            seconds=time.perf_counter() - start,
            retained_dtype="float32",
            retained_intermediate_layers=1,
            reserve_bytes=guard.reserve,
        )
        guard.atomic_json(RECOVERY / "compaction.json", summary)
        return summary
    finally:
        data.close()
        gc.collect()


def build_stream(config, protocol_id, guard, ledger, device):
    from PIL import Image
    from multimodal_ecommerce.dress_joint_refinement import cache_image

    data = Data()
    models = original.JointCapture(config, device)
    cache_root = ROOT / "lora_embeddings"
    cache_root.mkdir(exist_ok=True)
    rows = {r["image_id"]: r for r in data.rows("train")}
    samples = []
    registry = {}
    lru = TensorLRU(2)
    try:
        original.status("prepare_streaming_lora_samples", device=device)
        predictor = None
        weight_sha = file_hash(Path(models.base["sam_path"]) / "sam_hq_vit_b.pth")
        with original.measured(ledger, "features", device, "streaming-lora-samples"):
            for record in data.records("train"):
                gt_labels = np.asarray(record["gt_labels"])
                n = record["native_count"]
                overlaps = np.asarray(record["mask_ious"], float).reshape(
                    n, len(gt_labels)
                )
                chosen = []
                for target in np.flatnonzero(gt_labels == 3):
                    source = int(overlaps[:, target].argmax()) if n else None
                    if source is not None and overlaps[source, target] >= 0.1:
                        chosen.append((source, int(target)))
                if not chosen:
                    continue
                row = rows[record["image_id"]]
                path = cache_root / (record["image_id"].replace("/", "_") + ".pt")
                identity = dict(
                    protocol_id=protocol_id,
                    image_sha256=row["image_sha256"],
                    sam_weight_sha256=weight_sha,
                )
                audit = RECOVERY / "cache_audit" / (path.stem + ".json")
                if path.exists():
                    if not audit.exists():
                        raise ValueError(
                            "Existing cache lacks verified migration metadata"
                        )
                    entry = read(audit)
                    if (
                        file_hash(path) != entry["new_sha256"]
                        or entry["identity"] != identity
                    ):
                        raise ValueError("Compact cache changed")
                    metadata = entry["metadata"]
                    checksum = entry["new_sha256"]
                else:
                    guard.check(17 * 1024**2)
                    if predictor is None:
                        predictor = models.native()
                    with Image.open(row["image_path"]) as im:
                        im_arr = np.asarray(im.convert("RGB"))
                    cache = compact_cache(cache_image(predictor, im_arr))
                    guard.atomic_torch(
                        path,
                        dict(
                            identity=identity,
                            cache=cache,
                            storage_format="hq_first_intermediate_fp32_v1",
                        ),
                    )
                    metadata = cache_metadata(cache)
                    checksum = file_hash(path)
                    entry = dict(
                        state="committed",
                        old_sha256=None,
                        new_sha256=checksum,
                        identity=identity,
                        metadata=metadata,
                        path=str(path),
                        old_bytes=0,
                        new_bytes=path.stat().st_size,
                    )
                    guard.atomic_json(audit, entry)
                    del cache, im_arr
                registry[record["image_id"]] = entry
                lazy = LazyEncoder(path, checksum, metadata, lru)
                # Only small original predicted boxes are retained, not full masks.
                pred = load_prediction(record["prediction_path"])
                mapped = mapped_row(row)
                for source, target in chosen:

                    def target_loader(mapped=mapped, target=target):
                        return np.asarray(
                            polygon_mask(
                                (mapped["width"], mapped["height"]),
                                mapped["objects"][target]["polygons"],
                            ),
                            bool,
                        )

                    samples.append(
                        LazySample(
                            dict(
                                split="train",
                                sample_id=f"{record['image_id']}#{source}:{target}",
                                encoder_cache=lazy,
                                boxes=pred["boxes"][source : source + 1].copy(),
                                cache_sha256=checksum,
                            ),
                            target_loader,
                        )
                    )
                del pred
                if len(registry) <= 5:
                    # Check the original sample construction, not just dimensions.
                    _, _, old_current, *_ = data.load("train", row)
                    _, old_targets, _ = gt_arrays(mapped)
                    image_samples = samples[-len(chosen) :]
                    for sample, (source, target) in zip(image_samples, chosen):
                        if not np.array_equal(
                            sample["boxes"], old_current["boxes"][source : source + 1]
                        ):
                            raise ValueError(
                                "Streaming changed original training boxes"
                            )
                        if not np.array_equal(sample["target"], old_targets[target]):
                            raise ValueError(
                                "Streaming changed original training targets"
                            )
                    del old_current, old_targets
                if len(registry) % 40 == 0:
                    guard.atomic_json(
                        RECOVERY / "progress.json",
                        dict(
                            stage="prepare_stream",
                            images=len(registry),
                            samples=len(samples),
                            free_bytes=guard.free(),
                        ),
                    )
            if not samples:
                raise ValueError("No real training samples")
            original.freeze_json(
                ROOT / "lora_samples.json",
                dict(
                    images=len(registry),
                    samples=len(samples),
                    ids=[s["sample_id"] for s in samples],
                    protocol_id=protocol_id,
                ),
            )
            guard.atomic_json(
                RECOVERY / "stream_manifest.json",
                dict(
                    images=len(registry),
                    samples=len(samples),
                    max_resident_cache_images=2,
                    registry=registry,
                    targets_loaded_on_demand=True,
                ),
            )
            guard.atomic_json(
                RECOVERY / "sample_equivalence.json",
                dict(
                    images=5,
                    original_boxes_exact=True,
                    original_targets_exact=True,
                    sample_ids_unchanged=True,
                    protocol_id=protocol_id,
                ),
            )
        return samples, lru
    finally:
        models.close()
        data.close()


def stream_train(config, protocol_id, ledger, device, seed, guard):
    from multimodal_ecommerce.dress_joint_refinement import train_lora

    samples, lru = build_stream(config, protocol_id, guard, ledger, device)
    models = original.JointCapture(config, device)
    try:
        guard.check(16 * 1024**2)
        cfg = {
            k: v
            for k, v in config["lora"].items()
            if k not in ("seeds", "gradient_accumulation")
        }
        cfg.update(
            seed=seed,
            grad_accum=config["lora"]["gradient_accumulation"],
            max_seconds=None,
        )

        class Budget:
            def remaining_seconds(self):
                return ledger.remaining_seconds("training")

            def consume(self, seconds, stage="lora_training"):
                guard.check(4 * 1024**2)
                ledger.charge(
                    "training",
                    seconds,
                    device,
                    stage + "-" + __import__("uuid").uuid4().hex,
                )

        folder = ROOT / "models" / f"lora_{seed}"
        original.status(
            "train_lora", seed=seed, samples=len(samples), streaming=True, device=device
        )
        result = train_lora(
            models.native(),
            samples,
            folder,
            cfg,
            dict(
                protocol_id=protocol_id,
                samples_sha256=digest(read(ROOT / "lora_samples.json")),
            ),
            resume=(folder / "last.pt").exists(),
            budget=Budget(),
        )
        guard.atomic_json(
            RECOVERY / f"lora_{seed}_memory.json",
            dict(
                maximum_resident_cache_images=lru.maximum_resident,
                samples=len(samples),
                status=result["status"],
                free_bytes=guard.free(),
            ),
        )
        if result["status"] not in ("complete", "update_limit_reached"):
            raise RuntimeError("Local training budget stop")
        return folder / "last.pt"
    finally:
        models.close()
        gc.collect()


def regression_policy(protocol, protocol_id, candidate, threshold):
    """An explicit user instruction may remove only the metric-based run gate."""
    path = RECOVERY / "regression_policy.json"
    if not path.exists():
        return None
    value = read(path)
    expected = dict(
        schema_version=1,
        required=True,
        authority="explicit_user_instruction",
        original_protocol_sha256=digest(protocol),
        execution_id=protocol_id,
        candidate=candidate,
        seed=42,
        threshold=threshold,
        selection_sha256=file_hash(ROOT / "development_selection.json"),
        quality_checkpoint_sha256=file_hash(ROOT / "models" / f"{candidate}_42.pt"),
        lora_checkpoint_sha256=(
            file_hash(ROOT / "models/lora_42/last.pt") if candidate == "C" else None
        ),
        regression_roles={"formal": 5000, "confirmation": 1000},
        automatic_adoption=False,
        reserve_bytes=25_000_000_000,
    )
    if any(value.get(k) != v for k, v in expected.items()):
        raise ValueError("Required regression policy differs from frozen candidate")
    return value


def verify_repeat(
    config,
    protocol,
    protocol_id,
    ledger,
    candidate,
    checkpoint,
    feature_root,
    threshold,
    guard,
):
    """Always finish both repeat evaluations; never relabel a failed repeat."""
    original.status("verify_seed_repeat", arm=candidate, seed=7)
    roles = {}
    with original.measured(ledger, "develop", "cpu", f"verify-{candidate}-7"):
        for role in ("calibration", "development"):
            output = original.evaluate(
                feature_root,
                config,
                protocol_id,
                role,
                candidate,
                checkpoint,
                [threshold],
                7,
            )
            result = output["results"][str(threshold)]
            roles[role] = selection_checks(
                result, protocol["historical_envelopes"][role]
            )
    passed = all(result["eligible"] for result in roles.values())
    receipt = dict(
        seed=7,
        candidate=candidate,
        fixed_seed42_threshold=threshold,
        roles=roles,
        passed=passed,
        complete=True,
        default_changed=False,
    )
    guard.atomic_json(ROOT / "seed_repeat_verification.json", receipt)
    guard.atomic_json(
        ROOT / f"{candidate}_7_threshold.json",
        dict(
            threshold=threshold if roles["calibration"]["eligible"] else None,
            fixed_seed42_threshold=threshold,
            checks=roles["calibration"],
        ),
    )
    return receipt


def remaining_pipeline(protocol, config, guard):
    ex, protocol_id = original.execution(protocol)
    ledger = BudgetLedger(ROOT, config["local_budget_hours"])
    # A/B are read from complete immutable results, never recaptured or retrained.
    calibration = {}
    development = {}
    choices = {}
    unavailable = {}
    for arm in ("A", "B"):
        choice = read(ROOT / f"{arm}_42_threshold.json")
        choices[arm] = choice
        if choice["threshold"] is None:
            unavailable[arm] = "No frozen calibration threshold passed"
            continue
        key = str(choice["threshold"])
        calibration[arm] = read(ROOT / "evaluation" / f"{arm}_calibration_42.json")[
            "results"
        ][key]
        development[arm] = read(ROOT / "evaluation" / f"{arm}_development_42.json")[
            "results"
        ][key]
    lora = stream_train(config, protocol_id, ledger, ex["lora_device"], 42, guard)
    for role in ("train", "calibration", "development"):
        original.capture_role(
            config, protocol_id, ledger, role, "C", ex["sam_device"], lora
        )
        original.report()
        preserve_ab(guard)
    checkpoint = original.quality_model(config, protocol_id, ledger, "C", 42)
    cal, dev, choice = original.develop(
        config, protocol, protocol_id, ledger, "C", checkpoint
    )
    choices["C"] = choice
    if cal is not None:
        calibration["C"] = cal
        development["C"] = dev
    else:
        unavailable["C"] = "No frozen calibration threshold passed"
    selection = choose_candidate(
        development,
        calibration,
        protocol["historical_envelopes"],
        unavailable_arms=unavailable,
    )
    guard.atomic_json(ROOT / "development_selection.json", selection)
    candidate = selection["selected"]
    if candidate is None:
        original.status("no_development_candidate_passed", status="complete")
        original.report()
        return
    threshold = choices[candidate]["threshold"]
    policy = regression_policy(protocol, protocol_id, candidate, threshold)
    repeat_root = ROOT
    if candidate == "C":
        repeat_lora = stream_train(
            config, protocol_id, ledger, ex["lora_device"], 7, guard
        )
        repeat_root = ROOT / "seed7"
        for role in ("train", "calibration", "development"):
            original.capture_role(
                config,
                protocol_id,
                ledger,
                role,
                "C",
                ex["sam_device"],
                repeat_lora,
                feature_root=repeat_root,
            )
    repeated = original.quality_model(
        config, protocol_id, ledger, candidate, 7, feature_root=repeat_root
    )
    repeat = verify_repeat(
        config,
        protocol,
        protocol_id,
        ledger,
        candidate,
        repeated,
        repeat_root,
        threshold,
        guard,
    )
    if not repeat["passed"] and policy is None:
        original.status("seed_repeat_failed", status="complete")
        original.report()
        return
    guard.atomic_json(
        ROOT / "regression_execution_decision.json",
        dict(
            candidate=candidate,
            threshold=threshold,
            seed=42,
            repeat_passed=repeat["passed"],
            required_by_user=policy is not None,
            policy_sha256=(
                file_hash(RECOVERY / "regression_policy.json") if policy else None
            ),
            run_roles=["formal", "confirmation"],
            automatic_adoption=False,
            default_changed=False,
        ),
    )
    # Reuse the original, fully specified freeze and regression behavior.
    frozen = dict(
        candidate=candidate,
        threshold=threshold,
        seed=42,
        protocol_id=protocol_id,
        selection_sha256=file_hash(ROOT / "development_selection.json"),
        checkpoint=str(ROOT / "models" / f"{candidate}_42.pt"),
        checkpoint_sha256=file_hash(ROOT / "models" / f"{candidate}_42.pt"),
        lora_checkpoint=str(lora) if candidate == "C" else None,
        lora_checkpoint_sha256=file_hash(lora) if candidate == "C" else None,
        automatic_adoption=False,
    )
    original.freeze_json(ROOT / "frozen_candidate.json", frozen)
    results = {}
    for role in ("formal", "confirmation"):
        original.capture_role(
            config,
            protocol_id,
            ledger,
            role,
            candidate,
            ex["sam_device"],
            frozen["lora_checkpoint"],
        )
        guard.check(512 * 1024**2)
        with original.measured(ledger, "regression", "cpu", f"eval-{candidate}-{role}"):
            value = original.evaluate(
                ROOT,
                config,
                protocol_id,
                role,
                candidate,
                frozen["checkpoint"],
                [threshold],
            )
        results[role] = dict(
            value["results"][str(threshold)], selected_candidate=candidate
        )
        original.report()
        preserve_ab(guard)
    verdict = regression_acceptance(results, protocol["historical_envelopes"])
    verdict.update(
        seed_repeat_passed=repeat["passed"],
        user_required_regression=policy is not None,
        overall_upgrade_eligible=verdict["passed"] and repeat["passed"],
        automatic_adoption=False,
    )
    guard.atomic_json(ROOT / "regression_acceptance.json", verdict)
    original.status(
        "complete", status="complete", passed=verdict["passed"], default_changed=False
    )
    original.report()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("proof", "compact", "run"))
    args = parser.parse_args()
    guard = StorageGuard(RECOVERY)
    with exclusive(ROOT):
        protocol = validate_protocol(ROOT, original.CONFIG)
        ex, protocol_id = original.execution(protocol)
        preserve_ab(guard)
        guard.atomic_json(
            RECOVERY / "recovery_protocol.json",
            dict(
                original_protocol_sha256=digest(protocol),
                execution_id=protocol_id,
                reserve_bytes=guard.reserve,
                lru_images=2,
                retained_dtype="float32",
                source_sha256={
                    str(p): file_hash(p)
                    for p in (
                        Path(__file__),
                        Path("src/multimodal_ecommerce/joint_storage.py"),
                    )
                },
                training_data_model_and_selection_unchanged=True,
                regression_policy_sha256=(
                    file_hash(RECOVERY / "regression_policy.json")
                    if (RECOVERY / "regression_policy.json").exists()
                    else None
                ),
            ),
        )
        equality_proof(guard)
        if args.command == "proof":
            return
        compact_existing(guard, protocol_id)
        preserve_ab(guard)
        if args.command == "compact":
            return
        install_guard(guard)
        try:
            remaining_pipeline(protocol, protocol["config"], guard)
            preserve_ab(guard)
            guard.atomic_json(
                RECOVERY / "completion.json",
                dict(
                    status="complete",
                    free_bytes=guard.free(),
                    minimum_observed_free_bytes=guard.minimum_observed_free,
                    reserve_bytes=guard.reserve,
                    ab_hashes_unchanged=True,
                    default_changed=False,
                ),
            )
        except Exception as error:
            value = dict(
                stage="pending_error",
                status="pending",
                error_type=type(error).__name__,
                error=str(error),
                free_bytes=guard.free(),
                reserve_bytes=guard.reserve,
                updated_utc=datetime.now(timezone.utc).isoformat(),
            )
            try:
                guard.atomic_json(ROOT / "progress.json", value)
            except StorageReserveError:
                print("STORAGE_PAUSE", value, flush=True)
            raise


if __name__ == "__main__":
    main()
