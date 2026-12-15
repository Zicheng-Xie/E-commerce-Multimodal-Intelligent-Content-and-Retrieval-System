"""Restore seed-7's immutable G0 evidence without redoing valid LoRA masks."""

from __future__ import annotations

import fcntl
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from multimodal_ecommerce.joint_storage import StorageGuard, file_hash

ROOT = Path("artifacts/module3_dress_joint_quality_v1")


def align_g0_arrays(current, source):
    """Change only G0 quality; all refined evidence and geometry stay intact."""
    output = {k: v.copy() for k, v in current.items()}
    rows = np.flatnonzero(current["branches"] == "G0")
    lookup = {int(i): j for j, i in enumerate(source["ids"])}
    selected = np.asarray([lookup[int(current["ids"][i])] for i in rows], int)
    for field in ("boxes", "packed_masks"):
        if not np.array_equal(current[field][rows], source[field][selected]):
            raise ValueError("Shared original geometry or supervision differs")
    # A stores original IoUs in FP32; C's independent matching retains FP64.
    # Validate their FP32 equivalence, but keep C's original FP64 labels intact.
    if not np.array_equal(
        current["mask_ious"][rows].astype(np.float32),
        source["mask_ious"][selected].astype(np.float32),
    ):
        raise ValueError("Shared original supervision differs")
    if not np.array_equal(current["hw"], source["hw"]):
        raise ValueError("Image dimensions differ")
    before, after = current["x"][rows], source["x"][selected]
    changed = np.flatnonzero(np.any(before != after, axis=0)).tolist()
    if set(changed) - {2305}:
        raise ValueError(f"Unexpected G0 differences outside quality: {changed}")
    output["x"][rows] = after
    return output, rows, changed


def align_one(path, source, guard):
    marker = path.with_suffix(".json")
    target_receipt = json.loads(marker.read_text())
    source_receipt = json.loads(source.with_suffix(".json").read_text())
    if source_receipt.get("lora_checkpoint") or source_receipt["arm"] != "A":
        raise ValueError("G0 must come from the frozen native A branch")
    for key in ("protocol_id", "catalog_sha256", "device", "image_sha256"):
        if target_receipt[key] != source_receipt[key]:
            raise ValueError(f"G0 identity mismatch: {key}")
    if file_hash(source) != source_receipt["sha256"]:
        raise ValueError("Native source bytes changed")
    audit = guard.root / "seed7_g0_alignment" / (path.stem + ".json")
    old_audit = json.loads(audit.read_text()) if audit.exists() else None
    checksum = file_hash(path)
    if checksum != target_receipt["sha256"]:
        if not old_audit or checksum != old_audit.get("new_sha256"):
            raise ValueError("Seed7 bytes changed outside atomic repair")
    if target_receipt.get("shared_g0_cache_sha256") == source_receipt["sha256"]:
        return dict(state="already_shared", changed_columns=[])
    with np.load(path, allow_pickle=False) as a:
        current = {k: a[k].copy() for k in a.files}
    with np.load(source, allow_pickle=False) as a:
        native = {k: a[k].copy() for k in a.files}
    fixed, rows, changed = align_g0_arrays(current, native)
    if old_audit:
        prior = old_audit
        if checksum not in (prior["old_sha256"], prior.get("new_sha256")):
            raise ValueError("Seed7 repair differs from its journal")
    else:
        prior = dict(
            state="prepared",
            old_sha256=checksum,
            old_receipt=target_receipt,
            native_sha256=source_receipt["sha256"],
            changed_columns=changed,
            g0_rows=len(rows),
            unchanged_refined_masks=True,
            actual_new_model_calls=0,
        )
        guard.atomic_npz(
            audit.with_suffix(".old_g0.npz"),
            ids=current["ids"][rows],
            x=current["x"][rows],
        )
        guard.atomic_json(audit, prior)
    replacement = path.with_suffix(".aligned.npz")
    guard.atomic_npz(replacement, **fixed)
    new_sha = file_hash(replacement)
    prior.update(state="prepared", new_sha256=new_sha)
    guard.atomic_json(audit, prior)
    # Atomically replace bytes after the recovery journal knows the new hash.
    with guard.locked():
        guard.check()
        replacement.replace(path)
    receipt = dict(
        target_receipt,
        sha256=new_sha,
        shared_g0_cache_sha256=source_receipt["sha256"],
        g0_alignment_audit=str(audit),
    )
    guard.atomic_json(marker, receipt)
    prior["state"] = "committed"
    guard.atomic_json(audit, prior)
    return prior


def rebalance_budget(root, guard):
    """Move unused training allocation; retain all charges and the 24h total."""
    journal = guard.root / "phase_allocation_for_full_regression.json"
    path = root / "local_budget.json"
    with (root / "local_budget.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        before = json.loads(path.read_text())
        if journal.exists():
            receipt = json.loads(journal.read_text())
            if before["phase_limits_seconds"] == receipt["before"]:
                guard.atomic_json(
                    path, dict(before, phase_limits_seconds=receipt["after"])
                )
            elif before["phase_limits_seconds"] != receipt["after"]:
                raise ValueError(
                    "Phase allocation changed outside its recovery journal"
                )
            receipt["state"] = "committed"
            guard.atomic_json(journal, receipt)
            return receipt
        limits = dict(before["phase_limits_seconds"])
        # Both adapters have finished; no further LoRA training is needed.
        limits["features"] += 3600
        limits["regression"] += 7200
        limits["training"] -= 10800
        spent = {}
        for value in before["attempts"].values():
            spent[value["phase"]] = spent.get(value["phase"], 0) + value["seconds"]
        if sum(limits.values()) != before["limit_seconds"] or any(
            limits[k] < v for k, v in spent.items()
        ):
            raise ValueError("Cannot move spent time or exceed total local budget")
        receipt = dict(
            state="prepared",
            updated_utc=datetime.now(timezone.utc).isoformat(),
            reason="Both LoRA trainings complete; reserve time for complete image regressions",
            total_limit_unchanged=before["limit_seconds"],
            before=before["phase_limits_seconds"],
            after=limits,
            previous_charges_retained=True,
        )
        guard.atomic_json(journal.with_suffix(".before.json"), before)
        guard.atomic_json(journal, receipt)
        guard.atomic_json(path, dict(before, phase_limits_seconds=limits))
        receipt["state"] = "committed"
        guard.atomic_json(journal, receipt)
        return receipt


def main():
    from module3_grounded_prompt import exclusive
    from module3_joint_storage_recover import preserve_ab

    guard = StorageGuard(ROOT / "storage_recovery")
    with exclusive(ROOT):
        preserve_ab(guard)
        outcomes = []
        for role in ("train", "calibration", "development"):
            for path in sorted((ROOT / "seed7/features/C" / role).glob("*.npz")):
                outcomes.append(
                    align_one(path, ROOT / "features/A" / role / path.name, guard)
                )
        link = ROOT / "seed7/features/A"
        source = (ROOT / "features/A").resolve()
        if link.exists() or link.is_symlink():
            if link.resolve() != source:
                raise ValueError("An unrelated A feature cache already exists")
        else:
            link.symlink_to(source, target_is_directory=True)
        rebalance_budget(ROOT, guard)
        preserve_ab(guard)
        summary = dict(
            images=len(outcomes),
            repaired=sum(o["state"] == "committed" for o in outcomes),
            source=str(source),
            read_only_shared_source=True,
            refined_masks_unchanged=True,
            both_lora_checkpoints_unchanged=True,
            free_bytes=guard.free(),
            reserve_bytes=guard.reserve,
            ab_hashes_unchanged=True,
        )
        guard.atomic_json(guard.root / "seed7_g0_alignment_summary.json", summary)
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
