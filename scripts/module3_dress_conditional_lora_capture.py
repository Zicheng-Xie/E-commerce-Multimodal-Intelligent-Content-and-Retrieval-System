"""Run a resumable image-only capture for the conditional LoRA experiment."""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from module3_grounded_prompt import exclusive
from multimodal_ecommerce import dress_conditional_lora as policy
from multimodal_ecommerce import dress_conditional_lora_capture as capture
from multimodal_ecommerce.dress_admission_study import AdmissionInputs
from multimodal_ecommerce.dress_guard_release import CURRENT_GUARD, load_guard_release
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import digest, file_bundle_identity
from multimodal_ecommerce.segmentation import sha256_file


def frozen(root, split, workers):
    if split != "pilot":
        from module3_dress_conditional_lora import capture_eligible

        if not capture_eligible(root, split):
            raise ValueError("The paired pilot does not qualify for further LoRA capture")
    release, study, _ = load_guard_release()
    if release["selected_candidate"] != "containment":
        raise ValueError("Unexpected Module 3 baseline")
    manifest, result = capture.verified_adapter()
    config = study.base_config
    originals = {r["image_id"]: r for r in study.rows["development"]}
    if split == "pilot":
        chosen = [r for group in ("edge", "ordinary") for r in manifest["cases"][group]]
        if any(len(manifest["cases"][key]) != 16 for key in ("edge", "ordinary")):
            raise ValueError("Expected the original 16/16 evaluation cases")
        rows = [originals[r["image_id"]] for r in chosen]
        if any(r["image_sha256"] != a["image_sha256"] for r, a in zip(rows, chosen, strict=True)):
            raise ValueError("A previously audited image changed")
    else:
        rows = list(originals.values())
    if (len(rows) != capture.CAPTURE_COUNTS[split] or len({r["image_id"] for r in rows}) != len(rows)
            or len({r["image_sha256"] for r in rows}) != len(rows)
            or any(r["split"] != "validation" for r in rows)):
        raise ValueError("Same-box diagnostic requires the official frozen validation cohort")
    files = (
        Path(__file__), Path(capture.__file__), Path(policy.__file__),
        capture.PILOT / "pilot_manifest.json", capture.PILOT / "result.json",
        CURRENT_GUARD, study.manifests["development"],
    )
    protocol = dict(
        split=split, rows=len(rows), workers=workers, batch_size=config["box_batch_size"],
        upstream_identity=study.upstream_id, device="cpu",
        image_identities=digest([(r["image_id"], r["image_sha256"]) for r in rows]),
        evidence={str(f): sha256_file(f) for f in files}, adapter_sha256=result["adapter_sha256"],
        historical_adapter_status=result["status"], encoder_mode="shared_native_hq_only",
        target_scope="all_dress_predictions", pilot_selective_timing=split=="pilot",
        strict_cutoffs=list(policy.PRIMARY_CUTOFFS), loose_cutoffs=list(policy.LOOSE_CUTOFFS),
        logit_offset=capture.LOGIT_OFFSET, annotation_free_inference=True,
    )
    return protocol, rows, study


def _source_inputs(study, split, pending):
    if split == "pilot":
        for row in pending:
            raw, _ = study.prior_raw("development", "v4", row)
            ids = np.flatnonzero(raw["labels"] == 3)
            if not len(ids):
                raise ValueError("A frozen pilot example lost its original dress prediction")
            yield row, raw, raw, ids, ids
    else:
        source = AdmissionInputs(study)
        for row in pending:
            item = source.development(row)
            output = item.legacy
            ids = np.flatnonzero(output["labels"] == 3)
            needed = np.where(output["is_supplement"][ids], output["linked_baseline_indices"][ids], ids)
            yield row, item.raw, output, ids, needed


def worker(root, split, workers, lane):
    protocol, rows, study = frozen(root, split, workers)
    folder = root / "fresh" / split
    if read(folder / "protocol.json") != protocol:
        raise ValueError("Same-box capture protocol changed")
    with exclusive(root / "locks" / split / str(lane)):
        pending = [r for r in rows[lane::workers] if capture.capture_receipt(root, split, r, protocol) is None]
        if not pending:
            return
        for name in ("dino", "sam"):
            if file_bundle_identity(study.base_config[name+"_path"]) != study.upstream["models"][name]:
                raise ValueError("A frozen upstream checkpoint changed: " + name)
        runner = capture.SameBoxCapture(study.base_config)
        try:
            for i, (row, raw, output, ids, needed) in enumerate(_source_inputs(study, split, pending), 1):
                path = Path(row["image_path"])
                if sha256_file(path) != row["image_sha256"]:
                    raise ValueError("A frozen source image changed: " + row["image_id"])
                data, rec = runner.predict(path, raw["boxes"], needed, measure_selective=split=="pilot")
                data.update(indices=ids, source_indices=needed)
                if (not np.array_equal(data["boxes"], output["boxes"][ids])
                        or not np.array_equal(data["native_masks"], output["masks"][ids])
                        or not np.array_equal(data["native_quality"], raw["sam_quality"][needed])):
                    raise ValueError("Original box, HQ mask or native quality parity failed: " + row["image_id"])
                rec.update(original_payload_parity=True)
                capture.commit_capture(root, split, row, protocol, data, rec)
                if i % 10 == 0 or i == len(pending):
                    print("CONDITIONAL_LORA_CAPTURE", split, lane, i, len(pending), flush=True)
        finally:
            runner.close()


def summarize(root, split, workers, *, partial=False):
    protocol, rows, _ = frozen(root, split, workers)
    folder = root / "fresh" / split
    if read(folder / "protocol.json") != protocol:
        raise ValueError("Same-box capture protocol changed")
    records, calls, timings, selected = [], Counter(), Counter(), Counter()
    for row in rows:
        rec = capture.capture_receipt(root, split, row, protocol)
        if rec is None:
            if not partial:
                raise ValueError("Same-box capture is missing: " + row["image_id"])
            continue
        if not rec["original_payload_parity"]:
            raise ValueError("Original same-box parity was not verified")
        records.append(rec)
        calls.update(rec["calls"])
        timings.update(rec["timing"])
        selected.update(rec["selected_counts"])
    parity = {name: sum(not r["subset_parity"].get(name, True) for r in records)
              for name in ("strict", "loose")}
    summary = dict(
        split=split, images=len(records), expected=len(rows), dress_instances=sum(r["instances"] for r in records),
        calls=dict(calls), timing_seconds=dict(timings), selected=dict(selected), subset_parity_mismatched_images=parity,
        receipts_sha256=digest(records), original_payload_parity=True, adapter_training_updates=0,
        inference_gt_used=False, max_rss_bytes=max((r["max_rss_bytes"] for r in records), default=0),
    )
    if not partial:
        atomic_json(folder / "summary.json", summary)
    return summary


def run(root, split, workers):
    protocol, _, _ = frozen(root, split, workers)
    folder = root / "fresh" / split
    logs = root / "worker_logs"
    with exclusive(root / "locks" / split / "coordinator"), ExitStack() as handles:
        folder.mkdir(parents=True, exist_ok=True)
        logs.mkdir(parents=True, exist_ok=True)
        marker = folder / "protocol.json"
        if not marker.exists():
            atomic_json(marker, protocol)
        if read(marker) != protocol:
            raise ValueError("Same-box capture protocol changed")
        processes = []
        try:
            for lane in range(workers):
                handle = handles.enter_context((logs / f"{split}_{lane}.log").open("a", encoding="utf-8"))
                processes.append(subprocess.Popen(
                    [sys.executable, __file__, "worker", "--root", str(root), "--split", split,
                     "--workers", str(workers), "--lane", str(lane)], stdout=handle, stderr=subprocess.STDOUT,
                ))
            while True:
                codes = [p.poll() for p in processes]
                if any(c not in (0, None) for c in codes):
                    raise RuntimeError(f"Same-box capture worker failed: {logs}")
                if all(c == 0 for c in codes):
                    break
                time.sleep(1)
        finally:
            for p in processes:
                if p.poll() is None:
                    p.terminate()
            for p in processes:
                p.wait()
    return summarize(root, split, workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "worker", "summary", "progress"))
    parser.add_argument("--root", type=Path, default=capture.ROOT)
    parser.add_argument("--split", choices=capture.CAPTURE_COUNTS, default="pilot")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lane", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.lane < args.workers:
        parser.error("Invalid worker lane")
    if args.mode == "worker":
        worker(args.root, args.split, args.workers, args.lane)
    else:
        result = run(args.root, args.split, args.workers) if args.mode == "run" else summarize(
            args.root, args.split, args.workers, partial=args.mode=="progress")
        print(json.dumps(result, ensure_ascii=False, indent=2))
