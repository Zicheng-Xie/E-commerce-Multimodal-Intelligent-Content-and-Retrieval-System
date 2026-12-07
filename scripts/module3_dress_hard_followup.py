"""Run the authorized held-out diagnostic with a single frozen verifier."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time

import torch

from module3_dress_hard_capture import inputs, receipt
from module3_dress_hard_data import COUNTS, ROOT
from module3_dress_hard_verifier import collect, errors, outcomes, scores, study_protocol, validate_decision
from module3_grounded_prompt import exclusive
from multimodal_ecommerce.dress_hard_verifier import evaluate
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_visual_verifier import Verifier
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.module3_conditional_release import load_conditional_release
from multimodal_ecommerce.segmentation import sha256_file


ARM = "weighted_hard_append"


def freeze(root, identity):
    decision = validate_decision(root)
    arm = read(root / "development_evaluation.json")["arms"][ARM]
    selected = read(root / "thresholds.json")[ARM]["chosen"]["policy"]
    checkpoint = f"models/{arm['head']}.npz"
    if decision["winner"] is not None or arm["policy"] != selected:
        raise ValueError("This diagnostic requires the original no-winner decision and its frozen policy")
    frozen = dict(arm=ARM, rule=dict(head=arm["head"], policy=selected), checkpoint=checkpoint,
                  checkpoint_sha256=sha256_file(root / checkpoint), original_decision_sha256=sha256_file(root / "decision.json"),
                  script_sha256=sha256_file(Path(__file__)), capture_identity=identity,
                  purpose="user-authorized diagnostic comparison after failed development gate")
    path = root / "followup_protocol.json"
    if path.exists():
        if read(path) != frozen:
            raise ValueError("Follow-up protocol changed")
    else:
        atomic_json(path, frozen)
    return frozen


def capture_confirmation(root, study, identity, workers):
    """Reuse capture workers to perform fresh inference under separate follow-up authorization."""
    role = "confirmation"
    output = root / f"{role}.json"
    if output.exists():
        return
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    capture = Path(__file__).with_name("module3_dress_hard_capture.py")

    def run_shard(shard):
        command = [sys.executable, str(capture), "worker", role, "--root", str(root),
                   "--workers", str(workers), "--shard", str(shard)]
        with (logs / f"{role}_{shard}.log").open("a") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)

    clock = time.perf_counter()
    with exclusive(root / "locks" / role / "coordinator"), ThreadPoolExecutor(workers) as pool:
        list(pool.map(run_shard, range(workers)))
        records = [receipt(root, role, row, identity) for row in inputs(study, root, role)]
        if len(records) != COUNTS[role] or any(r is None or r["reused"] or r["calls"]["dino"] != 1 for r in records):
            raise ValueError("Incomplete fresh independent confirmation")
        calls = Counter()
        for record in records:
            calls.update(record["calls"])
        atomic_json(output, dict(role=role, images=len(records), workers=workers,
                    run_wall_seconds=time.perf_counter()-clock, calls=dict(calls), fresh_images=len(records),
                    summed_image_seconds=sum(r["seconds"] for r in records), exact=None,
                    max_worker_rss=max(r["max_rss"] for r in records), receipts_sha256=digest(records)))


def compare(root, role, study, identity, protocol):
    if sha256_file(root / protocol["checkpoint"]) != protocol["checkpoint_sha256"]:
        raise ValueError("Frozen verifier checkpoint changed")
    rule = protocol["rule"]
    model = Verifier.load(root / protocol["checkpoint"])
    items, boxes = collect(root, role, identity, study.config)
    selected = outcomes(items, scores(model, items, rule["head"]), rule["policy"])
    baseline = [(list(zip(item.old_links, item.old_scores, strict=True)), {}) for item in items]
    result = dict(evaluate(items, selected, metrics=True),
                  baseline_recovery=evaluate(items, baseline, metrics=False),
                  baseline_errors=errors(items, boxes, baseline), candidate_errors=errors(items, boxes, selected),
                  images=len(items), arm=protocol["arm"], rule=rule,
                  followup_protocol_sha256=sha256_file(root / "followup_protocol.json"),
                  capture_sha256=sha256_file(root / f"{role}.json"))
    atomic_json(root / f"followup_{role}_evaluation.json", result)
    print(role, result["delta_pp"], result["precision"], result["checks"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("freeze", "formal", "confirmation"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    torch.set_num_threads(2)
    _, study, _ = load_conditional_release()
    identity = study_protocol(args.root, study)
    protocol = freeze(args.root, identity)
    if args.role == "confirmation":
        capture_confirmation(args.root, study, identity, args.workers)
    if args.role != "freeze":
        compare(args.root, args.role, study, identity, protocol)


if __name__ == "__main__":
    main()
