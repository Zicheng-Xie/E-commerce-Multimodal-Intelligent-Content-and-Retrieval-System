"""Fresh, same-image v4/dual/candidate comparison on sealed validation splits."""

from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import subprocess
import sys
import time

from multimodal_ecommerce.dress_guard_decision import guard_gate, ranked_candidates
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_protected_dual_runtime import _verify_dual_calls
from multimodal_ecommerce.dress_protected_output import assert_protected_output
from multimodal_ecommerce.dress_protected_runtime import _calls_expected
from multimodal_ecommerce.dress_protected_study import summarize_records
from multimodal_ecommerce.grounded_segmentation import (
    digest, gt_arrays, load_prediction, mapped_row, save_prediction, verify_input,
)
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file


FRESH_COUNTS = {"formal": 5000, "confirmation": 1000}
ARMS = ("v4", "dual", "candidate")
OUTPUTS = ("metrics", "summary", "gates", "additions", "run_receipt")


def _verified_selection(study, root, selection):
    path = root / "decision.json"
    if not path.is_file() or read(path) != selection:
        raise ValueError("Fresh evaluation requires the frozen development decision")
    if selection["identity"] != study.freeze():
        raise ValueError("Frozen study identity changed")
    for file, expected in selection["evidence"].items():
        if sha256_file(Path(file)) != expected:
            raise ValueError("Development evidence changed: " + file)
    gates_path = root / "evaluation" / "development" / "gates.json"
    bound = {Path(file).resolve() for file in selection["evidence"]}
    if gates_path.resolve() not in bound:
        raise ValueError("Decision is missing its bound development gates")
    ranked = ranked_candidates(read(gates_path))
    if not ranked or selection["winner"] != ranked[0] or not selection["selected"]:
        raise ValueError("No eligible development winner")
    if any(selection.get(key, False) for key in ("test_used", "confirmation_used")):
        raise ValueError("Development selection cannot use isolated validation data")
    return sha256_file(path)


def _reference_metrics(study):
    previous = study.reference.root / "evaluation" / "formal"
    path = previous / "metrics.json"
    sealed = read(previous / "seal.json")
    if sealed["images"] != FRESH_COUNTS["formal"]:
        raise ValueError("Historical dual baseline count differs")
    hashes = {Path(file).resolve(): value for file, value in sealed["files"].items()}
    identity = sha256_file(path)
    if hashes.get(path.resolve()) != identity:
        raise ValueError("Historical dual metrics changed")
    return path, identity


def _stage(study, root, selection, split, *, prepare):
    if split not in FRESH_COUNTS:
        raise ValueError("Only the formal and reserved validation splits are eligible")
    rows = study.rows[split]
    if (len(rows) != FRESH_COUNTS[split]
            or len({row["image_id"] for row in rows}) != len(rows)
            or any(row["split"] != "validation" for row in rows)):
        raise ValueError("The fresh split does not match its frozen validation role")
    decision_sha = _verified_selection(study, root, selection)
    path = root / "stage_protocols" / f"{split}.json"
    reference_path, reference_sha = _reference_metrics(study)
    formal_sha = None
    if split == "confirmation":
        formal, identity = _stage(study, root, selection, "formal", prepare=False)
        gate = _finalized(study, root, formal, identity)
        if gate is None or not gate["passed"]:
            raise ValueError("Reserved confirmation requires a complete passing formal run")
        formal_sha = sha256_file(root / "evaluation" / "formal" / "seal.json")
    stage = dict(
        version=1, split=split, images=len(rows),
        workers=int(study.params.get("workers", study.config["workers"])),
        study_identity=selection["identity"], decision_sha256=decision_sha,
        manifest_sha256=sha256_file(study.manifests[split]),
        runtime_sha256=sha256_file(Path(__file__)), winner=selection["winner"],
        recipe=selection["selected"], formal_seal_sha256=formal_sha,
        paired_reference_sha256=reference_sha, paired_reference_path=str(reference_path),
        visual_batch_size=16, fresh_predictions_required=True,
    )
    if stage["workers"] < 1:
        raise ValueError("At least one worker is required")
    if path.is_file():
        if read(path) != stage:
            raise ValueError("Fresh stage configuration changed")
    elif prepare:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(path, stage)
    else:
        raise ValueError("Fresh stage was not prepared")
    return stage, digest(stage)


def _paths(root, split, row):
    directory = root / "fresh" / split
    name = row["image_id"].replace("/", "_")
    return ({key: directory / f"{name}.{key}.npz" for key in ARMS},
            directory / f"{name}.json")


def _call_map(value):
    """Accept a flat counter or a probe receipt containing its measured counters."""
    if value is None:
        return {}
    counts = value.get("calls", value)
    result = {k: counts.get(k, 0) for k in ("dino", "sam_encode", "sam_decode")}
    if any(type(n) is not int or n < 0 for n in result.values()):
        raise ValueError("Invalid conditional forward counters")
    return result


def _verify_calls(study, stage, record):
    baseline = _calls_expected(record["instances"], study.base_config["box_batch_size"])
    if record["baseline_calls"] != baseline:
        raise ValueError("Missing real detector or native HQ-SAM baseline execution")
    _verify_dual_calls(stage, record)
    calls = _call_map(record["conditional_calls"])
    if stage["recipe"].get("prompt"):
        if (not calls or calls["dino"] not in (0, 1) or calls["sam_encode"] > 1
                or (not calls["dino"] and any(calls.values()))):
            raise ValueError("Prompt forwards differ from the frozen isolated probe")
    elif any(calls.values()):
        raise ValueError("Unselected prompt was executed")
    expected_lora = record["candidate_dresses"] if stage["recipe"].get("edge") else 0
    if record["lora_calls"] != expected_lora:
        raise ValueError("LoRA execution does not match the dress-only candidate")


def _completed(study, root, stage, identity, row):
    paths, receipt = _paths(root, stage["split"], row)
    if not receipt.is_file():
        return None
    record = read(receipt)
    expected = dict(
        stage_identity=identity, split=stage["split"], winner=stage["winner"],
        image_id=row["image_id"], image_sha256=row["image_sha256"],
        annotation_sha256=row["annotation_sha256"], historical_prediction_reused=False,
        inference_gt_used=False,
    )
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError("Fresh receipt identity differs: " + row["image_id"])
    if not 0 <= record["candidate_supplements"] <= study.config["max_supplements"]:
        raise ValueError("Candidate was not limited to the independent dress quota")
    _verify_calls(study, stage, record)
    for name, path in paths.items():
        if not path.is_file() or sha256_file(path) != record["predictions"].get(name):
            raise ValueError("Incomplete or changed fresh prediction: " + str(path))
    return record


def fresh_worker(study, output, selection, split, shard, workers):
    """Forward raw images only and atomically commit all three outputs per image."""
    from module3_grounded_prompt import exclusive
    from multimodal_ecommerce.dress_guard_study import GuardFreshInference

    root = Path(output)
    stage, identity = _stage(study, root, selection, split, prepare=False)
    if workers != stage["workers"] or not 0 <= shard < workers:
        raise ValueError("Worker assignment differs from the sealed stage")
    assigned = study.rows[split][shard::workers]
    with exclusive(root / "locks" / split / f"worker_{shard}"):
        pending = [r for r in assigned if _completed(study, root, stage, identity, r) is None]
        if not pending:
            print("GUARD_ALREADY_COMPLETE", split, shard, len(assigned), flush=True)
            return
        infer = GuardFreshInference(study, selection)
        try:
            for index, row in enumerate(pending, 1):
                image = Path(row["image_path"])
                if sha256_file(image) != row["image_sha256"]:
                    raise ValueError("Frozen image bytes changed: " + row["image_id"])
                base, dual, candidate, record = infer(image)
                assert_protected_output(base, dual)
                assert_protected_output(base, candidate)
                paths, receipt = _paths(root, split, row)
                receipt.parent.mkdir(parents=True, exist_ok=True)
                hw = (row["height"], row["width"])
                for name, prediction in zip(ARMS, (base, dual, candidate)):
                    save_prediction(paths[name], prediction, hw)
                record.update(
                    stage_identity=identity, split=split, winner=stage["winner"],
                    image_id=row["image_id"], image_sha256=row["image_sha256"],
                    annotation_sha256=row["annotation_sha256"],
                    candidate_supplements=len(candidate["labels"]) - len(base["labels"]),
                    candidate_dresses=int((candidate["labels"] == 3).sum()),
                    predictions={name: sha256_file(path) for name, path in paths.items()},
                    historical_prediction_reused=False, inference_gt_used=False,
                )
                _verify_calls(study, stage, record)
                if not 0 <= record["candidate_supplements"] <= study.config["max_supplements"]:
                    raise ValueError("Invalid supplement count")
                atomic_json(receipt, record)
                if index % 25 == 0 or index == len(pending):
                    print("GUARD_FRESH", split, shard, index, len(pending), flush=True)
        finally:
            infer.close()


def _start_workers(study, root, stage):
    split = stage["split"]
    logs = root / "worker_logs"
    logs.mkdir(parents=True, exist_ok=True)
    children = []
    with ExitStack() as handles:
        try:
            for shard in range(stage["workers"]):
                log = handles.enter_context(
                    (logs / f"{split}_{shard}.log").open("a", encoding="utf-8")
                )
                children.append(subprocess.Popen([
                    sys.executable, "scripts/module3_dress_guard.py", "worker",
                    "--config", str(study.config_path), "--output", str(root),
                    "--split", split, "--shard", str(shard),
                    "--workers", str(stage["workers"]),
                ], stdout=log, stderr=subprocess.STDOUT))
            while True:
                codes = [p.poll() for p in children]
                if any(code not in (0, None) for code in codes):
                    raise RuntimeError(f"A fresh {split} worker failed. See {logs}")
                if all(code == 0 for code in codes):
                    return
                time.sleep(1)
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
            for child in children:
                child.wait()


def _finalized(study, root, stage, identity):
    report = root / "evaluation" / stage["split"]
    seal = report / "seal.json"
    if not seal.is_file():
        return None
    value = read(seal)
    if (value["identity"] != identity or value["images"] != stage["images"]
            or set(value["files"]) != {f"{key}.json" for key in OUTPUTS}):
        raise ValueError("Invalid sealed evaluation identity")
    for file, expected in value["files"].items():
        if sha256_file(report / file) != expected:
            raise ValueError("Sealed evaluation evidence changed: " + file)
    receipts = []
    for row in study.rows[stage["split"]]:
        if _completed(study, root, stage, identity, row) is None:
            raise ValueError("A sealed stage is missing a fresh image receipt")
        receipts.append([row["image_id"], sha256_file(_paths(root, stage["split"], row)[1])])
    run_receipt = read(report / "run_receipt.json")
    if (run_receipt["stage_identity"] != identity or run_receipt["images"] != stage["images"]
            or run_receipt["baseline_calls"]["dino"] != stage["images"]
            or run_receipt["per_image_receipts_digest"] != digest(receipts)):
        raise ValueError("Sealed evaluation receipt cannot prove complete real inference")
    return read(report / "gates.json")[stage["winner"]]


def _evaluate(study, root, stage, identity):
    from multimodal_ecommerce.dress_guard_study import compact_guard

    split = stage["split"]
    rows = {name: [] for name in ARMS}
    additions = {name: [] for name in ARMS}
    baseline_calls, conditional_calls, visual_calls = Counter(), Counter(), Counter()
    lora_calls, walls, rss, receipts = 0, 0.0, 0, []
    for row in study.rows[split]:
        record = _completed(study, root, stage, identity, row)
        if record is None:
            raise ValueError("Cannot evaluate without all fresh predictions")
        paths, receipt = _paths(root, split, row)
        predictions = {name: load_prediction(path) for name, path in paths.items()}
        base = predictions["v4"]
        if (len(base["labels"]) != record["instances"]
                or len(predictions["candidate"]["labels"]) - len(base["labels"]) != record["candidate_supplements"]):
            raise ValueError("Saved candidate count differs from its receipt")
        # Open and hash annotations only after all image-only workers have exited.
        verify_input(row)
        gt = gt_arrays(mapped_row(row))
        for name, result in predictions.items():
            assert_protected_output(base, result)
            compact, edits = compact_guard(row["image_id"], base, result, gt)
            rows[name].append(compact)
            additions[name].extend(edits)
        baseline_calls.update(record["baseline_calls"])
        conditional_calls.update(_call_map(record["conditional_calls"]))
        visual_calls.update({name: item["batches"] for name, item in record["visual_calls"].items()})
        lora_calls += record["lora_calls"]
        walls += record["wall_seconds"]
        rss = max(rss, record["max_rss_bytes"])
        receipts.append([row["image_id"], sha256_file(receipt)])
    if baseline_calls["dino"] != stage["images"]:
        raise ValueError("Missing fresh detector calls")
    metrics = {name: evaluate_curves(values, "mask_ious") for name, values in rows.items()}
    if split == "formal":
        history = read(Path(stage["paired_reference_path"]))
        for name, reference in (("v4", "v4"), ("dual", "dual_clip_local")):
            if history[reference]["per_class"] != metrics[name]["per_class"]:
                raise ValueError("Fresh paired comparison differs from the known " + name + " baseline")
    summary = {name: summarize_records(edits) for name, edits in additions.items()}
    gate = guard_gate(metrics["v4"], metrics["dual"], metrics["candidate"],
                      summary["candidate"], arrays_exact=True)
    run_receipt = dict(
        stage_identity=identity, images=stage["images"], split=split, frozen_winner=stage["winner"],
        baseline_calls=dict(baseline_calls), conditional_calls=dict(conditional_calls),
        visual_batches=dict(visual_calls), lora_dress_masks=lora_calls,
        summed_image_seconds=walls, max_worker_rss_bytes=rss,
        per_image_receipts_digest=digest(receipts), historical_predictions_reused=False,
        inference_uses_gt=False, protected_arrays_exact=True, known_paired_parity_exact=split == "formal",
    )
    report = root / "evaluation" / split
    report.mkdir(parents=True, exist_ok=True)
    values = dict(metrics=metrics, summary=summary, gates={stage["winner"]: gate},
                  additions=additions, run_receipt=run_receipt)
    files = {}
    for key, value in values.items():
        path = report / f"{key}.json"
        atomic_json(path, value)
        files[path.name] = sha256_file(path)
    atomic_json(report / "seal.json", dict(identity=identity, images=stage["images"], files=files))
    return gate


def run_stage(study, output, selection, split):
    """Return the frozen winner's sealed same-image gate for one eligible split."""
    from module3_grounded_prompt import exclusive

    root = Path(output)
    if split not in FRESH_COUNTS:
        raise ValueError("Only the formal and reserved validation splits are eligible")
    with exclusive(root / "locks" / f"coordinator_{split}"):
        stage, identity = _stage(study, root, selection, split, prepare=True)
        result = _finalized(study, root, stage, identity)
        if result is not None:
            return result
        _start_workers(study, root, stage)
        return _evaluate(study, root, stage, identity)
