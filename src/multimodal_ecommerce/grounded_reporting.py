"""Independent inference/evaluation states based on completion receipts."""

import json
from pathlib import Path


def read(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def backend_state(root, backend, expected=5000):
    root = Path(root)
    run = read(root / f"{backend}_formal/progress.json")
    summary = read(root / f"{backend}_formal/run_summary.json")
    count = run.get("processed_images", run.get("completed", 0))
    infer_complete = (
        summary.get("status") == "completed"
        and summary.get("requested_images") == expected
        and summary.get("processed_images") == expected
        and not summary.get("failed_images")
    )
    inference = (
        "completed"
        if infer_complete
        else ("running" if run.get("status") == "running" else "not_started")
    )
    evaluation = "pending" if infer_complete else "not_started"
    pipeline = read(root / "pipeline.json")
    stage = pipeline.get("stage", "")
    if stage == backend + "_evaluation" and pipeline.get("status") == "running":
        evaluation = "running"
    if pipeline.get("status") == "failed" and stage in [
        backend + "_evaluation",
        "failed",
    ]:
        # The old controller overwrites the failed stage; completed receipts
        # below remain authoritative for successfully finished backends.
        evaluation = "failed" if infer_complete else evaluation
        if run and not infer_complete:
            inference = "failed"
    if run.get("status") == "incomplete" or run.get(
        "failed", run.get("failed_images", [])
    ):
        inference = "failed"
    needed = [
        "metrics.json",
        "confusion.json",
        "groups.json",
        "cases.html",
        "matching_events.json",
        "visual_selection.json",
    ]
    metrics = read(root / f"{backend}_evaluation/metrics.json")
    receipt = read(root / f"{backend}_evaluation.receipt.json")
    evaluation_complete = (
        infer_complete
        and metrics.get("images") == expected
        and receipt.get("status") == "completed"
        and receipt.get("returncode") == 0
        and all((root / f"{backend}_evaluation" / name).exists() for name in needed)
    )
    if evaluation_complete:
        evaluation = "completed"
    status = (
        "completed"
        if evaluation_complete
        else (
            "failed"
            if "failed" in [inference, evaluation]
            else (
                "running"
                if "running" in [inference, evaluation]
                else "pending" if infer_complete else "not_started"
            )
        )
    )
    result = dict(
        status=status, inference_status=inference, evaluation_status=evaluation
    )
    if run:
        result["run"] = run
    if evaluation_complete:
        result["metrics"] = metrics
    return result
