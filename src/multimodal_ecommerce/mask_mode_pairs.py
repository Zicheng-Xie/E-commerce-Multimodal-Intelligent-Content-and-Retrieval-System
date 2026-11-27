"""Atomic paired predictions with shared detector and native image encoding."""

from __future__ import annotations

import gc
import json
import resource
import time
from pathlib import Path
from typing import Callable

import numpy as np

from multimodal_ecommerce.grounded_segmentation import (
    digest,
    dump,
    iter_rows,
    load_prediction,
    resume_record,
    run_identity,
    save_prediction,
    verify_input,
)
from multimodal_ecommerce.mask_mode import MODES
from multimodal_ecommerce.segmentation import sha256_file


def _immutable(path: Path, value: dict) -> None:
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError("Paired mode identity changed")
    if not path.exists():
        dump(path, value)


def _same_detection(a: dict, b: dict) -> None:
    for key in ("boxes", "scores", "labels", "alias_indices", "alias_scores"):
        if not np.array_equal(a[key], b[key]):
            raise ValueError("Detection differs between mask modes: " + key)


def paired_run(root: Path, spec: dict, factory: Callable) -> None:
    """Commit both modes while preserving any completed matching predictions.

    Args:
        root: Independent artifact directory.
        spec: Frozen complete experiment protocol.
        factory: Pixel-only paired model factory; instantiated only if needed.
    """
    manifest = root / "subsets/development.jsonl"
    rows = list(iter_rows(manifest))
    identities = {}
    for candidate, mode in MODES.items():
        folder = root / "development" / candidate
        identity = run_identity(spec["base_config"], manifest, "grounded")
        identity.update(
            experiment_protocol_sha256=digest(spec),
            effective_mask_mode=mode,
            candidate=candidate,
        )
        key = digest(identity)
        identities[candidate] = key
        _immutable(
            folder / "protocol.json",
            dict(
                identity=identity,
                identity_sha256=key,
                purpose="end_to_end",
                effective_mask_mode=mode,
                test_used=False,
            ),
        )
    predictor = None
    records: dict[str, list] = {c: [] for c in MODES}
    started = time.perf_counter()
    try:
        for i, row in enumerate(rows):
            verify_input(row)
            old = {
                c: resume_record(
                    root / "development" / c / "predictions", row, identities[c]
                )
                for c in MODES
            }
            if any(r is None for r in old.values()):
                if predictor is None:
                    predictor = factory(spec["base_config"])
                predictions, timing = predictor.predict(row["image_path"])
                _same_detection(predictions["B0"], predictions["H1"])
                for candidate, mode in MODES.items():
                    folder = root / "development" / candidate
                    path = (
                        folder
                        / "predictions"
                        / (row["image_id"].replace("/", "_") + ".npz")
                    )
                    pred = predictions[candidate]
                    if old[candidate] is not None:
                        cached = load_prediction(path)
                        _same_detection(cached, pred)
                        if not np.array_equal(cached["masks"], pred["masks"]):
                            raise ValueError(
                                "Partial pair replay changed committed masks"
                            )
                        continue
                    path.parent.mkdir(parents=True, exist_ok=True)
                    save_prediction(path, pred, (row["height"], row["width"]))
                    common = (
                        timing["shared_detection_seconds"] + timing["encoding_seconds"]
                    )
                    receipt = dict(
                        image_id=row["image_id"],
                        identity_sha256=identities[candidate],
                        image_sha256=row["image_sha256"],
                        annotation_sha256=row["annotation_sha256"],
                        prediction_sha256=sha256_file(path),
                        predictions=len(pred["labels"]),
                        effective_mask_mode=mode,
                        candidate=candidate,
                        process_max_rss_bytes=resource.getrusage(
                            resource.RUSAGE_SELF
                        ).ru_maxrss,
                        timing=dict(
                            timing,
                            total_seconds=common + timing["decode_seconds"][mode],
                            cache_aware_timing=True,
                        ),
                    )
                    dump(path.with_suffix(".json"), receipt)
                    old[candidate] = receipt
            for candidate in MODES:
                records[candidate].append(old[candidate])
            dump(
                root / "state.json",
                dict(
                    status="running",
                    stage="development_500",
                    completed=i + 1,
                    requested=len(rows),
                    elapsed_this_attempt=time.perf_counter() - started,
                ),
            )
            if (i + 1) % 10 == 0 or i == 0:
                print("PAIRED", i + 1, "/", len(rows), flush=True)
    finally:
        del predictor
        gc.collect()
    for candidate in MODES:
        values = records[candidate]
        summary = dict(
            status="completed",
            backend="grounded",
            candidate=candidate,
            requested_images=len(rows),
            processed_images=len(values),
            failed_images=[],
            predictions=sum(r["predictions"] for r in values),
            seconds_sum=sum(r["timing"]["total_seconds"] for r in values),
            process_max_rss_bytes=max(r["process_max_rss_bytes"] for r in values),
            elapsed_this_attempt=time.perf_counter() - started,
            timing_scope="shared detector/encoding plus per-mode decode, not separate cold inference",
            test_used=False,
        )
        dump(root / "development" / candidate / "run_summary.json", summary)
        dump(root / "development" / candidate / "progress.json", summary)
