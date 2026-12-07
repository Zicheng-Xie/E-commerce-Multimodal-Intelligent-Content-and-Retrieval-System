"""Fresh image-only baseline capture after a frozen passing semantic regression."""

from pathlib import Path
import time

import numpy as np

from module3_dress_hard_capture import Forward, features, paths, receipt
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_protected_study import atomic_npz
from multimodal_ecommerce.grounded_segmentation import (
    digest,
    load_prediction,
    save_prediction,
)
from multimodal_ecommerce.module3_hard_runtime import append_verified
from multimodal_ecommerce.segmentation import sha256_file


def identity(data):
    gate = read(data.root / "historical_gate.json")
    candidate = data.root / "frozen_candidate.json"
    if (
        not gate["passed"]
        or gate["candidate_sha256"] != sha256_file(candidate)
        or any(sha256_file(data.root / p) != h for p, h in gate["evidence"].items())
    ):
        raise ValueError(
            "Fresh semantic confirmation requires a passing frozen historical gate"
        )
    value = dict(
        candidate_sha256=sha256_file(candidate),
        baseline_sha256=sha256_file(Path(data.params["baseline_release"])),
        source_sha256=sha256_file(Path(__file__)),
        prediction_gt_used=False,
    )
    marker = data.root / "fresh_capture_protocol.json"
    if marker.exists() and read(marker) != value:
        raise ValueError("Fresh semantic capture identity changed")
    if not marker.exists():
        atomic_json(marker, value)
    return digest(value)


def capture(data, role):
    if role not in ("image_confirmation", "group_confirmation"):
        raise ValueError("Only frozen fresh confirmation roles are supported")
    protocol = identity(data)
    forward = None
    records = []
    try:
        for number, row in enumerate(data.rows(role), 1):
            existing = receipt(data.root, role, row, protocol)
            if existing is not None:
                records.append(existing)
                continue
            if sha256_file(Path(row["image_path"])) != row["image_sha256"]:
                raise ValueError("Fresh input bytes changed")
            if forward is None:
                forward = Forward()
            started = time.perf_counter()
            item, embeddings, prediction, runtime = forward.predict(
                {"image_path": row["image_path"]}
            )
            infer = forward.predictor.infer
            p, vectors, marker = paths(data.root, role, row)
            p.parent.mkdir(parents=True, exist_ok=True)
            save_prediction(p, prediction, (row["height"], row["width"]))
            atomic_npz(
                vectors,
                ids=item.indices,
                scores=item.scores,
                x=features(item, embeddings),
                probabilities=item.probabilities,
                thresholds=[infer.fusion_model.threshold, infer.fg_model.threshold],
            )
            calls = dict(
                runtime["baseline_calls"],
                lora_decode=runtime["conditional_lora"]["decoder_batches"],
            )
            if calls["dino"] != 1:
                raise ValueError("Fresh baseline requires a real detector call")
            value = dict(
                identity=protocol,
                role=role,
                image_id=row["image_id"],
                image_sha256=row["image_sha256"],
                gt_at_inference=False,
                reused=False,
                calls=calls,
                prediction_sha256=sha256_file(p),
                features_sha256=sha256_file(vectors),
                seconds=time.perf_counter() - started,
            )
            atomic_json(marker, value)
            records.append(value)
            if number % 25 == 0:
                print("FRESH_SEMANTIC_BASELINE", role, number, flush=True)
    finally:
        if forward is not None:
            forward.close()
    result = dict(
        role=role,
        images=len(records),
        identity=protocol,
        receipts_sha256=digest(records),
        dino_calls=sum(r["calls"]["dino"] for r in records),
        prediction_gt_used=False,
    )
    output = data.root / f"{role}_baseline_capture.json"
    if output.exists() and read(output) != result:
        raise ValueError("Fresh baseline receipts changed")
    atomic_json(output, result)
    return result


def load_fresh(data, role, row):
    protocol = identity(data)
    marker = receipt(data.root, role, row, protocol)
    if marker is None:
        raise ValueError("Missing fresh baseline capture")
    p, vectors_path, _ = paths(data.root, role, row)
    prediction = load_prediction(p)
    with np.load(vectors_path, allow_pickle=False) as stored:
        vectors = {k: stored[k].copy() for k in stored.files}
    current, trace = append_verified(
        prediction,
        vectors["ids"],
        vectors["x"],
        vectors["scores"],
        data.parent.hard,
        0.50,
        data.parent.config["dress_dedup_iou"],
    )
    probabilities = {int(i): float(v[1]) for i, v in trace.items() if v[0] == "added"}
    positions = {int(i): j for j, i in enumerate(vectors["ids"])}
    support = {
        i: bool(np.any(vectors["probabilities"][positions[i]] >= vectors["thresholds"]))
        for i in probabilities
    }
    review = [i for i, p0 in probabilities.items() if p0 < 0.90 or not support[i]]
    return prediction, vectors, current, probabilities, support, review, marker
