"""Capture the frozen Stage 1 baseline for new Stage 3 validation images."""

from collections import Counter
from pathlib import Path

import numpy as np

from multimodal_ecommerce.dress_guard_fresh import _verify_calls
from multimodal_ecommerce.dress_guard_release import CURRENT_GUARD, load_guard_release
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_prompt_supplement_capture import expected_calls
from multimodal_ecommerce.dress_protected_output import FIELDS
from multimodal_ecommerce.dress_rank_calibration import MAX_DELTA, margin_scores
from multimodal_ecommerce.dress_rank_capture import EXPECTED_RECIPE
from multimodal_ecommerce.dress_rank_capture import ROOT as RANK
from multimodal_ecommerce.dress_rank_capture import RankCaptureInference
from multimodal_ecommerce.dress_rank_evaluation import apply_rank_scores
from multimodal_ecommerce.grounded_segmentation import (
    digest,
    iter_rows,
    load_prediction,
    save_prediction,
)
from multimodal_ecommerce.segmentation import sha256_file

ROLE = "independent_baseline"
COUNT = 1000
PRE_RANK = "pre_rank_supplement_scores"


def baseline_folder(root):
    return Path(root) / "fresh" / ROLE


def _paths(root, row):
    filename = row["image_id"].replace("/", "_")
    folder = baseline_folder(root)
    return folder / f"{filename}.npz", folder / f"{filename}.json"


def baseline_context(root, workers):
    """Bind the exact Stage 1 recipe to the already-frozen independent manifest."""
    if workers < 1:
        raise ValueError("At least one baseline worker is required")
    root = Path(root)
    release, study, selected = load_guard_release()
    previous = read(RANK / "result.json")
    decision = read(RANK / "decision.json")
    release_sha = sha256_file(CURRENT_GUARD)
    if (
        release["selected_candidate"] != "containment"
        or selected["selected"] != EXPECTED_RECIPE
        or previous["status"] != "passed"
        or previous["candidate"] != "margin"
        or decision["winner"] != "margin"
        or previous["baseline_release_sha256"] != release_sha
        or decision["baseline_release_sha256"] != release_sha
    ):
        raise ValueError(
            "The verified strict dual and Stage 1 margin recipes are required"
        )
    manifest = root / "subsets" / "confirmation.jsonl"
    rows = list(iter_rows(manifest))
    if (
        len(rows) != COUNT
        or len({r["image_id"] for r in rows}) != COUNT
        or len({r["image_sha256"] for r in rows}) != COUNT
        or any(r["split"] != "validation" or not r.get("eligible", True) for r in rows)
    ):
        raise ValueError(
            "Baseline capture requires the fixed official validation subset"
        )
    sources = [
        Path(__file__),
        *(
            Path(__file__).with_name(name + ".py")
            for name in (
                "dress_rank_capture",
                "dress_rank_calibration",
                "dress_rank_evaluation",
                "dress_guard_study",
                "dress_guard_fresh",
                "dress_protected_dual_runtime",
            )
        ),
    ]
    protocol = dict(
        role=ROLE,
        workers=workers,
        images=COUNT,
        data_sha256=sha256_file(manifest),
        guard_release_sha256=release_sha,
        guard_selection=selected["identity"],
        stage_1_result_sha256=sha256_file(RANK / "result.json"),
        stage_1_decision_sha256=sha256_file(RANK / "decision.json"),
        stage_3_decision_sha256=sha256_file(root / "decision.json"),
        historical_replay_sha256=sha256_file(root / "replay.json"),
        thresholds=decision["thresholds"],
        score_method="margin",
        max_delta=MAX_DELTA,
        box_batch_size=study.base_config["box_batch_size"],
        max_supplements=study.config["max_supplements"],
        sources={str(path): sha256_file(path) for path in sources},
    )
    return protocol, rows, study, selected


def baseline_receipt(root, row, protocol):
    prediction, mark = _paths(root, row)
    if not mark.is_file():
        return None
    record = read(mark)
    expected = dict(
        identity=digest(protocol),
        role=ROLE,
        image_id=row["image_id"],
        image_sha256=row["image_sha256"],
        inference_gt_used=False,
        historical_prediction_reused=False,
        conditional_calls=None,
        lora_calls=0,
    )
    if (
        any(record.get(key) != value for key, value in expected.items())
        or not 0 <= record["candidate_supplements"] <= protocol["max_supplements"]
        or record["baseline_calls"]
        != expected_calls(record["instances"], protocol["box_batch_size"])
        or not prediction.is_file()
        or sha256_file(prediction) != record["prediction_sha256"]
    ):
        raise ValueError("Independent baseline receipt differs: " + row["image_id"])
    return record


def _score(prediction, originals, protocol):
    probabilities = prediction["verifier_probabilities"]
    thresholds = prediction["verifier_thresholds"]
    if (
        not np.array_equal(thresholds, protocol["thresholds"])
        or probabilities.shape != (len(originals), 2)
        or np.any(probabilities < thresholds)
    ):
        raise ValueError(
            "Independent baseline diverged from the frozen strict dual verifiers"
        )
    return margin_scores(
        originals, probabilities, thresholds, max_delta=protocol["max_delta"]
    )


def _rank_baseline(prediction, protocol):
    originals = prediction["scores"][prediction["is_supplement"]].copy()
    ranked = apply_rank_scores(prediction, _score(prediction, originals, protocol))
    return dict(ranked, **{PRE_RANK: originals})


def load_baseline(root, row):
    """Load native predictions and score-calibrated output from one sealed file."""
    protocol = read(baseline_folder(root) / "protocol.json")
    receipt = baseline_receipt(root, row, protocol)
    if receipt is None:
        raise FileNotFoundError("Missing independent baseline for " + row["image_id"])
    baseline = load_prediction(_paths(root, row)[0])
    original = baseline.pop(PRE_RANK)
    n = receipt["instances"]
    additions = receipt["candidate_supplements"]
    labels = baseline["labels"]
    flags = baseline["is_supplement"]
    if (
        baseline["masks"].shape[1:] != (row["height"], row["width"])
        or len(labels) != n + additions
        or len(original) != additions
        or not np.array_equal(flags, np.arange(len(labels)) >= n)
        or not np.array_equal(baseline["source"][:n], np.full(n, "v4"))
        or np.any(
            (baseline["linked_baseline_indices"][n:] < 0)
            | (baseline["linked_baseline_indices"][n:] >= n)
        )
    ):
        raise ValueError(
            "The independent baseline lost its native prefix or supplement ancestry"
        )
    replay = apply_rank_scores(baseline, _score(baseline, original, protocol))
    if not np.array_equal(replay["scores"], baseline["scores"]):
        raise ValueError("Stored scores do not match the frozen Stage 1 reranking")
    baseline.pop("verifier_probabilities")
    baseline.pop("verifier_thresholds")
    native = {name: baseline[name][:n] for name in FIELDS}
    return native, baseline, receipt


def capture_baseline(root, rows, protocol, study, selection):
    """Resume only incomplete baseline images using the unmodified main detector."""
    pending = [row for row in rows if baseline_receipt(root, row, protocol) is None]
    if not pending:
        return
    inference = RankCaptureInference(study, selection)
    stage = dict(recipe=EXPECTED_RECIPE, visual_batch_size=16)
    try:
        for index, row in enumerate(pending, 1):
            image = Path(row["image_path"])
            if sha256_file(image) != row["image_sha256"]:
                raise ValueError(
                    "Independent baseline image bytes changed: " + row["image_id"]
                )
            prediction, record = inference(image)
            _verify_calls(study, stage, record)
            ranked = _rank_baseline(prediction, protocol)
            output, marker = _paths(root, row)
            save_prediction(output, ranked, (row["height"], row["width"]))
            record.update(
                identity=digest(protocol),
                role=ROLE,
                image_id=row["image_id"],
                image_sha256=row["image_sha256"],
                prediction_sha256=sha256_file(output),
                candidate_supplements=len(ranked[PRE_RANK]),
                inference_gt_used=False,
                historical_prediction_reused=False,
            )
            atomic_json(marker, record)
            if index % 25 == 0 or index == len(pending):
                print(
                    "DRESS_PROMPT_INDEPENDENT_BASELINE", index, len(pending), flush=True
                )
    finally:
        inference.close()


def summarize_baseline(root, rows, protocol, *, partial=False):
    records, calls = [], Counter()
    for row in rows:
        record = baseline_receipt(root, row, protocol)
        if record is None:
            if not partial:
                raise ValueError(
                    "Incomplete independent baseline for " + row["image_id"]
                )
            continue
        records.append(record)
        calls.update(record["baseline_calls"])
    result = dict(
        role=ROLE,
        images=len(records),
        expected=len(rows),
        baseline_calls=dict(calls),
        supplements=sum(r["candidate_supplements"] for r in records),
        receipts_sha256=digest(records),
        baseline_identity=digest(protocol),
        inference_gt_used=False,
        historical_prediction_reused=False,
    )
    if not partial:
        atomic_json(baseline_folder(root) / "summary.json", result)
    return result
