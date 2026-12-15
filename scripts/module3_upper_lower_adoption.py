"""Freeze user adoption, replay measured cohorts and check the real default CLI."""

import argparse
import sys
import time

import numpy as np

from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import digest, load_prediction
from multimodal_ecommerce.joint_storage import StorageGuard
from multimodal_ecommerce.module3_upper_lower_release import (
    ADOPTED,
    CURRENT_MAINLINE,
    STUDY,
    CurrentUpperLowerPredictor,
    load_release,
    release_entry,
)
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file

REQUEST = "既然指标都提升了，是否考虑可以并入开发主线了呢?"


def freeze(path, value, guard):
    if path.exists():
        if read(path) != value:
            raise ValueError("Refusing to rewrite frozen adoption evidence")
    else:
        guard.atomic_json(path, value)


def prepare():
    guard = StorageGuard(ADOPTED / "storage")
    decision = dict(
        user_request=REQUEST,
        basis="user_accepted_metric_based_adoption",
        selected_candidate="U2",
        date="2026-12-15",
        scope="local_only",
        interpretation="按用户本轮采用意向接入本地默认主线；不包含GitHub上传",
        frozen_candidate_sha256=sha256_file(STUDY / "frozen_candidate.json"),
    )
    freeze(ADOPTED / "user_decision.json", decision, guard)
    value = release_entry(REQUEST)
    if CURRENT_MAINLINE.exists():
        if read(CURRENT_MAINLINE) != value:
            raise ValueError("Existing mainline marker differs")
    else:
        guard.check(200_000)
        atomic_json(CURRENT_MAINLINE, value)
    return load_release(), guard


def replay():
    from module3_upper_lower import scored_rows
    from module3_upper_lower_data import compact_baseline

    release = load_release()
    guard = StorageGuard(ADOPTED / "storage")
    protocol = read(STUDY / "protocol.json")
    expected = read(STUDY / "regression.json")
    results = {}
    for role in ("formal", "confirmation"):
        start = time.perf_counter()
        rows = scored_rows(
            STUDY, protocol["config"], protocol, role, "U2", 42, release["alphas"]
        )
        measured = evaluate_curves(rows, "mask_ious")
        if measured != expected[role]["curves"]:
            raise ValueError("Adopted scoring differs from the measured experiment")
        baseline = compact_baseline(protocol["config"], role)
        for a, b in zip(baseline, rows, strict=True):
            for key in ("image_id", "labels", "gt_labels", "mask_ious"):
                if a[key] != b[key]:
                    raise ValueError("Protected geometry/order changed")
            dress = np.asarray(a["labels"]) == 3
            if not np.array_equal(
                np.asarray(a["scores"])[dress], np.asarray(b["scores"])[dress]
            ):
                raise ValueError("Protected dress scores changed")
        results[role] = dict(
            images=len(rows),
            complete_curves_exact=True,
            non_score_fields_and_dress_exact=True,
            curve_sha256=digest(measured),
            seconds=time.perf_counter() - start,
            new_model_calls=0,
        )
    result = dict(
        release_sha256=sha256_file(CURRENT_MAINLINE),
        images=sum(r["images"] for r in results.values()),
        results=results,
        source="verified_frozen_real_prediction_replay",
        all_exact=True,
    )
    guard.atomic_json(ADOPTED / "replay.json", result)
    print("ADOPTION_REPLAY", result, flush=True)


def equal_arrays(a, b):
    if a.keys() != b.keys():
        raise AssertionError("Prediction fields changed")
    for key, v in a.items():
        if isinstance(v, np.ndarray):
            if not np.array_equal(v, b[key]):
                raise AssertionError("Prediction changed: " + key)
        elif v != b[key]:
            raise AssertionError("Prediction metadata changed: " + key)


def smoke():
    import module3_main
    from module3_semantic_v3_data import Data
    from module3_upper_lower_data import feature_paths
    from multimodal_ecommerce.upper_lower_quality import predict, rescore

    guard = StorageGuard(ADOPTED / "storage")
    data = Data()
    rows = sorted(data.rows("development"), key=lambda r: r["image_id"])[:3]
    freeze(
        ADOPTED / "smoke_manifest.json",
        [
            dict(
                image_id=r["image_id"],
                image_path=r["image_path"],
                image_sha256=r["image_sha256"],
            )
            for r in rows
        ],
        guard,
    )
    observed = {}

    class Observed(CurrentUpperLowerPredictor):
        def __init__(self, path):
            if path != CURRENT_MAINLINE:
                raise AssertionError("CLI did not use default")
            super().__init__(path)
            measured = self.predictor.predict

            def observe(image_path):
                output, receipt = measured(image_path)
                observed[image_path] = dict(
                    prediction=output,
                    receipt=receipt,
                    supplemental=self.predictor.last_supplemental,
                )
                return output, receipt

            self.predictor.predict = observe

        def predict(self, image_path):
            output, receipt = super().predict(image_path)
            source = observed[image_path]
            if output is not source["prediction"]:
                raise AssertionError(
                    "Adoption must return the evaluated output unchanged"
                )
            if self.last_supplemental is not source["supplemental"]:
                raise AssertionError("Adoption modified supplemental output")
            source["adopted_receipt"] = receipt
            source["base"] = self.predictor.last_baseline
            source["features"] = self.predictor.last_features
            return output, receipt

    argv = sys.argv
    constructor = module3_main.CurrentUpperLowerPredictor
    output = ADOPTED / "smoke_predictions"
    try:
        module3_main.CurrentUpperLowerPredictor = Observed
        sys.argv = [
            "module3_main",
            *[r["image_path"] for r in rows],
            "--output",
            str(output),
        ]
        # No --config: this checks actual default selection.
        module3_main.main()
    finally:
        sys.argv = argv
        module3_main.CurrentUpperLowerPredictor = constructor
        data.close()
    results = []
    for row in rows:
        item = observed[row["image_path"]]
        stem = output / row["image_sha256"]
        formal = load_prediction(stem.with_suffix(".npz"))
        side = load_prediction(output / (row["image_sha256"] + ".supplemental.npz"))
        equal_arrays(item["prediction"], formal)
        equal_arrays(item["supplemental"], side)
        base = item["base"]
        labels = np.asarray(base["labels"])
        for key in base:
            if key != "scores" and not np.array_equal(base[key], formal[key]):
                raise AssertionError("A non-score field changed")
        if not np.array_equal(
            base["scores"][labels == 3], formal["scores"][labels == 3]
        ):
            raise AssertionError("Dress output changed")
        path, _ = feature_paths(STUDY, "development", row["image_id"])
        with np.load(path, allow_pickle=False) as z:
            q = np.empty(len(z["ids"]), np.float32)
            for c in (1, 2):
                part = z["labels"] == c
                q[part] = predict(
                    STUDY / "models" / f"U2_42_class{c}.pt", z["x"][part]
                )[:, 0]
            expected = rescore(base, z["ids"], q, {"1": 0.75, "2": 0.5})
        err = float(np.max(np.abs(formal["scores"] - expected["scores"]), initial=0))
        if err > 1e-6:
            raise AssertionError("Default scores differ from evaluated cache")
        receipt = read(stem.with_suffix(".json"))
        if receipt["selected_candidate"] != "U2" or receipt["gt_used"] is not False:
            raise AssertionError("Default receipt is not adopted U2")
        results.append(
            dict(
                image_id=row["image_id"],
                default_without_config=True,
                formal_and_supplemental_exact=True,
                non_score_fields_and_dress_exact=True,
                final_score_error_vs_evaluated_features=err,
                receipt_path=str(stem.with_suffix(".json")),
                actual_model_calls=receipt["timing"]["actual_model_calls"],
            )
        )
    guard.atomic_json(
        ADOPTED / "smoke.json",
        dict(
            images=len(results),
            results=results,
            passed=True,
            real_inference=True,
            release_sha256=sha256_file(CURRENT_MAINLINE),
        ),
    )
    print("ADOPTION_SMOKE", results, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare", "replay", "smoke"])
    command = p.parse_args().command
    {"prepare": prepare, "replay": replay, "smoke": smoke}[command]()
