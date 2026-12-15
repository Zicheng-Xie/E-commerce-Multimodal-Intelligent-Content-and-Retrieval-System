"""Freeze approved B1, replay both cohorts, and verify the real default entry."""

import argparse
import sys
import time

import numpy as np

from module3_lower_selective_collect import paths
from module3_lower_confirmation_evaluation import replace_lower_overlaps
from module3_lower_selective_pipeline import baseline
from module3_semantic_v3_data import Data
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import digest, load_prediction
from multimodal_ecommerce.joint_storage import StorageGuard
from multimodal_ecommerce.module3_lower_release import (
    ADOPTED,
    CURRENT_DEFAULT,
    STUDY,
    CurrentLowerPredictor,
    load_release,
    release_entry,
)
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file


def freeze(path, value, guard):
    if path.exists():
        if read(path) != value:
            raise ValueError("Refusing to change frozen adoption evidence")
    else:
        guard.atomic_json(path, value)


def prepare():
    guard = StorageGuard(ADOPTED / "storage")
    decision = dict(
        user_request="并入开发主线",
        annotation_id="e9cd9f84-998a-49db-8d7e-7f9e4bed30d2",
        basis="explicit_user_accepts_AP_gain_boundary_F1_tradeoff",
        selected_candidate="B1",
        automatic_gate_passed=False,
        fresh_confirmation_completed=False,
        scope="local_only",
        frozen_candidate_sha256=sha256_file(STUDY / "frozen_candidate.json"),
        interpretation="采用两批下装AP三项提升及保护结果，保留边界F1退步与旧联合条件未通过记录，不包含GitHub上传或新集隔离放宽",
    )
    freeze(ADOPTED / "user_decision.json", decision, guard)
    value = release_entry()
    if CURRENT_DEFAULT.exists():
        if read(CURRENT_DEFAULT) != value:
            raise ValueError("Existing B1 default differs")
    else:
        guard.check(200_000)
        atomic_json(CURRENT_DEFAULT, value)
    return load_release(), guard


def replay():
    load_release()
    guard = StorageGuard(ADOPTED / "storage")
    execution = read(STUDY / "execution.json")
    cfg = read(STUDY / "protocol.json")["config"]
    expected = read(STUDY / "regression.json")
    cohorts = {}
    for role in ("formal", "confirmation"):
        started = time.perf_counter()
        rows = baseline(cfg, role)
        audited = []
        for row in rows:
            path, marker = paths(STUDY, role, row["image_id"])
            receipt = read(marker)
            if (
                receipt["identity"]["execution_id"] != digest(execution)
                or sha256_file(path) != receipt["sha256"]
            ):
                raise ValueError("Measured prediction cache changed")
            original_scores = list(row["scores"])
            original_labels = list(row["labels"])
            with np.load(path, allow_pickle=False) as z:
                ids = z["ids"]
                if any(row["labels"][int(i)] != 2 for i in ids):
                    raise ValueError("Only lower prediction rows may change")
                row["mask_ious"] = replace_lower_overlaps(row, ids, z["B1"]).tolist()
            assert original_scores == row["scores"] and original_labels == row["labels"]
            audited.append(dict(path=str(path), sha256=receipt["sha256"]))
        curves = evaluate_curves(rows, "mask_ious")
        if curves != expected[role]["curves"]:
            raise ValueError("Adoption replay differs from measured B1")
        cohorts[role] = dict(
            images=len(rows),
            curves_exact=True,
            prediction_cache_hashes_verified=len(audited),
            cache_inventory_sha256=digest(audited),
            seconds=time.perf_counter() - started,
            new_model_calls=0,
        )
    result = dict(
        release_sha256=sha256_file(CURRENT_DEFAULT),
        cohorts=cohorts,
        images=sum(x["images"] for x in cohorts.values()),
        all_exact=True,
    )
    guard.atomic_json(ADOPTED / "replay.json", result)
    print("B1_ADOPTION_REPLAY", result, flush=True)


def equal_arrays(a, b):
    if a.keys() != b.keys():
        raise ValueError("Prediction keys changed")
    for key in a:
        if isinstance(a[key], np.ndarray):
            if not np.array_equal(a[key], b[key]):
                raise ValueError("Prediction mismatch: " + key)
        elif a[key] != b[key]:
            raise ValueError("Prediction metadata mismatch: " + key)


def smoke():
    import module3_infer

    guard = StorageGuard(ADOPTED / "storage")
    data = Data()
    try:
        records = sorted(data.records("development"), key=lambda r: r["image_id"])
        lookup = {r["image_id"]: r for r in data.rows("development")}
        selected = []
        # Two lower-bearing images plus one empty-lower image test both paths.
        for want_lower, count in ((True, 2), (False, 1)):
            matches = [r for r in records if (2 in r["labels"]) == want_lower]
            selected += [lookup[r["image_id"]] for r in matches[:count]]
        if len(selected) != 3:
            raise ValueError("Missing smoke coverage")
    finally:
        data.close()
    freeze(
        ADOPTED / "smoke_manifest.json",
        [
            {k: r[k] for k in ("image_id", "image_path", "image_sha256")}
            for r in selected
        ],
        guard,
    )
    observed = {}

    class Observed(CurrentLowerPredictor):
        def predict(self, image_path):
            out, receipt = super().predict(image_path)
            base = self.predictor.last_baseline
            ids = np.flatnonzero(base["labels"] == 2)
            for key, value in base.items():
                if key != "masks":
                    if isinstance(value, np.ndarray):
                        assert np.array_equal(value, out[key]), key
                    else:
                        assert value == out[key], key
            assert np.array_equal(
                base["masks"][base["labels"] != 2], out["masks"][base["labels"] != 2]
            )
            assert out["masks"].shape == base["masks"].shape
            row = next(r for r in selected if r["image_path"] == image_path)
            path, marker = paths(STUDY, "development", row["image_id"])
            with np.load(path, allow_pickle=False) as z:
                expected = np.unpackbits(
                    z["mask_bits"], axis=-1, count=int(z["mask_shape"][-1])
                ).astype(bool)
                assert np.array_equal(ids, z["ids"])
                assert np.array_equal(
                    out["masks"][ids], expected
                ), "Real lower masks differ from measured B1"
            observed[image_path] = dict(
                prediction=out, supplemental=self.last_supplemental, receipt=receipt
            )
            return out, receipt

    output = ADOPTED / "smoke_predictions"
    old_argv, constructor = sys.argv, module3_infer.CurrentLowerPredictor
    try:
        module3_infer.CurrentLowerPredictor = Observed
        sys.argv = [
            "module3_infer",
            *[r["image_path"] for r in selected],
            "--output",
            str(output),
        ]
        module3_infer.main()
    finally:
        sys.argv = old_argv
        module3_infer.CurrentLowerPredictor = constructor
    checks = []
    for row in selected:
        item = observed[row["image_path"]]
        stem = output / row["image_sha256"]
        equal_arrays(load_prediction(stem.with_suffix(".npz")), item["prediction"])
        equal_arrays(
            load_prediction(output / (row["image_sha256"] + ".supplemental.npz")),
            item["supplemental"],
        )
        marker = read(stem.with_suffix(".json"))
        assert marker["selected_candidate"] == "B1" and marker["gt_used"] is False
        assert marker["selection_sha256"] == sha256_file(CURRENT_DEFAULT)
        checks.append(
            dict(
                image_id=row["image_id"],
                protected_fields_exact=True,
                lower_masks_match_measured=True,
                saved_output_exact=True,
                real_calls=item["receipt"].get("native_refinement"),
            )
        )
    result = dict(
        images=3,
        default_cli=True,
        all_passed=True,
        checks=checks,
        release_sha256=sha256_file(CURRENT_DEFAULT),
    )
    guard.atomic_json(ADOPTED / "smoke_checks.json", result)
    print("B1_DEFAULT_REAL_CHECKS", dict(images=3, all_passed=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "replay", "smoke"))
    command = parser.parse_args().command
    {"prepare": prepare, "replay": replay, "smoke": smoke}[command]()
