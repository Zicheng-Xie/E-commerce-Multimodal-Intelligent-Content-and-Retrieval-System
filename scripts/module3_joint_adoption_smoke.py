"""Real default-CLI versus measured image-only runtime, using fixed QA images."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from module3_joint_predict import JointQualityPredictor
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_segmentation import load_prediction
from multimodal_ecommerce.joint_storage import StorageGuard
from multimodal_ecommerce.module3_joint_release import ADOPTED, STUDY, EXPERIMENT_CONFIG
from multimodal_ecommerce.segmentation import sha256_file


def compare(left, right):
    errors, exact = {}, True
    if set(left) != set(right):
        return dict(passed=False, fields_differ=True)
    for key in left:
        a, b = np.asarray(left[key]), np.asarray(right[key])
        if a.shape != b.shape:
            return dict(passed=False, field=key, reason="shape")
        exact = exact and np.array_equal(a, b)
        if a.dtype.kind in "fc":
            errors[key] = float(np.max(np.abs(a - b))) if a.size else 0.0
            if not np.allclose(a, b, atol=1e-6, rtol=0):
                return dict(passed=False, field=key, max_error=errors[key])
        elif not np.array_equal(a, b):
            return dict(passed=False, field=key, reason="value_or_order")
    return dict(passed=True, bitwise_exact=bool(exact), float_atol=1e-6, errors=errors)


def main():
    import torch

    if not torch.backends.mps.is_available():
        raise RuntimeError("Real QA requires the evaluated MPS environment")
    guard = StorageGuard(ADOPTED / "storage")
    cases = read(ADOPTED / "smoke_cases.json")
    output = ADOPTED / "smoke_cli"
    if not list(output.glob("*.npz")):
        guard.check(64 * 1024**2)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH="src:scripts")
        subprocess.run(
            [
                sys.executable,
                "-u",
                "scripts/module3_current.py",
                *[c["image_path"] for c in cases],
                "--output",
                str(output),
            ],
            env=env,
            check=True,
        )
    predictor = JointQualityPredictor(STUDY, EXPERIMENT_CONFIG)
    predictor.teacher_root = ADOPTED / "runtime_teacher"
    results = []
    try:
        for case in cases:
            guard.check(64 * 1024**2)
            checksum = sha256_file(Path(case["image_path"]))
            if checksum != case["image_sha256"]:
                raise ValueError("Fixed QA image changed")
            path = output / (checksum + ".npz")
            expected = load_prediction(path)
            cli = read(path.with_suffix(".json"))
            if cli["selected_candidate"] != "C" or cli["gt_used"]:
                raise ValueError("Default CLI dispatched a different pipeline")
            actual, receipt = predictor.predict(case["image_path"])
            formal = compare(expected, actual)
            side = compare(
                load_prediction(output / cli["supplemental"]["path"]),
                predictor.last_supplemental,
            )
            result = dict(
                case,
                formal=formal,
                supplemental=side,
                actual_default_model_calls=cli["timing"]["actual_model_calls"],
                actual_reference_model_calls=receipt["actual_model_calls"],
                prediction_gt_used=False,
            )
            results.append(result)
            guard.atomic_json(ADOPTED / "smoke_progress.json", dict(cases=results))
            print(
                "ADOPTION_REAL_QA",
                case["image_id"],
                formal["passed"],
                side["passed"],
                flush=True,
            )
            if not formal["passed"] or not side["passed"]:
                raise ValueError("Real default and measured runtime differ")
        guard.atomic_json(
            ADOPTED / "smoke.json",
            dict(
                status="passed",
                images=len(results),
                cases=results,
                masks_and_order_exact=True,
                score_and_box_atol=1e-6,
                teacher_prompt_cache_shared_for_equivalence=True,
                cached_replay_is_not_counted_as_model_inference=True,
                free_bytes=guard.free(),
            ),
        )
    finally:
        predictor.close()


if __name__ == "__main__":
    main()
