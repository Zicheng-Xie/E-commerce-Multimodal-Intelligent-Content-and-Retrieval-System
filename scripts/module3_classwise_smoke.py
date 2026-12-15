"""Compare the scoring candidate with B1 on fixed real images."""

import argparse
from pathlib import Path

import numpy as np

from module3_classwise_predict import ClasswisePredictor
from module3_classwise_study import ROOT, UPPER
from module3_upper_lower_data import feature_paths
from multimodal_ecommerce.classwise_quality import quality_value
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.joint_storage import StorageGuard
from multimodal_ecommerce.module3_lower_release import ADOPTED
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.upper_lower_quality import predict


def run(config):
    manifest = read(ADOPTED / "smoke_manifest.json")
    guards = StorageGuard(ROOT / "storage")
    model = ClasswisePredictor(config)
    results = []
    try:
        for item in manifest:
            path = item["image_path"]
            if sha256_file(Path(path)) != item["image_sha256"]:
                raise ValueError("Regression smoke image changed")
            output, receipt = model.predict(path)
            base = model.last_baseline
            if any(output[k] is not v for k, v in base.items() if k != "scores"):
                raise AssertionError("Runtime changed a protected prediction field")
            protected = ~np.isin(base["labels"], list(model.heads))
            if not np.array_equal(
                output["scores"][protected], base["scores"][protected]
            ):
                raise AssertionError("Runtime changed a protected score")
            if model.last_supplemental is not model.base.last_supplemental:
                raise AssertionError("Runtime changed supplemental predictions")
            expected = base["scores"].copy()
            cached, cache_receipt = feature_paths(
                UPPER, "development", item["image_id"]
            )
            if sha256_file(cached) != read(cache_receipt)["sha256"]:
                raise ValueError("Smoke reference feature cache changed")
            with np.load(cached, allow_pickle=False) as features:
                for branch in model.config["branches"]:
                    category = branch["category"]
                    if branch["method"] == "L-B":
                        raise ValueError(
                            "Mask-aware branch requires its own smoke feature reader"
                        )
                    chosen = features["labels"] == category
                    ids = features["ids"][chosen]
                    if not np.array_equal(
                        ids, np.flatnonzero(base["labels"] == category)
                    ):
                        raise AssertionError(
                            "Live prediction order differs from the replay"
                        )
                    q = quality_value(
                        predict(model.heads[category], features["x"][chosen]),
                        branch["method"],
                    )
                    alpha = branch["alpha"]
                    expected[ids] = (1 - alpha) * base["scores"][ids] + alpha * q
            error = float(np.max(np.abs(output["scores"] - expected), initial=0))
            if error > 1e-6:
                raise AssertionError(
                    f"Live/replay score mismatch at {item['image_id']}: {error}"
                )
            results.append(
                dict(
                    image_id=item["image_id"],
                    score_error=error,
                    protected_output_exact=True,
                    native_calls=receipt["baseline"]["native_refinement"][
                        "actual_calls"
                    ],
                )
            )
            print(results[-1], flush=True)
    finally:
        model.close()
    guards.atomic_json(
        ROOT / f"{config.stem}_smoke.json",
        dict(
            images=len(results),
            checks=results,
            all_passed=True,
            config_sha256=sha256_file(config),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    run(parser.parse_args().config)
