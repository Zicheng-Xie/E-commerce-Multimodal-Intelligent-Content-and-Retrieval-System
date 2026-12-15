"""Fixed real-image checks, separate from honestly labelled cached AP evaluation."""

import argparse
from pathlib import Path
import time

import numpy as np

from module3_semantic_v3_data import Data
from module3_upper_lower import prepare, progress, freeze
from module3_upper_lower_data import feature_paths
from module3_upper_lower_runtime import UpperLowerPredictor
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.upper_lower_quality import predict, rescore


def main(config_path):
    root, config, protocol, guard = prepare(config_path)
    data = Data()
    rows = sorted(data.rows("development"), key=lambda r: r["image_id"])[
        : config["runtime_smoke_images"]
    ]
    identity = [
        dict(image_id=r["image_id"], image_sha256=r["image_sha256"]) for r in rows
    ]
    freeze(root / "runtime" / "manifest.json", identity, guard)
    model = UpperLowerPredictor(root)
    results = []
    try:
        for i, row in enumerate(rows, 1):
            output_path = (
                root / "runtime" / (row["image_id"].replace("/", "_") + ".json")
            )
            if output_path.exists():
                saved = read(output_path)
                if saved["image_sha256"] != sha256_file(
                    Path(row["image_path"])
                ) or saved["candidate"] != read(root / "frozen_candidate.json"):
                    raise ValueError("Real check resume identity changed")
                if "cached_vs_real_score_max_abs_error" in saved:
                    results.append(saved)
                    continue
                # Keep the original receipt when adding an output-score audit.
                guard.atomic_json(
                    root / "runtime" / "feature_only_receipts" / output_path.name, saved
                )
            guard.check()
            start = time.perf_counter()
            result, receipt = model.predict(row["image_path"])
            base = model.last_baseline
            for key, value in base.items():
                if key == "scores":
                    continue
                if isinstance(value, np.ndarray):
                    if not np.array_equal(value, result[key]):
                        raise AssertionError("Real prediction field changed: " + key)
                elif value != result[key]:
                    raise AssertionError("Real metadata changed")
            d = np.asarray(base["labels"]) == 3
            if not np.array_equal(base["scores"][d], result["scores"][d]):
                raise AssertionError("Real dress score changed")
            features = model.last_features
            path, _ = feature_paths(root, "development", row["image_id"])
            with np.load(path, allow_pickle=False) as z:
                ids_equal = np.array_equal(z["ids"], features["ids"])
                difference = (
                    float(np.max(np.abs(z["x"] - features["x"]), initial=0))
                    if ids_equal
                    else None
                )
                quality = np.empty(len(z["ids"]), np.float32)
                for category in (1, 2):
                    part = z["labels"] == category
                    checkpoint = (
                        root
                        / "models"
                        / f"{model.frozen['variant']}_42_class{category}.pt"
                    )
                    quality[part] = predict(checkpoint, z["x"][part])[:, 0]
                if not ids_equal:
                    raise ValueError("Real candidate IDs differ from the scored cache")
                replay = rescore(base, z["ids"], quality, model.frozen["alphas"])
                score_difference = float(
                    np.max(np.abs(replay["scores"] - result["scores"]), initial=0)
                )
                blocks = {
                    name: float(
                        np.max(
                            np.abs(z["x"][:, start:end] - features["x"][:, start:end]),
                            initial=0,
                        )
                    )
                    for name, start, end in (
                        ("semantic", 0, 2304),
                        ("geometry", 2304, 2340),
                        ("mask_thumbnail", 2340, 2596),
                    )
                }
            # These small ROI arrays allow later audits without another encoder cache.
            guard.atomic_npz(
                output_path.with_suffix(".npz"),
                **features,
                labels=np.asarray(base["labels"]),
                baseline_scores=np.asarray(base["scores"]),
                candidate_scores=np.asarray(result["scores"]),
            )
            saved = dict(
                image_id=row["image_id"],
                image_sha256=sha256_file(Path(row["image_path"])),
                candidate=read(root / "frozen_candidate.json"),
                all_non_score_fields_exact=True,
                dress_scores_exact=True,
                instances=len(base["labels"]),
                feature_ids_exact=ids_equal,
                cached_vs_real_feature_max_abs_error=difference,
                cached_vs_real_feature_blocks=blocks,
                cached_vs_real_score_max_abs_error=score_difference,
                scores_match_at_1e6=score_difference <= 1e-6,
                feature_capture_sha256=sha256_file(output_path.with_suffix(".npz")),
                seconds=time.perf_counter() - start,
                receipt=receipt,
            )
            guard.atomic_json(output_path, saved)
            results.append(saved)
            progress(
                root,
                guard,
                "real_runtime_checks",
                completed=i,
                total=len(rows),
                image_id=row["image_id"],
                seconds=saved["seconds"],
                feature_max_abs_error=difference,
                score_max_abs_error=score_difference,
            )
        summary = dict(
            images=len(results),
            results=results,
            dress_exact=all(r["dress_scores_exact"] for r in results),
            all_non_score_fields_exact=all(
                r["all_non_score_fields_exact"] for r in results
            ),
            all_features_match=all(
                r["feature_ids_exact"]
                and r["cached_vs_real_feature_max_abs_error"] <= 1e-6
                for r in results
            ),
            all_scores_match=all(r["scores_match_at_1e6"] for r in results),
            real_base_inference=True,
            new_foundation_pass_for_scoring=False,
            free_bytes=guard.free(),
        )
        guard.atomic_json(root / "runtime_checks.json", summary)
        progress(
            root,
            guard,
            "complete",
            real_checked_images=len(results),
            mainline_changed=False,
            all_features_match=summary["all_features_match"],
            all_scores_match=summary["all_scores_match"],
        )
        return summary
    finally:
        model.close()
        data.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/module3_upper_lower_v1.json")
    )
    main(parser.parse_args().config)
