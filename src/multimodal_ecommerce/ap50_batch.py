"""Apply the adopted H1 scoring release to the unchanged historical 5000 images."""

from __future__ import annotations

import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

from multimodal_ecommerce.ap50_head import extract_features, rescore
from multimodal_ecommerce.grounded_segmentation import (
    digest,
    dump,
    iter_rows,
    resume_record,
    save_prediction,
    verify_input,
)
from multimodal_ecommerce.mask_mode import HistoricalModePredictor
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.segmentation_release import (
    load_heads,
    load_release,
    read_json,
)


def validate_formal(rows: list, reserved: list, training: list, count: int) -> None:
    """Check fixed official validation membership and train/holdout isolation.

    Args:
        rows: Unchanged historical records.
        reserved: Reserved confirmation records, for identity checks only.
        training: Previously fixed official train records.
        count: Required historical image count.
    """
    if len(rows) != count or len({r["image_id"] for r in rows}) != count:
        raise ValueError("Historical image count or uniqueness changed")
    if any(r["split"] != "validation" for r in rows):
        raise ValueError("Only historical official validation is allowed")
    ids = {r["image_id"] for r in rows}
    hashes = {r["image_sha256"] for r in rows}
    if ids & {r["image_id"] for r in reserved}:
        raise ValueError("Reserved confirmation IDs overlap")
    if hashes & {r["image_sha256"] for r in reserved + training}:
        raise ValueError("Train or reserved image bytes overlap")


class FormalApplication:
    """Resumable cached-detection application; no fitting or confirmation gate."""

    def __init__(self, root: Path, config: Path) -> None:
        """Retain the new output directory and fixed application configuration.

        Args:
            root: New application artifact directory.
            config: Frozen application configuration.
        """
        self.root, self.config = root, config

    def prepare(self) -> dict:
        """Freeze adopted weights, existing detections, source and the same 5000 IDs.

        Returns:
            Immutable application identity.
        """
        from module3_grounded_prompt import checked_predictions

        if (self.root / "protocol.json").exists():
            return self.verify()
        cfg = read_json(self.config)
        if (
            cfg["images"] != 5000
            or cfg["workers"] != 4
            or cfg["threads_per_worker"] != 2
            or cfg["mask_mode"] != "hq_only"
            or cfg["training_allowed"]
            or cfg["confirmation_allowed"]
            or cfg["test_allowed"]
        ):
            raise ValueError("Adopted application settings changed")
        release = load_release(Path(cfg["release"]))
        if release["selected_candidate"] != "H1_AP50":
            raise ValueError("Adopted score release required")
        manifest = Path(cfg["manifest"])
        rows = list(iter_rows(manifest))
        reserved = Path(
            "artifacts/module3_grounded_prompt_v1/subsets/confirmation.jsonl"
        )
        training = Path(release["training_artifacts"]) / "subsets/train.jsonl"
        validate_formal(
            rows, list(iter_rows(reserved)), list(iter_rows(training)), 5000
        )
        records = checked_predictions(Path(cfg["historical_predictions"]), manifest)
        sources = [
            Path("src/multimodal_ecommerce") / name
            for name in (
                "ap50_batch.py",
                "ap50_batch_report.py",
                "segmentation_release.py",
                "ap50_head.py",
                "mask_mode.py",
                "grounded_segmentation.py",
                "grounded_scoring.py",
                "regression_metrics.py",
                "instance_confusion.py",
            )
        ] + [
            Path("scripts/module3_ap50_formal.py"),
            Path("scripts/module3_selected.py"),
        ]
        files = sources + [
            self.config,
            Path(cfg["release"]),
            manifest,
            reserved,
            training,
        ]
        files += [
            Path(cfg["historical_predictions"]) / "protocol.json",
            Path(cfg["historical_predictions"]) / "run_summary.json",
            Path(cfg["historical_analysis"]) / "legacy_analysis.json",
            Path(cfg["historical_analysis"]) / "grounded_analysis.json",
        ]
        spec = dict(
            config=cfg,
            files={str(p): sha256_file(p) for p in files},
            historical_predictions={
                r["image_id"]: r["prediction_sha256"] for r in records
            },
            role="known_5000_diagnostic_application_not_independent_confirmation",
            adopted_candidate="H1_AP50",
            detector_reused=True,
            segmentation_recomputed="native HQ-only; original B0 masks never relabeled",
            small_heads_retrained=False,
            confirmation_images=0,
            test_used=False,
        )
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "formal.jsonl").write_bytes(manifest.read_bytes())
        for path in sources + [self.config, Path(cfg["release"])]:
            target = self.root / "source" / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        dump(self.root / "protocol.json", spec)
        self.report()
        return spec

    def verify(self) -> dict:
        """Reject changes to frozen inputs before any reuse or inference.

        Returns:
            Verified application identity.
        """
        spec = read_json(self.root / "protocol.json")
        for name, expected in spec["files"].items():
            if sha256_file(Path(name)) != expected:
                raise ValueError("Frozen 5000 application changed: " + name)
        if (
            sha256_file(self.root / "formal.jsonl")
            != spec["files"][spec["config"]["manifest"]]
        ):
            raise ValueError("Application image list changed")
        load_release(Path(spec["config"]["release"]))
        return spec

    def worker(self, shard: int) -> None:
        """Generate HQ-only masks and scores from image-only historical detections.

        Args:
            shard: Disjoint worker index in the frozen four-worker layout.
        """
        spec = self.verify()
        cfg, identity = spec["config"], digest(spec)
        if shard not in range(cfg["workers"]):
            raise ValueError("Invalid worker shard")
        rows = list(iter_rows(self.root / "formal.jsonl"))[shard :: cfg["workers"]]
        release = load_release(Path(cfg["release"]))
        heads = load_heads(release)
        inputs = {
            r["image_path"]: dict(
                image_sha256=r["image_sha256"],
                prediction_path=str(
                    Path(cfg["historical_predictions"])
                    / "predictions"
                    / (r["image_id"].replace("/", "_") + ".npz")
                ),
                prediction_sha256=spec["historical_predictions"][r["image_id"]],
            )
            for r in rows
        }
        state_path = self.root / f"worker_{shard}.json"
        model = None
        try:
            for index, row in enumerate(rows):
                verify_input(row)
                previous = resume_record(self.root / "predictions", row, identity)
                if previous is not None:
                    if (
                        previous["source_prediction_sha256"]
                        != spec["historical_predictions"][row["image_id"]]
                    ):
                        raise ValueError("Cached detector identity changed")
                else:
                    if model is None:
                        model = HistoricalModePredictor(
                            release["parent"]["base"], inputs, "hq_only"
                        )
                    start = time.perf_counter()
                    raw, timing = model.predict(row["image_path"])
                    prediction = rescore(
                        raw, extract_features(row["image_path"], raw), heads, 0.5
                    )
                    target = (
                        self.root
                        / "predictions"
                        / (row["image_id"].replace("/", "_") + ".npz")
                    )
                    target.parent.mkdir(parents=True, exist_ok=True)
                    save_prediction(target, prediction, (row["height"], row["width"]))
                    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    dump(
                        target.with_suffix(".json"),
                        dict(
                            image_id=row["image_id"],
                            identity_sha256=identity,
                            image_sha256=row["image_sha256"],
                            annotation_sha256=row["annotation_sha256"],
                            prediction_sha256=sha256_file(target),
                            source_prediction_sha256=spec["historical_predictions"][
                                row["image_id"]
                            ],
                            timing=dict(
                                timing, application_seconds=time.perf_counter() - start
                            ),
                            process_max_rss_bytes=int(
                                rss if sys.platform == "darwin" else rss * 1024
                            ),
                            gt_used_at_inference=False,
                            mask_mode="hq_only",
                            scoring_categories=[1, 2],
                        ),
                    )
                dump(
                    state_path,
                    dict(
                        status="running",
                        completed=index + 1,
                        requested=len(rows),
                        shard=shard,
                    ),
                )
                if (index + 1) % 25 == 0:
                    print("WORKER", shard, index + 1, "/", len(rows), flush=True)
            dump(
                state_path,
                dict(
                    status="completed",
                    completed=len(rows),
                    requested=len(rows),
                    shard=shard,
                ),
            )
        except Exception as exc:
            dump(state_path, dict(status="failed", shard=shard, error=str(exc)))
            raise

    def report(self) -> None:
        """Write current committed status without starting model work."""
        from multimodal_ecommerce.ap50_batch_report import write_report

        write_report(self.root)

    def run(self) -> None:
        """Apply adopted weights using four disjoint CPU shards, then evaluate."""
        from multimodal_ecommerce.ap50_batch_report import evaluate_application

        spec = self.prepare()
        cfg = spec["config"]
        processes, logs = [], []
        started = time.time()
        try:
            for shard in range(cfg["workers"]):
                log = (self.root / f"worker_{shard}.log").open("a")
                logs.append(log)
                command = [
                    sys.executable,
                    "scripts/module3_ap50_formal.py",
                    "worker",
                    "--shard",
                    str(shard),
                    "--config",
                    str(self.config),
                    "--output",
                    str(self.root),
                ]
                processes.append(
                    subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                )
            while True:
                completed = sum(
                    read_json(p).get("completed", 0)
                    for p in self.root.glob("worker_*.json")
                )
                dump(
                    self.root / "state.json",
                    dict(
                        status="running",
                        stage="hq_only_and_scoring",
                        completed=completed,
                        requested=5000,
                        workers=4,
                        threads_per_worker=2,
                        pids=[p.pid for p in processes],
                        elapsed_seconds=time.time() - started,
                        current_adopted="H1_AP50",
                        confirmation_images=0,
                        test_used=False,
                    ),
                )
                self.report()
                print("APPLIED", completed, "/ 5000", flush=True)
                codes = [p.poll() for p in processes]
                if any(code not in (None, 0) for code in codes):
                    raise RuntimeError(
                        "5000 application worker failed; inspect worker logs"
                    )
                if all(code == 0 for code in codes):
                    break
                time.sleep(20)
            dump(
                self.root / "state.json",
                dict(
                    status="running",
                    stage="evaluation",
                    completed=5000,
                    requested=5000,
                    current_adopted="H1_AP50",
                ),
            )
            evaluate_application(self.root, spec)
            self.verify()
            dump(
                self.root / "state.json",
                dict(
                    status="completed",
                    stage="finished",
                    completed=5000,
                    requested=5000,
                    workers=4,
                    threads_per_worker=2,
                    seconds_this_attempt=time.time() - started,
                    current_adopted="H1_AP50",
                    confirmation_images=0,
                    test_used=False,
                    training_repeated=False,
                    github_uploaded=False,
                ),
            )
            self.report()
        except Exception as exc:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
            dump(
                self.root / "state.json",
                dict(status="failed", error=str(exc), current_adopted="H1_AP50"),
            )
            self.report()
            raise
        finally:
            for process in processes:
                if process.poll() is None:
                    process.wait()
            for log in logs:
                log.close()
