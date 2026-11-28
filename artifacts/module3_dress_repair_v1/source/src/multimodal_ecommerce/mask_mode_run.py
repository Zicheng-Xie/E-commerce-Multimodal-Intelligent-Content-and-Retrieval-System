"""Frozen and resumable two-stage mask-mode experiment; confirmation stays closed."""

from __future__ import annotations

import gc
import inspect
import json
import shutil
import time
from pathlib import Path

import numpy as np

from multimodal_ecommerce.grounded_segmentation import (
    ALIASES,
    digest,
    dump,
    file_bundle_identity,
    iter_rows,
    load_prediction,
)
from multimodal_ecommerce.mask_mode import (
    MODES,
    HistoricalModePredictor,
    PairedModePredictor,
    segment_modes,
    select_development,
)
from multimodal_ecommerce.segmentation import sha256_file


def _read(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _immutable(path: Path, value: dict) -> None:
    if path.exists() and _read(path) != value:
        raise ValueError("Frozen experiment changed: " + str(path))
    if not path.exists():
        dump(path, value)


class MaskModeStudy:
    """Keep experiment inputs, outputs and all effective mask modes independent."""

    def __init__(self, root: Path, config: Path) -> None:
        """Retain artifact and configuration locations.

        Args:
            root: Independent experiment artifact directory.
            config: Agreed immutable experiment configuration.
        """
        self.root, self.config = root, config

    def prepare(self) -> dict:
        """Freeze data, historical identities, source snapshots and model hashes.

        Returns:
            Immutable experiment protocol without any model inference.
        """
        from module3_grounded_prompt import check_rows, checked_predictions

        cfg = _read(self.config)
        base = _read(cfg["base_config"])
        if (
            cfg["mask_modes"] != MODES
            or cfg["confirmation_allowed"]
            or cfg["training_allowed"]
        ):
            raise ValueError("Agreed mask modes or execution boundaries changed")
        expected = dict(
            new_development_images=500,
            minimum_gt_per_class=20,
            selection_namespace="module3-mask-mode-v1:",
            minimum_mean_ap_gain=0.01,
            bootstrap_repetitions=200,
            bootstrap_seed=42,
            default_candidate="B0",
        )
        if (
            any(cfg[k] != v for k, v in expected.items())
            or base["device"] != "cpu"
            or base["threads"] != 2
        ):
            raise ValueError(
                "Frozen subset, gate, bootstrap or device settings changed"
            )
        historical = Path(cfg["historical_run"])
        old = _read(historical / "protocol.json")
        if old["identity"]["config"] != base:
            raise ValueError("Historical baseline settings differ")
        development = list(iter_rows(cfg["development_manifest"]))
        prior = list(iter_rows(cfg["historical_manifest"]))
        reserved = list(iter_rows(cfg["reserved_manifest"]))
        if [len(development), len(prior), len(reserved)] != [106, 5000, 1000]:
            raise ValueError("Existing list sizes differ")
        sets = [
            {r["image_id"] for r in rows} for rows in (development, prior, reserved)
        ]
        if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
            raise ValueError("Existing lists overlap")
        check_rows(development)
        selected = select_development(
            list(iter_rows(cfg["official_validation"])),
            development + prior + reserved,
            cfg,
        )
        check_rows(selected)
        target = self.root / "subsets"
        target.mkdir(parents=True, exist_ok=True)
        for name, rows in (("quick", development), ("development", selected)):
            data = (
                Path(cfg["development_manifest"]).read_bytes()
                if name == "quick"
                else "".join(
                    json.dumps(r, ensure_ascii=False) + "\n" for r in rows
                ).encode()
            )
            path = target / (name + ".jsonl")
            if path.exists() and path.read_bytes() != data:
                raise ValueError("Frozen subset changed")
            if not path.exists():
                path.write_bytes(data)
        receipts = checked_predictions(historical, Path(cfg["development_manifest"]))
        sources = [
            Path(inspect.getfile(MaskModeStudy)),
            Path(inspect.getfile(segment_modes)),
            Path("src/multimodal_ecommerce/mask_mode_report.py"),
            Path("src/multimodal_ecommerce/mask_mode_pairs.py"),
            Path("src/multimodal_ecommerce/mask_mode_analysis.py"),
            Path("scripts/module3_mask_mode.py"),
        ]
        sources += [
            Path("src/multimodal_ecommerce") / n
            for n in (
                "grounded_segmentation.py",
                "grounded_scoring.py",
                "grounded_prompt.py",
                "grounded_diagnostics.py",
                "instance_accumulator.py",
                "instance_confusion.py",
                "segmentation.py",
                "regression_metrics.py",
                "grounded_scoring_report.py",
            )
        ]
        sources += [
            Path("scripts/module3_grounded.py"),
            Path("scripts/module3_grounded_prompt.py"),
        ]
        files = sources + [
            self.config,
            Path(cfg["base_config"]),
            Path(cfg["official_validation"]),
            Path(cfg["development_manifest"]),
            Path(cfg["historical_manifest"]),
            Path(cfg["reserved_manifest"]),
            Path(cfg["historical_metrics"]),
            historical / "protocol.json",
            historical / "run_summary.json",
            target / "quick.jsonl",
            target / "development.jsonl",
        ]
        spec = dict(
            config=cfg,
            base_config=base,
            files={str(p): sha256_file(p) for p in files},
            historical_predictions={
                r["image_id"]: r["prediction_sha256"] for r in receipts
            },
            models={
                n: file_bundle_identity(base[n + "_path"]) for n in ("dino", "sam")
            },
            vendor_source={
                str(p): sha256_file(p)
                for p in sorted(Path(base["sam_source"]).rglob("*.py"))
            },
            purpose="mask_mode_development_only",
            test_used=False,
            training_performed=False,
            confirmation_inference_images=0,
        )
        _immutable(self.root / "protocol.json", spec)
        for p in sources + [self.config]:
            output = self.root / "source" / p
            output.parent.mkdir(parents=True, exist_ok=True)
            if not output.exists():
                shutil.copy2(p, output)
            elif sha256_file(output) != sha256_file(p):
                raise ValueError("Source snapshot changed")
        print("PREPARED", len(development), len(selected), flush=True)
        return spec

    def verify(self) -> dict:
        """Reject reuse when any frozen source, dataset, weight or vendor changes.

        Returns:
            Verified experiment protocol, without loading a model.
        """
        spec = _read(self.root / "protocol.json")
        for path, expected in spec["files"].items():
            if sha256_file(Path(path)) != expected:
                raise ValueError("Frozen dependency changed: " + path)
        for name, expected in spec["models"].items():
            if file_bundle_identity(spec["base_config"][name + "_path"]) != expected:
                raise ValueError("Model assets changed")
        if {
            str(p): sha256_file(p)
            for p in sorted(Path(spec["base_config"]["sam_source"]).rglob("*.py"))
        } != spec["vendor_source"]:
            raise ValueError("Native SAM source changed")
        parity = self.root / "parity.json"
        if parity.exists():
            receipt = _read(parity)
            if (
                receipt.get("study_sha256") != digest(spec)
                or receipt.get("status") != "passed"
            ):
                raise ValueError("Parity receipt identity differs")
            for relative, expected in receipt["files"].items():
                if sha256_file(self.root / relative) != expected:
                    raise ValueError("Parity prediction changed")
        for stage in ("quick", "development"):
            seal_path = self.root / stage / "seal.json"
            if seal_path.exists():
                seal = _read(seal_path)
                if seal["study_sha256"] != digest(spec):
                    raise ValueError("Stage output belongs to another study")
                for relative, expected in seal["files"].items():
                    if sha256_file(self.root / stage / relative) != expected:
                        raise ValueError(
                            "Committed stage output corrupted: " + relative
                        )
        return spec

    def _inputs(self, spec: dict) -> dict:
        values = {}
        for row in iter_rows(self.root / "subsets/quick.jsonl"):
            path = (
                Path(spec["config"]["historical_run"])
                / "predictions"
                / (row["image_id"].replace("/", "_") + ".npz")
            )
            values[row["image_path"]] = dict(
                image_sha256=row["image_sha256"],
                prediction_path=str(path),
                prediction_sha256=spec["historical_predictions"][row["image_id"]],
            )
        return values

    def _adapter_spec(self, spec: dict) -> dict:
        return dict(
            spec,
            source_sha256={p: h for p, h in spec["files"].items() if p.endswith(".py")},
            config=dict(
                spec["config"],
                candidates={c: [list(a) for a in ALIASES] for c in MODES},
            ),
        )

    def _parity(self, spec: dict) -> None:
        from module3_grounded_prompt import predict

        receipt = self.root / "parity.json"
        if receipt.exists():
            value = _read(receipt)
            if value.get("status") != "passed" or value.get("study_sha256") != digest(
                spec
            ):
                raise ValueError("Parity receipt changed")
            return
        rows = list(iter_rows(self.root / "subsets/quick.jsonl"))[:5]
        manifest = self.root / "subsets/parity.jsonl"
        manifest.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
        folder = self.root / "parity_B0"
        inputs = self._inputs(spec)
        predict(
            self._adapter_spec(spec),
            manifest,
            folder,
            "B0",
            lambda base, aliases: HistoricalModePredictor(base, inputs, MODES["B0"]),
        )
        checks = []
        for row in rows:
            stem = row["image_id"].replace("/", "_") + ".npz"
            actual = load_prediction(folder / "predictions" / stem)
            expected = load_prediction(
                Path(spec["config"]["historical_run"]) / "predictions" / stem
            )
            for key in ("labels", "alias_indices", "masks"):
                if not np.array_equal(actual[key], expected[key]):
                    raise ValueError("Baseline parity failed: " + key)
            errors = {}
            for key in ("boxes", "scores", "alias_scores", "sam_quality"):
                if not np.allclose(actual[key], expected[key], rtol=0, atol=1e-6):
                    raise ValueError("Baseline parity failed: " + key)
                errors[key] = (
                    float(np.max(np.abs(actual[key] - expected[key])))
                    if actual[key].size
                    else 0.0
                )
            checks.append(
                dict(image_id=row["image_id"], errors=errors, mask_pixel_difference=0)
            )
        dump(
            receipt,
            dict(
                status="passed",
                study_sha256=digest(spec),
                images=5,
                checks=checks,
                files={
                    str(p.relative_to(self.root)): sha256_file(p)
                    for p in [
                        manifest,
                        *sorted(q for q in folder.rglob("*") if q.is_file()),
                    ]
                },
            ),
        )

    def _quick(self, spec: dict) -> dict:
        from module3_grounded_prompt import predict

        manifest = self.root / "subsets/quick.jsonl"
        inputs = self._inputs(spec)
        predict(
            self._adapter_spec(spec),
            manifest,
            self.root / "quick/H1",
            "H1",
            lambda base, aliases: HistoricalModePredictor(base, inputs, MODES["H1"]),
        )
        return self._assess(spec, "quick", Path(spec["config"]["historical_run"]))

    def _paired(self, spec: dict) -> None:
        from multimodal_ecommerce.mask_mode_pairs import paired_run

        paired_run(self.root, spec, PairedModePredictor)

    def _assess(self, spec: dict, stage: str, baseline: Path) -> dict:
        from multimodal_ecommerce.mask_mode_analysis import assess_stage

        return assess_stage(self.root, spec, stage, baseline)

    def report(self) -> None:
        """Write a report from committed results without running inference."""
        from multimodal_ecommerce.mask_mode_report import write_report

        write_report(self.root)

    def run(self) -> None:
        """Run parity, the 106-image gate, and conditional 500-image development."""
        if not (self.root / "protocol.json").exists():
            self.prepare()
        spec = self.verify()
        try:
            for stage, operation in (
                ("parity", lambda: self._parity(spec)),
                ("quick", lambda: self._quick(spec)),
            ):
                dump(self.root / "state.json", dict(status="running", stage=stage))
                print("STAGE", stage, flush=True)
                operation()
                gc.collect()
            quick = _read(self.root / "quick/decision.json")
            if quick["quick_continue"]:
                dump(
                    self.root / "state.json",
                    dict(status="running", stage="development_500"),
                )
                print("STAGE development_500", flush=True)
                self._paired(spec)
                decision = self._assess(
                    spec, "development", self.root / "development/B0"
                )
            else:
                decision = quick
            self.verify()
            dump(
                self.root / "state.json",
                dict(
                    status="completed",
                    stage="finished",
                    quick_images=106,
                    development_images=500 if quick["quick_continue"] else 0,
                    development_candidate=(
                        "H1" if quick["quick_continue"] and decision["passed"] else None
                    ),
                    result=decision["status"],
                    default_candidate="B0",
                    confirmation_inference_images=0,
                    training_performed=False,
                    test_used=False,
                    github_uploaded=False,
                    completed_unix=time.time(),
                ),
            )
            self.report()
        except Exception as exc:
            dump(
                self.root / "state.json",
                dict(status="failed", error_type=type(exc).__name__, error=str(exc)),
            )
            self.report()
            raise
