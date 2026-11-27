"""Reproducible local scoring study; reserved confirmation images are never read."""

from __future__ import annotations

import gc
import importlib.metadata
import json
import os
import platform
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from multimodal_ecommerce.grounded_prompt import phrase_slots, select_winner
from multimodal_ecommerce.grounded_scoring import (
    CachedScoringPredictor,
    NativeSegmenter,
    RawDetector,
    aggregate,
    detections,
    validate_raw,
)
from multimodal_ecommerce.grounded_segmentation import (
    digest,
    dump,
    file_bundle_identity,
    gt_arrays,
    iter_rows,
    load_prediction,
    mapped_row,
)
from multimodal_ecommerce.instance_confusion import InstanceConfusion
from multimodal_ecommerce.sam3_adapter import probe_sam3
from multimodal_ecommerce.segmentation import sha256_file


def _read(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _immutable(path: Path, value: dict) -> None:
    if path.exists() and _read(path) != value:
        raise ValueError("Frozen scoring protocol changed: " + str(path))
    if not path.exists():
        dump(path, value)


@dataclass
class ScoringStudy:
    """Own an isolated study and retain the existing input/output contracts.

    Attributes:
        root: Artifact directory for this study only.
        config_path: Frozen experiment configuration.
    """

    root: Path
    config_path: Path
    _token_cache: dict = field(default_factory=dict, init=False)

    def _sources(self) -> list[Path]:
        names = [
            "grounded_scoring.py",
            "grounded_scoring_run.py",
            "grounded_scoring_report.py",
            "sam3_adapter.py",
            "grounded_prompt.py",
            "grounded_segmentation.py",
            "grounded_diagnostics.py",
            "instance_accumulator.py",
            "instance_confusion.py",
            "segmentation.py",
        ]
        return [
            *[Path("src/multimodal_ecommerce") / n for n in names],
            Path("scripts/module3_grounded_scoring.py"),
            Path("scripts/module3_grounded.py"),
            Path("scripts/module3_grounded_prompt.py"),
        ]

    def _tokens(self, family: str) -> tuple:
        from transformers import AutoTokenizer

        if family not in self._token_cache:
            config = _read(self.config_path)
            aliases = _read(config["prompt_config"])["candidates"][family]
            base = _read(config["base_config"])
            tokenizer = AutoTokenizer.from_pretrained(
                base["dino_path"], local_files_only=True
            )
            text, slots, ids = phrase_slots(tokenizer, aliases, 256)
            self._token_cache[family] = (aliases, text, slots, ids)
        return self._token_cache[family]

    def prepare(self) -> dict:
        """Freeze existing development inputs, source, references and model assets.

        Returns:
            Deterministic protocol without any confirmation-image inference.
        """
        from module3_grounded_prompt import check_rows, checked_predictions

        cfg = _read(self.config_path)
        base = _read(cfg["base_config"])
        if cfg["rules"] != dict(
            minimum_ap_gain=0.01, minimum_ap50_gain=0.0, maximum_class_drop=0.02
        ):
            raise ValueError("Agreed development gates changed")
        if set(cfg["references"]) != {"B0", "B2"}:
            raise ValueError("Only historical B0 and B2 are part of this control")
        if cfg["confirmation_allowed"] or cfg["sam3"]["enabled"]:
            raise ValueError("This round forbids confirmation and SAM 3 inference")
        if (
            cfg["candidates"] != {"S0": "B0", "S2": "B2"}
            or cfg["policy"] != "span_normalized"
            or cfg["positive_map_epsilon"] != 1e-6
        ):
            raise ValueError("Scoring experiment scope changed")
        rows = list(iter_rows(cfg["development_manifest"]))
        check_rows(rows)
        if len(rows) != 106:
            raise ValueError("Expected the same 106 development images")
        reserved = {r["image_id"] for r in iter_rows(cfg["reserved_manifest"])}
        if len(reserved) != 1000 or reserved & {r["image_id"] for r in rows}:
            raise ValueError("Reserved confirmation set overlaps development")
        historical = {}
        paths = [
            self.config_path,
            Path(cfg["base_config"]),
            Path(cfg["prompt_config"]),
            Path(cfg["development_manifest"]),
            Path(cfg["reserved_manifest"]),
            Path(cfg["historical_cases"]),
        ]
        for family, folder in cfg["references"].items():
            folder = Path(folder)
            protocol = _read(folder / "protocol.json")
            if protocol["identity"]["config"] != base:
                raise ValueError("Historical model configuration differs")
            if protocol["identity"]["prompt"] != self._tokens(family)[1]:
                raise ValueError("Historical prompt differs")
            records = checked_predictions(folder, Path(cfg["development_manifest"]))
            historical[family] = {
                r["image_id"]: r["prediction_sha256"] for r in records
            }
            paths += [folder / "protocol.json", Path(cfg["historical_metrics"][family])]
        reference_paths = sorted(
            p for p in (self.root / "references").iterdir() if p.is_file()
        )
        if len(reference_paths) < 6:
            raise ValueError("Missing pinned official reference files")
        sources = self._sources()
        spec = dict(
            schema_version=1,
            config=cfg,
            base_config=base,
            files={str(p): sha256_file(p) for p in paths + sources + reference_paths},
            source_sha256={str(p): sha256_file(p) for p in sources},
            historical_predictions=historical,
            papers=_read(self.root / "papers.json"),
            models={
                k: file_bundle_identity(base[k + "_path"]) for k in ("dino", "sam")
            },
            environment=dict(
                python=sys.version,
                platform=platform.platform(),
                packages={
                    n: importlib.metadata.version(n)
                    for n in ("torch", "torchvision", "transformers", "numpy", "timm")
                },
            ),
            protocol_kind="local_scoring_no_confirmation",
            test_used=False,
            training_performed=False,
        )
        _immutable(self.root / "protocol.json", spec)
        target = self.root / "subsets/development.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        data = Path(cfg["development_manifest"]).read_bytes()
        if target.exists() and target.read_bytes() != data:
            raise ValueError("Development list changed")
        if not target.exists():
            target.write_bytes(data)
        for p in sources + [self.config_path]:
            target = self.root / "source" / p
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(p, target)
            elif sha256_file(target) != sha256_file(p):
                raise ValueError("Source snapshot changed")
        dump(self.root / "sam3_readiness.json", probe_sam3(cfg["sam3"]))
        return spec

    def verify(self) -> dict:
        """Reject cache reuse after any frozen dependency or PDF changes.

        Returns:
            Verified protocol; no model is loaded.
        """
        spec = _read(self.root / "protocol.json")
        for path, expected in spec["files"].items():
            if sha256_file(Path(path)) != expected:
                raise ValueError("Frozen dependency changed: " + path)
        for paper in spec["papers"]:
            if sha256_file(Path(paper["path"])) != paper["sha256"]:
                raise ValueError("Reference PDF changed")
        if (
            sha256_file(self.root / "subsets/development.jsonl")
            != spec["files"][spec["config"]["development_manifest"]]
        ):
            raise ValueError("Copied development manifest changed")
        for key in ("dino", "sam"):
            if (
                file_bundle_identity(spec["base_config"][key + "_path"])
                != spec["models"][key]
            ):
                raise ValueError("Model identity changed")
        return spec

    def _raw_identity(self, spec: dict, family: str) -> dict:
        aliases, prompt, slots, ids = self._tokens(family)
        return dict(
            study_sha256=digest(spec),
            family=family,
            aliases=aliases,
            prompt=prompt,
            slots=slots,
            input_ids=ids,
            raw_format=1,
        )

    def _load_raw(self, spec: dict, family: str, row: dict) -> tuple:
        stem = row["image_id"].replace("/", "_")
        folder = self.root / "raw" / family / "predictions"
        meta = _read(folder / (stem + ".json"))
        key = digest(self._raw_identity(spec, family))
        if (
            meta["identity_sha256"] != key
            or meta["image_sha256"] != row["image_sha256"]
            or meta["annotation_sha256"] != row["annotation_sha256"]
        ):
            raise ValueError("Raw prediction identity changed")
        path = folder / (stem + ".npz")
        if sha256_file(path) != meta["raw_sha256"]:
            raise ValueError("Raw cache corrupted")
        with np.load(path, allow_pickle=False) as saved:
            raw = {k: saved[k] for k in saved.files}
        validate_raw(raw, self._tokens(family)[2])
        if raw["input_ids"].tolist() != self._tokens(family)[3]:
            raise ValueError("Raw token IDs differ")
        return raw, meta

    def _reference(self, spec: dict, family: str, row: dict) -> dict:
        name = row["image_id"].replace("/", "_") + ".npz"
        path = Path(spec["config"]["references"][family]) / "predictions" / name
        if sha256_file(path) != spec["historical_predictions"][family][row["image_id"]]:
            raise ValueError("Historical masks changed")
        return load_prediction(path)

    def _check_max(self, spec: dict, family: str, row: dict, raw: dict) -> dict:
        reference = self._reference(spec, family, row)
        pred = detections(
            raw,
            self._tokens(family)[0],
            self._tokens(family)[2],
            spec["base_config"],
            "max_token",
        )
        for key in ("labels", "alias_indices"):
            if not np.array_equal(pred[key], reference[key]):
                raise ValueError("Historical max replay failed: " + key)
        errors = {}
        for key in ("boxes", "scores", "alias_scores"):
            a, b = pred[key], reference[key]
            if a.shape != b.shape or not np.allclose(a, b, rtol=0, atol=1e-6):
                raise ValueError("Historical max replay failed: " + key)
            errors[key] = float(np.abs(a - b).max()) if a.size else 0.0
        return errors

    def _extract(self, spec: dict, family: str, rows: list) -> None:
        from multimodal_ecommerce.grounded_segmentation import verify_input

        folder = self.root / "raw" / family
        predictions = folder / "predictions"
        predictions.mkdir(parents=True, exist_ok=True)
        identity = self._raw_identity(spec, family)
        _immutable(folder / "protocol.json", identity)
        detector = None
        checks = []
        elapsed = []
        try:
            for i, row in enumerate(rows):
                verify_input(row)
                stem = row["image_id"].replace("/", "_")
                path = predictions / (stem + ".npz")
                if not path.with_suffix(".json").exists():
                    if detector is None:
                        detector = RawDetector(spec["base_config"], identity["aliases"])
                    raw, seconds = detector.predict(row["image_path"])
                    temp = path.with_suffix(".tmp.npz")
                    np.savez_compressed(temp, **raw)
                    os.replace(temp, path)
                    dump(
                        path.with_suffix(".json"),
                        dict(
                            image_id=row["image_id"],
                            image_sha256=row["image_sha256"],
                            annotation_sha256=row["annotation_sha256"],
                            identity_sha256=digest(identity),
                            raw_sha256=sha256_file(path),
                            detection_seconds=seconds,
                        ),
                    )
                raw, meta = self._load_raw(spec, family, row)
                checks.append(
                    dict(
                        image_id=row["image_id"],
                        errors=self._check_max(spec, family, row, raw),
                    )
                )
                elapsed.append(meta["detection_seconds"])
                if i == 4:
                    dump(
                        folder / "parity_first5.json",
                        dict(
                            status="passed", images=5, checks=checks.copy(), atol=1e-6
                        ),
                    )
                dump(
                    folder / "progress.json",
                    dict(
                        status="running",
                        completed=i + 1,
                        requested=len(rows),
                        last_image_id=row["image_id"],
                    ),
                )
                if (i + 1) % 10 == 0 or i in (0, 4):
                    print("RAW", family, i + 1, "/", len(rows), flush=True)
        finally:
            del detector
            gc.collect()
        dump(
            folder / "summary.json",
            dict(
                status="completed",
                images=len(rows),
                all_max_replays_passed=True,
                checks=checks,
                detection_seconds=sum(elapsed),
            ),
        )

    def _fixed(self, spec: dict, family: str, rows: list) -> None:
        from module3_grounded import bbox_overlaps

        conf = {
            p: InstanceConfusion(classes=3) for p in ("max_token", "span_normalized")
        }
        records = []
        for row in sorted(rows, key=lambda r: r["image_id"]):
            raw, _ = self._load_raw(spec, family, row)
            aliases, _, slots, _ = self._tokens(family)
            original = detections(raw, aliases, slots, spec["base_config"], "max_token")
            labels, _, boxes = gt_arrays(mapped_row(row))
            biou = bbox_overlaps(original["boxes"], boxes)
            changes = {}
            for policy in conf:
                _, classes, phrase, _ = aggregate(raw["logits"], slots, aliases, policy)
                selected = classes[original["query_ids"]]
                event = conf[policy].update(labels, selected, original["scores"], biou)
                changes[policy] = dict(
                    classes=selected.tolist(),
                    phrases=phrase[original["query_ids"]].tolist(),
                    events=event,
                )
            records.append(
                dict(
                    image_id=row["image_id"],
                    query_ids=original["query_ids"].tolist(),
                    **changes,
                )
            )
        result = {}
        for policy, acc in conf.items():
            value = acc.compute()
            matched = int(acc.matrix[1:, 1:].sum())
            value.update(
                matched_boxes=matched,
                matched_class_accuracy=(
                    (matched - value["wrong_class"]) / matched if matched else None
                ),
            )
            result[policy] = value
        dump(
            self.root / "fixed" / (family + ".json"),
            dict(
                status="completed",
                purpose="fixed_candidates_diagnostic_not_ap",
                geometry_and_order_unchanged=True,
                masks_unchanged=True,
                original_scores_used=True,
                metrics=result,
                records=records,
            ),
        )

    def _native_parity(self, spec: dict, rows: list) -> None:
        path = self.root / "native_parity.json"
        if path.exists():
            cached = _read(path)
            if (
                cached.get("study_sha256") != digest(spec)
                or cached.get("status") != "passed"
                or cached.get("mask_pixel_difference") != 0
                or cached.get("quality_max_error", 1) > 1e-6
            ):
                raise ValueError("Native parity receipt changed")
            return
        row = next(r for r in rows if len(self._reference(spec, "B0", r)["labels"]))
        ref = self._reference(spec, "B0", row)
        segmenter = NativeSegmenter(spec["base_config"])
        with Image.open(row["image_path"]) as im:
            image = im.convert("RGB")
        masks, quality, _ = segmenter.segment(image, ref["boxes"])
        if not np.array_equal(masks, ref["masks"]) or not np.allclose(
            quality, ref["sam_quality"], rtol=0, atol=1e-6
        ):
            raise ValueError("Native segmenter parity failed")
        dump(
            path,
            dict(
                status="passed",
                study_sha256=digest(spec),
                image_id=row["image_id"],
                instances=len(masks),
                mask_pixel_difference=0,
                quality_max_error=float(np.abs(quality - ref["sam_quality"]).max()),
            ),
        )
        del segmenter
        gc.collect()

    def _e2e(self, spec: dict, rows: list) -> dict:
        from module3_grounded_prompt import evaluate_cached, predict

        manifest = self.root / "subsets/development.jsonl"
        metrics = {}
        for family in ("B0", "B2"):
            metrics[family] = evaluate_cached(
                manifest,
                Path(spec["config"]["references"][family]),
                self.root / "development" / (family + "_evaluation"),
            )
            reference = _read(spec["config"]["historical_metrics"][family])
            if any(
                metrics[family][k] != reference[k]
                for k in ("mask_map", "mask_ap50", "per_class")
            ):
                raise ValueError("Historical evaluation changed")
        adapter_spec = dict(
            spec,
            config=dict(
                spec["config"],
                candidates={
                    s: self._tokens(f)[0]
                    for s, f in spec["config"]["candidates"].items()
                },
            ),
        )
        for candidate, family in spec["config"]["candidates"].items():
            self._stage("e2e_" + candidate)
            inputs = {}
            for row in rows:
                _, meta = self._load_raw(spec, family, row)
                inputs[row["image_path"]] = dict(
                    image_id=row["image_id"],
                    image_sha256=row["image_sha256"],
                    raw_sha256=meta["raw_sha256"],
                    reference_sha256=spec["historical_predictions"][family][
                        row["image_id"]
                    ],
                )
            settings = dict(
                base=spec["base_config"],
                raw=str(self.root / "raw" / family / "predictions"),
                reference=str(
                    Path(spec["config"]["references"][family]) / "predictions"
                ),
                slots=self._tokens(family)[2],
            )

            def _factory(base: dict, aliases: list) -> CachedScoringPredictor:
                return CachedScoringPredictor(
                    dict(settings, base=base), inputs, aliases
                )

            folder = self.root / "development" / candidate
            predict(adapter_spec, manifest, folder, candidate, _factory)
            metrics[candidate] = evaluate_cached(
                manifest,
                folder,
                self.root / "development" / (candidate + "_evaluation"),
            )
            self.report()
        return metrics

    def _stage(self, stage: str) -> None:
        dump(
            self.root / "state.json",
            dict(
                status="running",
                stage=stage,
                updated_unix=time.time(),
                default_candidate="B0",
                confirmation_inference_images=0,
                sam3_real_inference=False,
            ),
        )
        print("STAGE", stage, flush=True)

    def report(self) -> None:
        """Build the current report without inference or changing frozen results."""
        from multimodal_ecommerce.grounded_scoring_report import write_report

        write_report(self.root)

    def run(self) -> None:
        """Complete raw replay, isolated diagnostics and both 106-image candidates."""
        import torch

        if not (self.root / "protocol.json").exists():
            self.prepare()
        spec = self.verify()
        torch.set_num_threads(spec["base_config"]["threads"])
        rows = list(iter_rows(self.root / "subsets/development.jsonl"))
        try:
            for family in ("B0", "B2"):
                self._stage("raw_" + family)
                self._extract(spec, family, rows)
                self._stage("fixed_" + family)
                self._fixed(spec, family, rows)
            self._stage("native_segmenter_parity")
            self._native_parity(spec, rows)
            metrics = self._e2e(spec, rows)
            decision = select_winner(
                metrics["B0"],
                {c: metrics[c] for c in ("S0", "S2")},
                spec["config"]["rules"],
            )
            _immutable(
                self.root / "development_decision.json",
                dict(
                    decision,
                    development_only=True,
                    default_candidate="B0",
                    confirmation_deferred_until_sam3_comparison=True,
                ),
            )
            from multimodal_ecommerce.grounded_scoring_report import build_cases

            self._stage("fixed_cases")
            build_cases(self.root)
            self.verify()
            dump(
                self.root / "state.json",
                dict(
                    status="completed",
                    stage="finished",
                    development_candidate=decision["winner"],
                    default_candidate="B0",
                    confirmation_inference_images=0,
                    sam3_real_inference=False,
                    test_used=False,
                    training_performed=False,
                    github_uploaded=False,
                    completed_unix=time.time(),
                ),
            )
            self.report()
        except Exception as exc:
            state = _read(self.root / "state.json")
            dump(
                self.root / "state.json",
                dict(
                    state,
                    status="failed",
                    error_type=type(exc).__name__,
                    error=str(exc),
                ),
            )
            self.report()
            raise
