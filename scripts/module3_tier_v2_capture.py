"""Collect new frozen-encoder views while preserving all adopted predictions."""

from collections import Counter
from pathlib import Path
import resource
import time

import numpy as np

from module3_dress_hard_capture import Forward, features, paths, receipt
from module3_dress_hard_data import ROOT as HARD_ROOT
from multimodal_ecommerce.dress_hard_verifier import example
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_protected_dual_study import load_dual_heads
from multimodal_ecommerce.dress_protected_study import atomic_npz
from multimodal_ecommerce.dress_visual_verifier import Verifier
from multimodal_ecommerce.grounded_segmentation import (
    digest,
    gt_arrays,
    iter_rows,
    load_prediction,
    mapped_row,
    save_prediction,
)
from multimodal_ecommerce.module3_conditional_release import load_conditional_release
from multimodal_ecommerce.module3_hard_release import CURRENT_HARD, load_hard_release
from multimodal_ecommerce.module3_hard_runtime import append_verified
from multimodal_ecommerce.segmentation import sha256_file

PRECISION = Path("artifacts/module3_dress_precision_v2")
CONFIG = Path("configs/module3_supplement_tiers_v2.json")
COUNTS = dict(
    calibration=1024,
    development=500,
    mining=3072,
    formal=5000,
    confirmation=1000,
    image_confirmation=2000,
    group_confirmation=341,
)
FRESH = ("image_confirmation", "group_confirmation")


class Study:
    """Bind cached inputs, frozen models and new per-region view receipts."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.params = read(CONFIG)
        self.release = load_hard_release()
        _, self.parent, _ = load_conditional_release()
        self.config = self.parent.config
        self.hard = Verifier.load(self.release["checkpoint"])
        self.fusion, self.fg = load_dual_heads(self.parent.reference)
        self._scorer = None
        self._rows = {}

    def prepare(self):
        sources = [
            Path(__file__),
            Path("scripts/module3_supplement_tiers_v2.py"),
            *[
                Path("src/multimodal_ecommerce") / name
                for name in (
                    "dress_supplement_tiers_v2.py",
                    "dress_tier_views_v2.py",
                    "module3_tier_v2_runtime.py",
                )
            ],
        ]
        inputs = [
            CURRENT_HARD,
            CONFIG,
            Path(self.release["checkpoint"]),
            PRECISION / "subsets/manifest.json",
            HARD_ROOT / "capture_protocol.json",
            PRECISION / "capture_protocol.json",
        ]
        inputs += [self.manifest(role) for role in COUNTS]
        value = dict(
            schema_version=1,
            config=self.params,
            images=COUNTS,
            source_sha256={str(p): sha256_file(p) for p in sources},
            input_sha256={str(p): sha256_file(p) for p in inputs},
            model_weight_updates=0,
            adoption="experiment_only",
            inference_gt_used=False,
        )
        path = self.root / "protocol.json"
        if path.exists() and read(path) != value:
            raise ValueError("Conditional-view protocol or input identity changed")
        if not path.exists():
            atomic_json(path, value)
        return value

    def manifest(self, role):
        if role not in COUNTS:
            raise ValueError("Unknown conditional-view cohort")
        source = PRECISION if role in ("mining", *FRESH) else HARD_ROOT
        return source / "subsets" / f"{role}.jsonl"

    def rows(self, role):
        if role not in self._rows:
            rows = list(iter_rows(self.manifest(role)))
            expected_split = (
                "train" if role in ("calibration", "mining") else "validation"
            )
            if (
                len(rows) != COUNTS[role]
                or len({r["image_id"] for r in rows}) != len(rows)
                or any(r["split"] != expected_split for r in rows)
            ):
                raise ValueError(
                    "Cohort differs from its official split or frozen count"
                )
            self._rows[role] = rows
        return self._rows[role]

    def _source(self, role):
        if role in FRESH:
            return self.root, digest(self.prepare())
        source = PRECISION if role == "mining" else HARD_ROOT
        return source, digest(read(source / "capture_protocol.json"))

    def _load(self, role, row):
        source, identity = self._source(role)
        marker = receipt(source, role, row, identity)
        if marker is None:
            raise ValueError("Missing frozen prediction " + row["image_id"])
        if sha256_file(Path(row["image_path"])) != row["image_sha256"]:
            raise ValueError("Input image bytes changed")
        pred_path, vector_path, _ = paths(source, role, row)
        prediction = load_prediction(pred_path)
        with np.load(vector_path, allow_pickle=False) as stored:
            vectors = {k: stored[k].copy() for k in stored.files}
        current, trace = append_verified(
            prediction,
            vectors["ids"],
            vectors["x"],
            vectors["scores"],
            self.hard,
            0.50,
            self.config["dress_dedup_iou"],
        )
        probabilities = {
            int(i): float(v[1]) for i, v in trace.items() if v[0] == "added"
        }
        positions = {int(i): j for j, i in enumerate(vectors["ids"])}
        support = {
            i: bool(
                np.any(vectors["probabilities"][positions[i]] >= vectors["thresholds"])
            )
            for i in probabilities
        }
        review = [i for i, p in probabilities.items() if p < 0.90 or not support[i]]
        return (
            prediction,
            vectors,
            current,
            probabilities,
            support,
            sorted(review),
            marker,
        )

    def _view_path(self, role, image_id, index):
        return self.root / "views" / role / image_id.replace("/", "_") / f"{index}.json"

    def _view(self, role, row, index, marker):
        path = self._view_path(role, row["image_id"], index)
        if not path.exists():
            return None
        value = read(path)
        if (
            value["identity"] != digest(self.prepare())
            or value["source_receipt_sha256"] != digest(marker)
            or value["image_id"] != row["image_id"]
            or value["native_index"] != index
        ):
            raise ValueError("Conditional-view cache identity changed")
        if (
            len(value["scores"]) != 3
            or not np.isfinite(value["scores"]).all()
            or any(not 0 <= p <= 1 for p in value["scores"])
        ):
            raise ValueError("Conditional-view cache has invalid scores")
        return value

    def catalog(self, role):
        self.prepare()
        output = []
        markers = {}
        for row in self.rows(role):
            _, _, _, probabilities, support, review, marker = self._load(role, row)
            markers[row["image_id"]] = marker
            output.append(
                dict(
                    image_id=row["image_id"],
                    probabilities=probabilities,
                    support=support,
                    review=review,
                    source_receipt_sha256=digest(marker),
                )
            )
        if role not in FRESH:
            source, _ = self._source(role)
            summary_path = source / (
                "mining_3072.json" if role == "mining" else f"{role}.json"
            )
            summary = read(summary_path)
            expected = summary.get("receipts_sha256", summary.get("receipt_sha256"))
            if digest([markers[r["image_id"]] for r in self.rows(role)]) != expected:
                raise ValueError(
                    "Complete source receipts differ from the frozen cohort"
                )
        return output

    def _get_scorer(self):
        if self._scorer is None:
            from multimodal_ecommerce.module3_tier_v2_runtime import TierV2Scorer

            self._scorer = TierV2Scorer(self.config, self.fusion, self.fg, self.hard)
        return self._scorer

    def _capture_one(self, role, row, index, verify_v0=False):
        _, vectors, current, probabilities, _, review, marker = self._load(role, row)
        if index not in review:
            raise ValueError(
                "Only triggered, already selected supplements may be reviewed"
            )
        existing = self._view(role, row, index, marker)
        if existing is not None and (not verify_v0 or existing["v0_checked"]):
            return existing
        native = len(current["labels"]) - int(current["is_supplement"].sum())
        geometry = np.zeros((native, 36), dtype=np.float32)
        geometry[vectors["ids"]] = vectors["x"][:, :36]
        started = time.perf_counter()
        result = self._get_scorer().score_views(
            row["image_path"],
            current,
            np.asarray([index]),
            geometry,
            include_v0=verify_v0,
        )
        scores = np.asarray(result, dtype=np.float64).reshape(1, -1)[0]
        if verify_v0:
            error = abs(float(scores[0]) - probabilities[index])
            if error > self.params["v0_absolute_tolerance"]:
                raise ValueError("V0 differs from frozen features " + row["image_id"])
            new_scores = scores[1:]
        else:
            error, new_scores = None, scores
        value = dict(
            identity=digest(self.prepare()),
            image_id=row["image_id"],
            native_index=index,
            scores=[probabilities[index], *map(float, new_scores)],
            source_receipt_sha256=digest(marker),
            v0_checked=verify_v0,
            v0_absolute_error=error,
            inference_gt_used=False,
            calls=dict(dino=0, sam=0, view_encoder_batches=6 if verify_v0 else 4),
            seconds=time.perf_counter() - started,
            max_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        atomic_json(self._view_path(role, row["image_id"], index), value)
        return value

    def pilot(self, limit=20):
        candidates = []
        lookup = {}
        for role in ("calibration", "mining", "development"):
            lookup[role] = {r["image_id"]: r for r in self.rows(role)}
            candidates.extend(
                (v["image_id"], index, role)
                for v in self.catalog(role)
                for index in v["review"]
            )
        selected = sorted(candidates)[:limit]
        if len(selected) != limit:
            raise ValueError("Not enough triggered candidates for the approved pilot")
        records = [
            self._capture_one(role, lookup[role][image_id], index, verify_v0=True)
            for image_id, index, role in selected
        ]
        result = dict(
            candidates=len(records),
            identity=digest(self.prepare()),
            records=records,
            maximum_v0_error=max(r["v0_absolute_error"] for r in records),
            seconds=sum(r["seconds"] for r in records),
            max_rss=max(r["max_rss"] for r in records),
        )
        atomic_json(self.root / "pilot.json", result)
        print(
            "PILOT",
            len(records),
            result["seconds"],
            result["maximum_v0_error"],
            flush=True,
        )
        return result

    def _capture_fresh(self, role):
        gate = read(self.root / "historical_gate.json")
        if (
            not gate["passed"]
            or not read(self.root / "decision.json")["winner"]
            or gate["decision_sha256"] != sha256_file(self.root / "decision.json")
            or any(sha256_file(self.root / p) != h for p, h in gate["evidence"].items())
        ):
            raise ValueError(
                "Fresh confirmation requires frozen passing historical gates"
            )
        identity = digest(self.prepare())
        forward = None
        try:
            for row in self.rows(role):
                if receipt(self.root, role, row, identity) is not None:
                    continue
                if forward is None:
                    forward = Forward()
                started = time.perf_counter()
                if sha256_file(Path(row["image_path"])) != row["image_sha256"]:
                    raise ValueError("Fresh image bytes changed")
                item, embeddings, pred, rec = forward.predict(
                    {"image_path": row["image_path"]}
                )
                infer = forward.predictor.infer
                pred_path, vector_path, marker = paths(self.root, role, row)
                pred_path.parent.mkdir(parents=True, exist_ok=True)
                save_prediction(pred_path, pred, (row["height"], row["width"]))
                atomic_npz(
                    vector_path,
                    ids=item.indices,
                    scores=item.scores,
                    x=features(item, embeddings),
                    probabilities=item.probabilities,
                    thresholds=[infer.fusion_model.threshold, infer.fg_model.threshold],
                )
                calls = dict(
                    rec["baseline_calls"],
                    lora_decode=rec["conditional_lora"]["decoder_batches"],
                )
                if calls["dino"] != 1:
                    raise ValueError(
                        "Fresh confirmation requires real detector forward"
                    )
                atomic_json(
                    marker,
                    dict(
                        identity=identity,
                        role=role,
                        image_id=row["image_id"],
                        image_sha256=row["image_sha256"],
                        gt_at_inference=False,
                        reused=False,
                        calls=calls,
                        prediction_sha256=sha256_file(pred_path),
                        features_sha256=sha256_file(vector_path),
                        seconds=time.perf_counter() - started,
                    ),
                )
        finally:
            if forward is not None:
                forward.close()

    def capture(self, role, limit=None):
        if limit is not None:
            raise ValueError(
                "Use pilot() to limit candidate capture; complete cohorts stay frozen"
            )
        if role in FRESH:
            self._capture_fresh(role)
        catalog = self.catalog(role)
        lookup = {r["image_id"]: r for r in self.rows(role)}
        started = time.perf_counter()
        counts = Counter()
        errors = []
        records = []
        for entry in catalog:
            for index in entry["review"]:
                row = lookup[entry["image_id"]]
                try:
                    _, identity = self._source(role)
                    marker = receipt(self._source(role)[0], role, row, identity)
                    before = self._view(role, row, index, marker)
                    value = self._capture_one(role, row, index)
                    counts["reused" if before else "new"] += 1
                    records.append(value)
                except (ValueError, RuntimeError, OSError) as error:
                    errors.append(
                        dict(
                            image_id=row["image_id"],
                            native_index=index,
                            error=str(error),
                            error_type=type(error).__name__,
                        )
                    )
        result = dict(
            role=role,
            images=len(catalog),
            triggered=len(records) + len(errors),
            source_selected=sum(len(v["probabilities"]) for v in catalog),
            records_sha256=digest(records),
            identity=digest(self.prepare()),
            errors=errors,
            view_failures=len(errors),
            **counts,
            elapsed_this_resume_seconds=time.perf_counter() - started,
            summed_view_seconds=sum(r["seconds"] for r in records),
        )
        summary = self.root / f"{role}_views.json"
        if summary.exists():
            previous = read(summary)
            stable = (
                "role",
                "images",
                "triggered",
                "source_selected",
                "records_sha256",
                "identity",
            )
            if (
                any(previous[key] != result[key] for key in stable)
                and not previous["view_failures"]
            ):
                raise ValueError("Completed conditional-view capture changed")
            if not previous["view_failures"] and not errors:
                return previous
        atomic_json(summary, result)
        print("VIEWS", role, result["triggered"], "failures", len(errors), flush=True)
        return result

    def records(self, role):
        for row in sorted(self.rows(role), key=lambda r: r["image_id"]):
            prediction, vectors, current, probabilities, support, review, marker = (
                self._load(role, row)
            )
            # Annotation parsing is confined to evaluation after model evidence exists.
            item = example(
                row["image_id"],
                prediction,
                vectors,
                gt_arrays(mapped_row(row)),
                self.config,
            )
            view_scores, errors = {}, []
            for index in review:
                value = self._view(role, row, index, marker)
                if value is None:
                    errors.append(index)
                else:
                    view_scores[index] = value["scores"]
            metadata = dict(
                image_id=row["image_id"],
                row=row,
                view_failures=len(errors),
                errors=errors,
                source_receipt_sha256=digest(marker),
            )
            yield item, current, probabilities, support, view_scores, metadata

    def close(self):
        if self._scorer is not None:
            self._scorer.close()
            self._scorer = None
