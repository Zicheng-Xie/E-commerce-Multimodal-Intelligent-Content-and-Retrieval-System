"""Evaluate upper and lower scoring changes separately against the adopted B1."""

import argparse
from contextlib import contextmanager
import fcntl
from pathlib import Path
import time

import numpy as np

from module3_classwise_rank import train_rank
from module3_joint_data import load_cache
from module3_lower_confirmation_evaluation import replace_lower_overlaps
from module3_lower_selective import freeze
from module3_lower_selective_collect import paths
from module3_lower_selective_pipeline import baseline
from module3_semantic_v3_data import Data
from module3_upper_lower_data import feature_paths
from multimodal_ecommerce.classwise_quality import (
    apply_scores,
    lower_mask_features,
    quality_value,
)
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.joint_storage import StorageGuard, StorageReserveError
from multimodal_ecommerce.module3_lower_release import (
    CURRENT_DEFAULT,
    STUDY,
    load_release,
)
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.upper_lower_quality import fit, predict, targets

ROOT = Path("artifacts/module3_classwise_quality_v1")
ROLES = ("train", "calibration", "development", "formal", "confirmation")
METRICS = ("ap", "ap50", "ap75")
BRANCHES = {1: ("U-A", "U-B"), 2: ("L-A", "L-B")}
UPPER = Path("artifacts/module3_upper_lower_v1")
RESERVE = 28_000_000_000


def verified_npz(path, receipt_path, identity_key, identity):
    receipt = read(receipt_path)
    if receipt["identity"][identity_key] != identity or receipt[
        "sha256"
    ] != sha256_file(path):
        raise ValueError(f"Cached input changed: {path}")
    return np.load(path, allow_pickle=False)


def summarize(curves):
    return {
        cat: {k: values[k] for k in METRICS}
        for cat, values in curves["per_class"].items()
    }


def deltas(curves, reference, category):
    return {
        k: curves["per_class"][str(category)][k]
        - reference["per_class"][str(category)][k]
        for k in METRICS
    }


def improves(result):
    values = result.values()
    return min(values) >= 0.0 and max(values) > 0.0


def reaches_target(result):
    return result["ap"] >= 0.003 and result["ap75"] >= 0.003 and result["ap50"] >= 0


class Study:
    def __init__(self):
        self.release = load_release()
        self.guard = StorageGuard(ROOT / "storage")
        self.upper = read(UPPER / "protocol.json")
        self.config = read(STUDY / "protocol.json")["config"]
        self.execution = read(STUDY / "execution.json")
        self.data = Data()
        self.rows = {role: self.data.rows(role) for role in ROLES}
        self.reviewed = read(STUDY / "regression.json")
        self.settings = self.upper["config"]["quality"]
        self._records = {}
        manifest = {}
        seen_ids, seen_bytes = set(), set()
        for role, rows in self.rows.items():
            ids, checksums = (
                {row[key] for row in rows} for key in ("image_id", "image_sha256")
            )
            if (
                ids & seen_ids
                or checksums & seen_bytes
                or len(ids) != self.config["counts"][role]
            ):
                raise ValueError("Study cohorts overlap or have the wrong size")
            seen_ids |= ids
            seen_bytes |= checksums
            path = self.data.manifest(role)
            manifest[role] = dict(
                path=str(path), sha256=sha256_file(path), images=len(rows)
            )
        self.protocol = dict(
            baseline_sha256=sha256_file(CURRENT_DEFAULT),
            manifests=manifest,
            files={
                str(p): sha256_file(p)
                for p in (
                    Path(__file__),
                    Path("scripts/module3_classwise_rank.py"),
                    Path("src/multimodal_ecommerce/classwise_quality.py"),
                    Path("src/multimodal_ecommerce/upper_lower_quality.py"),
                    Path("src/multimodal_ecommerce/regression_metrics.py"),
                )
            },
            alpha=[0.0, 0.25, 0.50],
            training=self.settings,
            seeds=[42, 7],
            upper_quality_weights=[0.50, 0.25, 0.25],
            rank_weight=0.25,
            rank_minimum_iou_gap=0.20,
            rank_minimum_better_iou=0.50,
            train_hard_negative_weight=2.0,
            official_test_used=False,
            new_confirmation_used=False,
            reserve_bytes=25_000_000_000,
            early_pause_free_bytes=RESERVE,
        )
        freeze(ROOT / "protocol.json", self.protocol, self.guard)
        self.identity = digest(self.protocol)

    def close(self):
        self.data.close()

    def check_disk(self):
        if self.guard.check() < RESERVE:
            raise StorageReserveError("Pause at 28 GB to preserve the 25 GB reserve")

    def stage(self, stage, **values):
        self.check_disk()
        result = dict(stage=stage, free_bytes=self.guard.free(), **values)
        self.guard.atomic_json(ROOT / "progress.json", result)
        print(result, flush=True)

    def reference(self, role):
        result = baseline(self.config, role)
        manifest_ids = {row["image_id"] for row in self.rows[role]}
        if (
            len(result) != len(manifest_ids)
            or {row["image_id"] for row in result} != manifest_ids
        ):
            raise ValueError("Baseline rows differ from the frozen cohort")
        for row in result:
            with self.lower_cache(role, row["image_id"]) as lower:
                expected = np.flatnonzero(np.asarray(row["labels"]) == 2)
                if not np.array_equal(lower["ids"], expected) or not np.array_equal(
                    lower["gt_labels"], row["gt_labels"]
                ):
                    raise ValueError(
                        "B1 prediction slots differ from the frozen reference"
                    )
                row["mask_ious"] = replace_lower_overlaps(
                    row, expected, lower["B1"]
                ).tolist()
        curves = evaluate_curves(result, "mask_ious")
        if role in self.reviewed and curves != self.reviewed[role]["curves"]:
            raise ValueError("B1 reference does not reproduce its full AP curves")
        return result, curves

    def lower_cache(self, role, image_id):
        path, receipt = paths(STUDY, role, image_id)
        return verified_npz(path, receipt, "execution_id", digest(self.execution))

    def records(self, role):
        if role not in self._records:
            self._records[role] = {r["image_id"]: r for r in self.data.records(role)}
        return self._records[role]

    def features(self, role, selected_rows, cat, method, *, supervised=False):
        lookup = {v["image_id"]: v for v in self.rows[role]}
        chunks, indices, labels, weights = [], [], [], []
        for number, row in enumerate(selected_rows):
            if number % 100 == 0:
                self.check_disk()
            image_id = row["image_id"]
            path, marker = feature_paths(UPPER, role, image_id)
            with verified_npz(path, marker, "protocol_id", digest(self.upper)) as z:
                selected = z["labels"] == cat
                ids, x = z["ids"][selected], z["x"][selected]
                if "labels" in row and not np.array_equal(
                    ids, np.flatnonzero(np.asarray(row["labels"]) == cat)
                ):
                    raise ValueError("Quality feature slots differ from B1")
                if cat == 1 and supervised:
                    labels.append(z["y"][selected])
                    weights.append(z["hard"][selected])
            if cat == 2 and (supervised or method == "L-B"):
                with self.lower_cache(role, image_id) as z:
                    if not np.array_equal(ids, z["ids"]):
                        raise ValueError("B1 feature slots differ from G0")
                    if supervised:
                        y, hard = targets(z["B1"], z["gt_labels"], cat)
                        labels.append(y)
                        weights.append(hard)
                    if method == "L-B" and len(ids):
                        b1 = np.unpackbits(
                            z["mask_bits"], axis=-1, count=int(z["mask_shape"][-1])
                        ).astype(bool)
                if method == "L-B":
                    if len(ids):
                        metadata = lookup[image_id]
                        image_path = metadata["image_path"]
                        if sha256_file(Path(image_path)) != metadata["image_sha256"]:
                            raise ValueError("Feature image bytes changed")
                        old, _ = load_cache(
                            Path(self.config["source_study"]),
                            "C",
                            role,
                            self.records(role)[image_id],
                            self.execution["C_execution_id"],
                        )
                        g0 = old["branches"] == "G0"
                        x = lower_mask_features(
                            image_path,
                            x,
                            old["boxes"][g0][ids],
                            old["masks"][g0][ids],
                            b1,
                        )
                    else:
                        x = np.empty((0, 2606), np.float32)
            chunks.append(x)
            indices.append(ids)
        return (
            np.concatenate(chunks),
            indices,
            ((np.concatenate(labels), np.concatenate(weights)) if supervised else None),
        )

    def checkpoint(self, category, method, seed):
        if method == "U-A":
            return UPPER / "models/U2_42_class1.pt"
        path = ROOT / "models" / f"{method}_{seed}.pt"
        self.stage("train_quality", category=category, method=method, seed=seed)
        x, _, (y, hard) = self.features(
            "train", self.rows["train"], category, method, supervised=True
        )
        cal, _, (cy, _) = self.features(
            "calibration", self.rows["calibration"], category, method, supervised=True
        )
        if method == "U-B":
            train_rank(
                x,
                y,
                hard,
                cal,
                cy,
                self.settings,
                seed,
                self.identity,
                path,
                self.guard,
            )
        else:
            # Existing U2 architecture, loss, optimizer, hard weights and checkpoint selection.
            fit(
                x,
                y,
                hard,
                cal,
                cy,
                path,
                self.settings,
                seed,
                2.0,
                dict(protocol_id=self.identity, method=method),
                self.guard,
            )
        return path

    def updates(self, role, rows, category, method, checkpoint):
        x, ids, _ = self.features(role, rows, category, method)
        outputs = quality_value(predict(checkpoint, x), method)
        offsets = np.cumsum([len(i) for i in ids[:-1]])
        return list(zip(ids, np.split(outputs, offsets), strict=True))

    def evaluate(
        self, role, rows, reference, category, method, checkpoint, seed, alphas
    ):
        self.stage("evaluate_quality", role=role, method=method, seed=seed)
        binding = dict(
            protocol_id=self.identity,
            role=role,
            method=method,
            seed=seed,
            checkpoint=str(checkpoint),
            checkpoint_sha256=sha256_file(checkpoint),
            alphas=list(alphas),
            category=category,
        )
        path = (
            ROOT / "evaluation" / f"{role}_{method}_{seed}_{digest(binding)[:12]}.json"
        )
        if path.exists():
            result = read(path)
            if result["binding"] != binding:
                raise ValueError("Evaluation identity changed")
            return result["results"]
        updates = self.updates(role, rows, category, method, checkpoint)
        results = []
        for alpha in alphas:
            changed = [
                apply_scores(row, category, ids, values, alpha)
                for row, (ids, values) in zip(rows, updates, strict=True)
            ]
            curves = evaluate_curves(changed, "mask_ious")
            for row, out in zip(rows, changed, strict=True):
                protected = np.asarray(row["labels"]) != category
                if any(
                    row[key] is not out[key] for key in row if key != "scores"
                ) or not np.array_equal(
                    np.asarray(row["scores"])[protected],
                    np.asarray(out["scores"])[protected],
                ):
                    raise AssertionError("Unexpected prediction changes")
            if any(
                curves["per_class"][c] != reference["per_class"][c]
                for c in ("1", "2", "3")
                if c != str(category)
            ):
                raise AssertionError("Protected AP curves changed")
            delta = deltas(curves, reference, category)
            results.append(
                dict(
                    alpha=alpha,
                    delta=delta,
                    metrics=summarize(curves),
                    eligible=improves(delta),
                    meets_target=reaches_target(delta),
                    all_three_increase=min(delta.values()) > 0,
                    curve_hash=digest(curves),
                    protected_curves_exact=True,
                    changed_scores=sum(
                        int(
                            (
                                np.asarray(row["scores"]) != np.asarray(out["scores"])
                            ).sum()
                        )
                        for row, out in zip(rows, changed, strict=True)
                    ),
                )
            )
        freeze(
            path, dict(binding=binding, images=len(rows), results=results), self.guard
        )
        return results

    def select(self, category, calibration, development):
        path = ROOT / f"selection_{category}.json"
        if path.exists():
            selected = read(path)
            if selected["protocol_id"] != self.identity:
                raise ValueError("Frozen branch identity changed")
            if (
                selected.get("checkpoint")
                and sha256_file(Path(selected["checkpoint"]))
                != selected["checkpoint_sha256"]
            ):
                raise ValueError("Frozen branch weights changed")
            return selected
        rows, base = calibration
        trials = {}
        record = dict(
            protocol_id=self.identity,
            category=category,
            eligible=False,
            calibration_trials=trials,
        )
        for method in BRANCHES[category]:
            checkpoint = self.checkpoint(category, method, 42)
            comparison = self.evaluate(
                "calibration",
                rows,
                base,
                category,
                method,
                checkpoint,
                42,
                self.protocol["alpha"],
            )
            trials[method] = comparison
            eligible = [r for r in comparison if r["eligible"]]
            if not eligible:
                continue
            winner = max(
                eligible,
                key=lambda r: (
                    min(r["delta"].values()),
                    *(r["delta"][k] for k in METRICS),
                    -r["alpha"],
                ),
            )
            alpha = winner["alpha"]
            identity = dict(
                protocol_id=self.identity,
                method=method,
                category=category,
                alpha=alpha,
                seed=42,
                checkpoint=str(checkpoint),
                checkpoint_sha256=sha256_file(checkpoint),
            )
            freeze(ROOT / f"calibration_choice_{category}.json", identity, self.guard)
            dev = self.evaluate(
                "development", *development, category, method, checkpoint, 42, [alpha]
            )[0]
            record.update(identity, calibration=winner, development=dev)
            if dev["eligible"] and method != "U-A":
                repeat = self.checkpoint(category, method, 7)
                record["seed7"] = {
                    role: self.evaluate(
                        role, *cohort, category, method, repeat, 7, [alpha]
                    )[0]
                    for role, cohort in (
                        ("calibration", calibration),
                        ("development", development),
                    )
                }
            record["eligible"] = dev["eligible"] and all(
                x["eligible"] for x in record.get("seed7", {}).values()
            )
            break
        freeze(path, record, self.guard)
        return record

    def regress(self, selected):
        active = [v for v in selected if v["eligible"]]
        if not active:
            return {}
        freeze(
            ROOT / "frozen_candidates.json",
            dict(protocol_id=self.identity, branches=active),
            self.guard,
        )
        results = {}
        for role in ("formal", "confirmation"):
            self.stage("known_regression", role=role)
            rows, reference = self.reference(role)
            single = {}
            combined = rows
            for branch in active:
                cat = branch["category"]
                method = branch["method"]
                cp = Path(branch["checkpoint"])
                alpha = branch["alpha"]
                single[str(cat)] = self.evaluate(
                    role, rows, reference, cat, method, cp, 42, [alpha]
                )[0]
                updates = self.updates(role, rows, cat, method, cp)
                combined = [
                    apply_scores(row, cat, ids, values, alpha)
                    for row, (ids, values) in zip(combined, updates, strict=True)
                ]
            joint = evaluate_curves(combined, "mask_ious")
            for cat, result in single.items():
                if summarize(joint)[cat] != result["metrics"][cat]:
                    raise AssertionError(
                        "Composition differs from its single-class result"
                    )
            if joint["per_class"]["3"] != reference["per_class"]["3"]:
                raise AssertionError("Combined variant changed dress curves")
            results[role] = dict(
                images=len(rows),
                baseline=summarize(reference),
                branches=single,
                combined=summarize(joint),
                dress_curve_exact=True,
                new_model_calls=0,
            )
            freeze(ROOT / f"regression_{role}.json", results[role], self.guard)
        return results

    def run(self):
        t0 = time.perf_counter()
        self.stage("baseline")
        calibration = self.reference("calibration")
        development = self.reference("development")
        selected = [
            self.select(category, calibration, development) for category in (1, 2)
        ]
        results = self.regress(selected)
        passing = [
            branch["category"]
            for branch in selected
            if branch["eligible"]
            and all(
                cohort["branches"][str(branch["category"])]["eligible"]
                for cohort in results.values()
            )
        ]
        report = dict(
            protocol_id=self.identity,
            selection=selected,
            regression=results,
            passing=passing,
            elapsed_seconds=time.perf_counter() - t0,
            new_model_calls=0,
            baseline_release_sha256=sha256_file(CURRENT_DEFAULT),
        )
        self.guard.atomic_json(ROOT / "results.json", report)
        self.stage("score_experiment_complete", passing_categories=passing)
        return report


@contextmanager
def exclusive_run():
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run",))
    parser.parse_args()
    with exclusive_run():
        study = Study()
        try:
            study.run()
        finally:
            study.close()


if __name__ == "__main__":
    main()
