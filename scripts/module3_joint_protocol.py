"""Immutable data/history contracts and local wall-time accounting for joint quality.

This module never selects from the known 5000/1000 regression outcomes, launches
models, rents a server, or changes the adopted release.
"""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import math
from pathlib import Path
import time

from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.segmentation import sha256_file

COUNTS = dict(
    train=2048, calibration=1024, development=500, formal=5000, confirmation=1000
)
METRICS = ("ap", "ap50", "ap75")
THRESHOLDS = (0.5, 0.7, 0.85)
PHASE_HOURS = dict(setup=2, features=6, training=8, develop=2, regression=5, reserve=1)
REFERENCE_STUDIES = (
    "module3_semantic_tiers_v3",
    "module3_semantic_expanded_regression_v1",
    "module3_semantic_stability_v1",
    "module3_supplement_tiers_v1",
    "module3_supplement_tiers_v2",
)


def freeze_json(path, value):
    """Write once, refusing changes on resume rather than replacing evidence."""
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError("Frozen joint experiment identity changed: " + str(path))
    else:
        atomic_json(path, value)
    return value


def _load_release(path):
    from module3_semantic_expanded_adoption import _release

    return _release(Path(path))


def _new_data(path):
    from module3_semantic_v3_data import Data

    return Data(path)


def _verify_hashes(values):
    for filename, expected in values.items():
        path = Path(filename)
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError("Frozen input bytes changed: " + filename)


def _cohorts(data, verify_images=True):
    result, all_ids, all_bytes = {}, set(), set()
    group_sets = {}
    for role, count in COUNTS.items():
        rows = data.rows(role)
        expected_split = "train" if role in ("train", "calibration") else "validation"
        ids, hashes = [r["image_id"] for r in rows], [r["image_sha256"] for r in rows]
        if (
            len(rows) != count
            or len(set(ids)) != count
            or len(set(hashes)) != count
            or any(
                row["split"] != expected_split
                or not row["image_id"].startswith(expected_split + "/")
                for row in rows
            )
        ):
            raise ValueError("Original official split/count differs: " + role)
        if all_ids.intersection(ids) or all_bytes.intersection(hashes):
            raise ValueError("Image IDs or image bytes cross experiment cohorts")
        all_ids.update(ids)
        all_bytes.update(hashes)
        if verify_images:
            for row in rows:
                if sha256_file(Path(row["image_path"])) != row["image_sha256"]:
                    raise ValueError("Image bytes differ: " + row["image_id"])
        groups = {str(r["pair_id"]) for r in rows if r.get("pair_id") is not None}
        if role in ("train", "calibration"):
            if any(r.get("pair_id") is None for r in rows):
                raise ValueError("Training-group separation requires explicit pair_id")
            group_sets[role] = groups
        result[role] = dict(
            images=count,
            split=expected_split,
            manifest=str(data.manifest(role)),
            manifest_sha256=sha256_file(data.manifest(role)),
            image_identity_sha256=digest(sorted(zip(ids, hashes, strict=True))),
            unique_product_groups=len(groups),
            group_scope=expected_split,
        )
    if group_sets["train"] & group_sets["calibration"]:
        raise ValueError("Training/calibration product groups overlap")
    return result


def _safe_result(value, _name):
    # Eligibility follows evidence metadata, not a candidate's chosen name.
    # An innocent name must not hide an oracle, and names such as "oracle_free"
    # must not erase otherwise valid real-model evidence.
    curves = value.get("curves", {})
    return (
        bool(curves.get("per_class"))
        and curves.get("gt_assisted") is False
        and curves.get("variant") == "baseline"
        and curves.get("purpose", "end_to_end_replay") == "end_to_end_replay"
        and value.get("gt_assisted") is not True
    )


def _references(config, role):
    custom = config.get("historical_sources", {}).get(role)
    if custom is not None:
        return [Path(p) for p in custom]
    values = [Path("artifacts") / name / f"{role}.json" for name in REFERENCE_STUDIES]
    if role in ("calibration", "development"):
        values.append(
            Path(config.get("source_study", "artifacts/module3_semantic_tiers_v3"))
            / f"{role}_expanded.json"
        )
    return [p for p in values if p.is_file()]


def _manifest_proof(path, result, cohort, files):
    """Require a pinned manifest directly or through its pinned catalog marker."""
    identity = result.get("identity", {})
    dictionaries = [identity.get("inputs", {}), identity.get("input_sha256", {})]
    protocol_path = path.parent / "protocol.json"
    if protocol_path.exists():
        protocol = read(protocol_path)
        protocol_id = identity.get("protocol_sha256", identity.get("protocol"))
        if protocol_id is not None and protocol_id != digest(protocol):
            # V2 separates the capture protocol from its evaluation protocol.
            # Verify the entire explicit link instead of assuming every result
            # hashes the neighbouring protocol.json directly.
            evaluation_path = path.parent / "evaluation_identity.json"
            if not evaluation_path.is_file():
                raise ValueError("Historical protocol linkage changed: " + str(path))
            evaluation = read(evaluation_path)
            capture = result.get("capture")
            if (
                digest(evaluation) != protocol_id
                or evaluation.get("capture_identity") != digest(protocol)
                or not isinstance(capture, dict)
                or identity.get("capture") != digest(capture)
                or capture.get("identity") != digest(protocol)
                or capture.get("role") != result["role"]
                or capture.get("images") != cohort["images"]
            ):
                raise ValueError(
                    "Historical evaluation/capture linkage changed: " + str(path)
                )
            files[str(evaluation_path)] = sha256_file(evaluation_path)
        dictionaries += [
            protocol.get("input_sha256", {}),
            protocol.get("source_manifests", {}),
        ]
        files[str(protocol_path)] = sha256_file(protocol_path)
    proven = False
    for entries in dictionaries:
        for filename, checksum in entries.items():
            p = Path(filename)
            if p.resolve() == Path(cohort["manifest"]).resolve():
                if checksum != cohort["manifest_sha256"] or sha256_file(p) != checksum:
                    raise ValueError("Historical cohort manifest changed: " + str(path))
                proven = True
            if p.name == f"{result['role']}.json" and p.parent.name == "catalog":
                if not p.is_file() or sha256_file(p) != checksum:
                    raise ValueError("Historical catalog linkage changed: " + str(path))
                marker = read(p)
                if (
                    marker.get("identity", {}).get("manifest_sha256")
                    != cohort["manifest_sha256"]
                ):
                    raise ValueError(
                        "Historical catalog uses different images: " + str(path)
                    )
                files[str(p)] = checksum
                proven = True
    if not proven:
        raise ValueError(
            "No same-manifest provenance for historical result: " + str(path)
        )


def historical_envelope(config, role, cohort):
    """Freeze maxima from real complete named versions; never count GT oracles."""
    candidates, files, parent, expanded_precision = [], {}, None, None
    for path in _references(config, role):
        result = read(path)
        if result.get("role") != role or result.get("images") != cohort["images"]:
            raise ValueError("Historical result count/split differs: " + str(path))
        _manifest_proof(path, result, cohort, files)
        baseline = result.get("baseline", {})
        if not _safe_result(baseline, "parent"):
            raise ValueError("Historical baseline is not a deployable curve")
        curves = baseline["curves"]
        if parent is not None and parent["per_class"] != curves["per_class"]:
            raise ValueError("Historical HARD controls differ: " + str(path))
        parent = curves
        candidates.append((path, "HARD0.50", baseline))
        for name, value in result.get("candidates", {}).items():
            if not _safe_result(value, name):
                continue
            if value.get("images", cohort["images"]) != cohort["images"]:
                raise ValueError("Historical candidate is partial: " + name)
            candidates.append((path, name, value))
            if name == "expanded_2":
                expanded_precision = float(value["supplements"]["precision"])
        files[str(path)] = sha256_file(path)
        if result.get("replay_sha256"):
            replay = path.with_suffix(".replay.jsonl")
            if not replay.exists() or sha256_file(replay) != result["replay_sha256"]:
                raise ValueError("Historical replay changed: " + str(path))
            files[str(replay)] = result["replay_sha256"]
    if parent is None or expanded_precision is None:
        raise ValueError(
            "Both HARD baseline and expanded_2 history are required: " + role
        )
    dress, winners = {}, {}
    for metric in METRICS:
        best = max(candidates, key=lambda row: _metric(row[2], metric))
        dress[metric] = _metric(best[2], metric)
        winners[metric] = dict(path=str(best[0]), candidate=best[1])
    return (
        dict(
            dress=dress,
            winners=winners,
            parent_curves=parent,
            expanded_precision=expanded_precision,
            sources=sorted({str(row[0]) for row in candidates}),
        ),
        files,
    )


def prepare_protocol(root, config_path):
    """Verify the adopted release, all original images and same-image history."""
    root, config_path = Path(root), Path(config_path)
    config = read(config_path)
    if (
        config.get("device", "cpu") not in ("cpu", "mps", "auto", "local")
        or config.get("allow_cloud") is True
        or config.get("cuda_allowed") is True
        or config.get("external_gpu_allowed") is True
    ):
        raise ValueError("The revised experiment permits only local CPU/MPS execution")
    policy = config.get("device_policy", {})
    if (
        policy.get("sam", "cpu") not in ("cpu", "mps", "benchmark_cpu_mps")
        or policy.get("semantic", "cpu") not in ("cpu", "mps")
        or policy.get("quality", "cpu") not in ("cpu", "mps")
        or config.get("quality", {}).get("device", "cpu") not in ("cpu", "mps")
    ):
        raise ValueError("Every stage must explicitly use local CPU/MPS")
    if "counts" in config and config["counts"] != COUNTS:
        raise ValueError("Configuration must preserve all five original cohorts")
    if tuple(config.get("admission_thresholds", THRESHOLDS)) != THRESHOLDS:
        raise ValueError("Only the three frozen admission thresholds are permitted")
    if config.get("automatic_adoption", False) or config.get(
        "official_test_used", False
    ):
        raise ValueError("Test use and automatic release adoption are not authorized")
    current = Path(
        config.get("current_release", "configs/module3_selected_semantic_tiers.json")
    )
    _load_release(current)
    data = _new_data(config.get("source_study", "artifacts/module3_semantic_tiers_v3"))
    try:
        cohorts = _cohorts(data)
        files = {
            str(config_path): sha256_file(config_path),
            str(current): sha256_file(current),
        }
        # A source list is explicit: absent sources cannot silently disappear from a freeze.
        sources = [Path(__file__), *(Path(p) for p in config.get("source_files", []))]
        for source in sources:
            if not source.is_file():
                raise ValueError("Missing implementation source: " + str(source))
            name = (
                str(source.relative_to(Path.cwd()))
                if source.is_absolute() and source.is_relative_to(Path.cwd())
                else str(source)
            )
            files[name] = sha256_file(source)
        # The caller can supply exact local model assets; missing requested
        # checkpoints cannot be silently ignored by the protocol freeze.
        for filename in config.get("model_files", []):
            model_path = Path(filename)
            if not model_path.is_file():
                raise ValueError("Missing model asset: " + filename)
            files[str(model_path)] = sha256_file(model_path)
        histories = {}
        for role, cohort in cohorts.items():
            files[cohort["manifest"]] = cohort["manifest_sha256"]
            if role != "train":
                histories[role], extra = historical_envelope(config, role, cohort)
                files.update(extra)
        value = dict(
            schema_version=1,
            config=config,
            config_path=str(config_path),
            cohorts=cohorts,
            historical_envelopes=histories,
            input_sha256=files,
            selection_roles=["calibration", "development"],
            regression_roles=["formal", "confirmation"],
            regression_is_previously_exposed=True,
            inference_gt_used=False,
            official_test_used=False,
            default_change_allowed=False,
            compute_scope="local_cpu_or_mps_only",
            budget_kind="local_elapsed_wall_seconds",
            total_local_budget_seconds=float(config.get("local_budget_hours", 24))
            * 3600,
            cloud_gpu_requested=False,
            actual_cuda_seconds=0,
        )
        freeze_json(root / "protocol.json", value)
        return value, config
    finally:
        data.close()


def validate_protocol(root, config_path=None, *, verify_images=True):
    value = read(Path(root) / "protocol.json")
    if (
        config_path is not None
        and Path(config_path).resolve() != Path(value["config_path"]).resolve()
    ):
        raise ValueError("Resume configuration path differs")
    _verify_hashes(value["input_sha256"])
    _load_release(
        Path(
            value["config"].get(
                "current_release", "configs/module3_selected_semantic_tiers.json"
            )
        )
    )
    data = _new_data(
        value["config"].get("source_study", "artifacts/module3_semantic_tiers_v3")
    )
    try:
        if _cohorts(data, verify_images=verify_images) != value["cohorts"]:
            raise ValueError("Frozen cohort metadata changed")
    finally:
        data.close()
    return value


class BudgetExceeded(RuntimeError):
    """Actual local compute time was recorded and the frozen limit was reached."""


class BudgetLedger:
    """Persist CPU/MPS elapsed wall time; retries and resumes never reset it.

    Concurrent model work must share this ledger. CUDA or external-cloud usage is
    refused. Phase ceilings reflect the same 2/6/8/2/5/1-hour research allocation;
    the units are now local wall hours, not GPU hours.
    """

    def __init__(self, root, limit_hours=24):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "local_budget.json"
        self.limit = float(limit_hours) * 3600
        if not math.isfinite(self.limit) or self.limit <= 0:
            raise ValueError("Budget must be positive and finite")
        with self._locked():
            if self.path.exists():
                if read(self.path)["limit_seconds"] != self.limit:
                    raise ValueError("Cannot reset or change the frozen local budget")
            else:
                atomic_json(
                    self.path,
                    dict(
                        kind="local_elapsed_wall_seconds",
                        limit_seconds=self.limit,
                        phase_limits_seconds={
                            k: v * self.limit / 24 for k, v in PHASE_HOURS.items()
                        },
                        attempts={},
                        actual_cuda_seconds=0,
                    ),
                )

    @contextmanager
    def _locked(self):
        with (self.root / "local_budget.lock").open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            yield

    def snapshot(self):
        with self._locked():
            value = read(self.path)
        phase_totals = {phase: 0.0 for phase in PHASE_HOURS}
        for item in value["attempts"].values():
            phase_totals[item["phase"]] += item["seconds"]
        return dict(
            value,
            elapsed_seconds=sum(phase_totals.values()),
            phase_elapsed_seconds=phase_totals,
        )

    def remaining_seconds(self, phase=None):
        value = self.snapshot()
        remaining = value["limit_seconds"] - value["elapsed_seconds"]
        if phase is not None:
            if phase not in PHASE_HOURS:
                raise ValueError("Unknown compute phase")
            remaining = min(
                remaining,
                value["phase_limits_seconds"][phase]
                - value["phase_elapsed_seconds"][phase],
            )
        return max(0.0, remaining)

    def charge(self, phase, seconds, device, attempt_id):
        if phase not in PHASE_HOURS or device not in ("cpu", "mps"):
            raise ValueError("Only declared phases and local CPU/MPS are permitted")
        seconds = float(seconds)
        if (
            not math.isfinite(seconds)
            or seconds < 0
            or not isinstance(attempt_id, str)
            or not attempt_id
        ):
            raise ValueError("Finite elapsed time and a unique attempt ID are required")
        item = dict(phase=phase, seconds=seconds, device=device)
        with self._locked():
            value = read(self.path)
            old = value["attempts"].get(attempt_id)
            if old is not None and old != item:
                raise ValueError("Attempt ID cannot overwrite previously consumed time")
            value["attempts"][attempt_id] = item
            atomic_json(self.path, value)
        result = self.snapshot()
        if (
            result["elapsed_seconds"] > self.limit
            or result["phase_elapsed_seconds"][phase]
            > result["phase_limits_seconds"][phase]
        ):
            raise BudgetExceeded("Elapsed time recorded; local compute budget exceeded")
        return result

    @contextmanager
    def measure(self, phase, device, attempt_id):
        if phase not in PHASE_HOURS or device not in ("cpu", "mps"):
            raise ValueError("Only declared phases and local CPU/MPS are permitted")
        if self.remaining_seconds(phase) <= 0:
            raise BudgetExceeded("No local time remains for this phase")
        started = time.perf_counter()
        try:
            yield
        finally:
            self.charge(phase, time.perf_counter() - started, device, attempt_id)


def _metric(value, name):
    result = value.get(
        "dress_metrics", value.get("curves", {}).get("per_class", {}).get("3", {})
    ).get(name)
    if (
        isinstance(result, bool)
        or result is None
        or not math.isfinite(float(result))
        or not 0 <= float(result) <= 1
    ):
        raise ValueError("Missing finite dress metric: " + name)
    return float(result)


def _evaluation_role(value, role):
    if value.get("role") != role or value.get("images") != COUNTS[role]:
        raise ValueError("Selection requires the complete designated cohort: " + role)
    curves = value.get("curves", {})
    if (
        curves.get("gt_assisted") is not False
        or curves.get("variant") != "baseline"
        or curves.get("purpose", "end_to_end_replay") != "end_to_end_replay"
    ):
        raise ValueError("GT-assisted or unknown evaluations cannot select a model")


def selection_checks(value, reference, *, strict=False):
    deltas = {m: _metric(value, m) - reference["dress"][m] for m in METRICS}
    curves = value.get("curves", {}).get("per_class", {})
    parent = reference.get("parent_curves", {}).get("per_class", {})
    protected = (
        value.get("protected_arrays_exact", value.get("protected_exact", False)) is True
    )
    if parent:
        protected = protected and all(
            curves.get(c) == parent.get(c) for c in ("1", "2")
        )
    supplements = value.get("supplements", {})
    checks = dict(
        dress_history_exceeded=all(
            v > 0 if strict else v >= 0 for v in deltas.values()
        ),
        protected_exact=protected,
        correct_targets_retained=supplements.get("lost_correct") == 0,
        precision_retained=float(supplements.get("precision", -1))
        >= reference["expanded_precision"],
    )
    return dict(checks=checks, eligible=all(checks.values()), delta=deltas)


def choose_threshold(calresults, reference):
    """Select only one of .50/.70/.85 on calibration data, or return no pass."""
    rows, normalized = {}, {}
    for key, result in calresults.items():
        threshold = float(key)
        if threshold not in THRESHOLDS:
            raise ValueError("Threshold was not declared before selection")
        if threshold in normalized:
            raise ValueError("Calibration threshold is repeated")
        _evaluation_role(result, "calibration")
        normalized[threshold] = result
        rows[str(threshold)] = selection_checks(result, reference)
    if set(normalized) != set(THRESHOLDS):
        raise ValueError("All three declared thresholds must finish before selection")
    valid = [float(t) for t, row in rows.items() if row["eligible"]]
    selected = (
        max(
            valid,
            key=lambda t: (
                min(rows[str(t)]["delta"].values()),
                _metric(normalized[t], "ap"),
                t,
            ),
        )
        if valid
        else None
    )
    return dict(
        threshold=selected,
        eligible=selected is not None,
        candidates=rows,
        selection_role="calibration",
    )


def choose_candidate(devresults, calresults, refs, *, unavailable_arms=()):
    """Choose A/B/C only on calibration+development; never consult regression."""
    if not set(devresults) <= {"A", "B", "C"} or not set(calresults) <= {"A", "B", "C"}:
        raise ValueError("Only the three predeclared full-method arms are permitted")
    if set(devresults) != set(calresults):
        raise ValueError("Every completed arm needs both calibration and development")
    unavailable = (
        dict(unavailable_arms)
        if isinstance(unavailable_arms, dict)
        else {a: "explicitly_unavailable" for a in unavailable_arms}
    )
    if (
        set(unavailable) & set(devresults)
        or set(unavailable) | set(devresults) != {"A", "B", "C"}
        or any(
            not isinstance(reason, str) or not reason.strip()
            for reason in unavailable.values()
        )
    ):
        raise ValueError(
            "Missing arms require explicit unavailability before final selection"
        )
    rows = {}
    for name in sorted(set(devresults) & set(calresults)):
        _evaluation_role(calresults[name], "calibration")
        _evaluation_role(devresults[name], "development")
        cal = selection_checks(calresults[name], refs["calibration"])
        dev = selection_checks(devresults[name], refs["development"])
        rows[name] = dict(
            calibration=cal,
            development=dev,
            eligible=cal["eligible"] and dev["eligible"],
            score=[
                min(*cal["delta"].values(), *dev["delta"].values()),
                _metric(devresults[name], "ap"),
                _metric(devresults[name], "ap75"),
                -ord(name),
            ],
        )
    valid = [name for name, row in rows.items() if row["eligible"]]
    selected = max(valid, key=lambda name: rows[name]["score"]) if valid else None
    return dict(
        selected=selected,
        eligible=selected is not None,
        candidates=rows,
        unavailable_arms=unavailable,
        regression_used_for_selection=False,
        default_changed=False,
    )


def regression_acceptance(results, envelopes):
    """Require the same candidate to strictly exceed all six historical metrics."""
    if set(results) != {"formal", "confirmation"}:
        raise ValueError("Both complete original regression cohorts are required")
    names = {v.get("selected_candidate") for v in results.values()}
    if len(names) != 1 or None in names:
        raise ValueError("A single frozen candidate must serve both regression cohorts")
    checks = {}
    for role, result in results.items():
        if result.get("images") != COUNTS[role]:
            raise ValueError("Partial regression cannot pass the complete experiment")
        _evaluation_role(result, role)
        checks[role] = selection_checks(result, envelopes[role], strict=True)
    return dict(
        passed=all(c["eligible"] for c in checks.values()),
        cohorts=checks,
        selected_candidate=next(iter(names)),
        automatic_adoption=False,
    )
