"""Train compact semantic memories and evaluate explicit V3 supplement policies."""

from __future__ import annotations

from collections import Counter
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import json
import time
from typing import Any

import numpy as np

from module3_dress_supplement_tiers import complete_lines, supplements
from multimodal_ecommerce.dress_hard_verifier import compact, credit
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.semantic_tier_adapter import (
    SETTINGS,
    TipCacheAdapter,
    build_cache,
    fit,
)
from multimodal_ecommerce.semantic_tier_policy import partition

METRICS = ("ap", "ap50", "ap75")
THRESHOLDS = (0.0, 0.03, 0.06)
CACHE_PARAMETERS = tuple(product((1.0, 4.0), (1.0, 5.0)))
MODEL_FILES = {"free": "free.npz", "fit42": "fit42.npz", "fit7": "fit7.npz"}
REFERENCE_ROOT = Path("artifacts/module3_supplement_tiers_v2")


def policies(
    heads: tuple[str, ...] = ("semantic", "free", "fit42"),
    *,
    allow_new: bool = False,
    caps: tuple[int, ...] = (2,),
) -> dict[str, dict]:
    """Generate the finite semantic and memory policy combinations.

    Args:
        heads: Raw semantic evidence and the fitted memory names to compare.
        allow_new: Whether previously rejected hypotheses may be appended.
        caps: Formal supplement limits, each either two or four.

    Returns:
        Named policies containing all choices needed by the image-only partitioner.
    """
    if not set(heads) <= {"semantic", *MODEL_FILES} or not heads:
        raise ValueError("Unknown semantic evaluation head")
    if any(cap not in (2, 4) for cap in caps) or not caps:
        raise ValueError("Unsupported semantic supplement cap")
    arms = {}
    for head in heads:
        parameters = ((1.0, 1.0),) if head == "semantic" else CACHE_PARAMETERS
        for (alpha, beta), threshold, cap in product(parameters, THRESHOLDS, caps):
            name = f"{head}_a{int(alpha)}_b{int(beta)}_t{int(threshold*100)}_cap{cap}"
            arms[name] = dict(
                head=head,
                alpha=alpha,
                beta=beta,
                threshold=threshold,
                allow_new=allow_new,
                cap=cap,
            )
    return arms


def _item(record):
    return SimpleNamespace(
        image_id=record["image_id"],
        labels=np.asarray(record["labels"], dtype=np.int64),
        scores=np.asarray(record["native_scores"], dtype=np.float32),
        ids=np.asarray(record["candidate_ids"], dtype=np.int64),
        class_targets=np.asarray(record["targets"], dtype=np.int64),
        gt_labels=np.asarray(record["gt_labels"], dtype=np.int64),
        mask_ious=np.asarray(record["mask_ious"], dtype=np.float64).reshape(
            record["native_count"], len(record["gt_labels"])
        ),
    )


def _identity_files(data, role):
    files = [
        data.root / "catalog" / f"{role}.json",
        data.root / f"{role}_features.json",
        data.root / "feature_protocol.json",
    ]
    if not all(p.is_file() for p in files):
        raise ValueError("Complete catalog and semantic feature receipts are required")
    return {str(p): sha256_file(p) for p in files}


def _training_arrays(data, features):
    arrays = {
        name: []
        for name in (
            "features",
            "labels",
            "groups",
            "image_ids",
            "hard_negative",
            "base_logits",
            "paired_gt_features",
            "paired_gt_logits",
        )
    }
    images = 0
    for record in data.records("train"):
        if record["split"] != "train":
            raise ValueError("Only official training images may fit a semantic memory")
        vectors = features.load("train", record)
        ids = np.asarray(record["candidate_ids"], dtype=np.int64)
        targets = np.asarray(record["targets"], dtype=np.int64)
        if not np.array_equal(ids, vectors["ids"]) or targets.shape != ids.shape:
            raise ValueError("Training-region identity differs from semantic features")
        valid = np.flatnonzero(np.isin(targets, (1, 2, 3)))
        hard = {int(i) for i in record["hard_probabilities"]}
        arrays["features"].append(vectors["features"][valid])
        arrays["labels"].append((targets[valid] == 3).astype(np.int64))
        arrays["groups"].append(np.asarray([f"train:{record['pair_id']}"] * len(valid)))
        arrays["image_ids"].append(
            np.asarray([f"{record['image_id']}#{int(ids[j])}" for j in valid])
        )
        arrays["hard_negative"].append(
            np.asarray(
                [int(ids[j]) in hard and targets[j] in (1, 2) for j in valid],
                dtype=bool,
            )
        )
        for name in ("base_logits", "paired_gt_features", "paired_gt_logits"):
            arrays[name].append(vectors[name][valid])
        images += 1
    if not images or not any(len(x) for x in arrays["features"]):
        raise ValueError("No clearly matched official-training candidate features")
    return {name: np.concatenate(rows, axis=0) for name, rows in arrays.items()}, images


def train_models(data: Any, features: Any, *, include_seed7: bool = False) -> dict:
    """Fit the training-free and seed-42 memories, then optionally seed 7.

    Args:
        data: Frozen training catalogs and source rows.
        features: Verified semantic feature loader.
        include_seed7: Add the predeclared repeatability run after seed-42 selection.

    Returns:
        Training receipts and checkpoint identities. Existing matching receipts are reused.
    """
    data.catalog("train")
    identity = dict(
        inputs=_identity_files(data, "train"),
        settings=SETTINGS,
        sources={
            str(p): sha256_file(p)
            for p in (
                Path(__file__),
                Path("src/multimodal_ecommerce/semantic_tier_adapter.py"),
            )
        },
        labels="1=dress,0=other",
        logit_columns=["dress", "other"],
    )
    directory = data.root / "models"
    directory.mkdir(exist_ok=True)
    marker = data.root / "training.json"
    existing = read(marker) if marker.exists() else None
    if existing is not None:
        if existing["identity"] != identity:
            raise ValueError("Semantic memory training source or settings changed")
        for head, record in existing["models"].items():
            if sha256_file(Path(record["checkpoint"])) != record["sha256"]:
                raise ValueError("Fitted semantic memory checkpoint changed " + head)
    repeat_path = data.root / "training_seed7.json"
    repeat = read(repeat_path) if repeat_path.exists() else None
    if repeat is not None and (
        repeat["identity"] != identity
        or sha256_file(Path(repeat["checkpoint"])) != repeat["sha256"]
    ):
        raise ValueError("Semantic memory repeatability checkpoint changed")
    if existing is not None and (not include_seed7 or repeat is not None):
        return dict(existing, repeatability=repeat) if include_seed7 else existing
    rows, images = _training_arrays(data, features)
    if existing is None:
        started = time.perf_counter()
        free = build_cache(
            rows["features"], rows["labels"], rows["groups"], rows["image_ids"]
        )
        trained, receipt = fit(**rows, seed=42)
        models = {}
        for head, model in (("free", free), ("fit42", trained)):
            path = directory / MODEL_FILES[head]
            model.save(path)
            models[head] = dict(
                checkpoint=str(path),
                sha256=sha256_file(path),
                cache_rows=len(model.labels),
                metadata=model.metadata,
            )
        existing = dict(
            identity=identity,
            images=images,
            examples=len(rows["labels"]),
            models=models,
            training=receipt,
            seconds=time.perf_counter() - started,
        )
        atomic_json(marker, existing)
    if include_seed7 and repeat is None:
        trained, receipt = fit(**rows, seed=7)
        path = directory / MODEL_FILES["fit7"]
        trained.save(path)
        repeat = dict(
            identity=identity,
            checkpoint=str(path),
            sha256=sha256_file(path),
            training=receipt,
        )
        atomic_json(repeat_path, repeat)
    return dict(existing, repeatability=repeat) if include_seed7 else existing


def _protected(current, candidate):
    left = np.asarray(current["source"]) != "hard_verifier"
    right = ~np.isin(candidate["source"], ("hard_verifier", "semantic_v3"))
    count = len(current["labels"])
    for name, value in current.items():
        if isinstance(value, np.ndarray) and value.ndim and len(value) == count:
            if not np.array_equal(value[left], candidate[name][right]):
                return False
        elif isinstance(value, np.ndarray):
            if not np.array_equal(value, candidate[name]):
                return False
        elif value != candidate[name]:
            return False
    return True


def _teacher_value(teacher_records, image_id, index):
    missing = (image_id, index) not in teacher_records
    value = teacher_records.get((image_id, index))
    if isinstance(value, str):
        return (
            value if value in ("dress", "non_dress", "uncertain") else "uncertain"
        ), missing or value not in ("dress", "non_dress", "uncertain")
    if isinstance(value, dict):
        label = value.get("label", "uncertain")
        failed = bool(value.get("error")) or label not in (
            "dress",
            "non_dress",
            "uncertain",
        )
        return label if not failed else "uncertain", failed
    return "uncertain", True


def _compare_rows(item, current, formal, audit):
    old_rows, new_rows = supplements(current), supplements(formal)
    old_credit, new_credit = credit(item, old_rows), credit(item, new_rows)
    old_targets, new_targets = set(old_credit.values()), set(new_credit.values())
    old_links, new_links = {i for i, _ in old_rows}, {i for i, _ in new_rows}
    introduced = new_links - old_links
    removed = old_links - new_links
    counts = dict(
        predicted=len(new_rows),
        correct=len(new_targets),
        false_positives=len(new_rows) - len(new_targets),
        lost_correct=len(old_targets - new_targets),
        net_new_targets=len(new_targets - old_targets),
        new_accepted=len(introduced),
        new_correct=sum(i in new_credit for i in introduced),
        removed=len(removed),
        removed_false=sum(i not in old_credit for i in removed),
        removed_correct=sum(i in old_credit for i in removed),
    )
    for event in audit:
        index = event["native_index"]
        event.update(
            correct_before=index in old_credit,
            correct_after=index in new_credit,
            baseline_target=old_credit.get(index),
            candidate_target=new_credit.get(index),
        )
    return counts


def _summarize(records, name=None):
    compact_rows = [
        r["baseline"] if name is None else r["arms"][name]["compact"] for r in records
    ]
    counts, decisions = Counter(), Counter()
    protected, teacher_failures = True, 0
    for record in records:
        part = (
            record["baseline_counts"]
            if name is None
            else record["arms"][name]["counts"]
        )
        counts.update(part)
        if name is not None:
            value = record["arms"][name]
            protected &= value["protected_exact"]
            teacher_failures += value["teacher_failures"]
            for event in value["audit"]:
                decisions[event["decision"]] += 1
    totals = dict(counts)
    totals["precision"] = (
        totals["correct"] / totals["predicted"] if totals["predicted"] else 0.0
    )
    totals["new_precision"] = (
        totals["new_correct"] / totals["new_accepted"]
        if totals["new_accepted"]
        else None
    )
    return dict(
        images=len(records),
        curves=evaluate_curves(compact_rows, "mask_ious"),
        supplements=totals,
        decisions=dict(decisions),
        protected_arrays_exact=protected,
        teacher_failures=teacher_failures,
    )


def _checks(baseline, candidate, *, allow_new):
    old, new = baseline["curves"]["per_class"], candidate["curves"]["per_class"]
    delta = {
        m: (
            100 * (new["3"][m] - old["3"][m])
            if old["3"][m] is not None and new["3"][m] is not None
            else None
        )
        for m in METRICS
    }
    counts = candidate["supplements"]
    checks = dict(
        protected_arrays_exact=candidate["protected_arrays_exact"],
        protected_curves_exact=all(old[c] == new[c] for c in ("1", "2")),
        dress_metrics_retained=all(v is not None and v >= 0 for v in delta.values()),
        dress_any_improved=any(v is not None and v > 0 for v in delta.values()),
        fewer_formal_false_positives=counts["false_positives"]
        < baseline["supplements"]["false_positives"],
        correct_supplements_preserved=counts["lost_correct"] == 0,
        supplement_precision_improved=counts["precision"]
        > baseline["supplements"]["precision"],
        complete_teacher_review=candidate["teacher_failures"] == 0,
    )
    if allow_new:
        checks.update(
            new_precision=counts["new_precision"] is not None
            and counts["new_precision"] >= 0.8,
            net_new_targets=counts["net_new_targets"] > 0,
        )
    return dict(delta_pp=delta, checks=checks, passed=all(checks.values()))


def evaluate_role(
    data: Any,
    features: Any,
    role: str,
    arms: dict[str, dict],
    teacher_records: dict,
    *,
    output_name: str | None = None,
) -> dict:
    """Evaluate frozen semantic evidence and teacher consensus on one full cohort.

    Args:
        data: Catalogs and lossless current-prediction loader.
        features: Verified native semantic region-feature loader.
        role: A frozen supervised dataset role.
        arms: Fully specified semantic/cache policy combinations.
        teacher_records: Consensus by (image ID, native index), preserving errors.
        output_name: Optional distinct output stem for seed-repeat or expansion runs.

    Returns:
        Full current and candidate AP curves, recovery counts and explicit checks.
    """
    data.catalog(role)
    models = {}
    for head in {a["head"] for a in arms.values()} - {"semantic"}:
        if head not in MODEL_FILES:
            raise ValueError("Unsupported semantic memory head")
        models[head] = TipCacheAdapter.load(data.root / "models" / MODEL_FILES[head])
    teacher_identity = digest(
        sorted(
            (image, int(index), value)
            for (image, index), value in teacher_records.items()
        )
    )
    identity = dict(
        source_sha256={
            str(p): sha256_file(p)
            for p in (
                Path(__file__),
                Path("src/multimodal_ecommerce/semantic_tier_policy.py"),
                Path("src/multimodal_ecommerce/semantic_tier_adapter.py"),
            )
        },
        inputs=_identity_files(data, role),
        arms=arms,
        teacher_sha256=teacher_identity,
        models={
            head: sha256_file(data.root / "models" / MODEL_FILES[head])
            for head in models
        },
    )
    name = output_name or role
    path, replay = data.root / f"{name}.json", data.root / f"{name}.replay.jsonl"
    if path.exists():
        result = read(path)
        if result["identity"] != identity or result["replay_sha256"] != sha256_file(
            replay
        ):
            raise ValueError("Semantic evaluation evidence or policies changed")
        return result
    records = complete_lines(replay)
    lookup = {r["image_id"]: r for r in data.rows(role)}
    count = 0
    started = time.perf_counter()
    with replay.open("a", encoding="utf-8") as stream:
        for index, record in enumerate(data.records(role)):
            count += 1
            if index < len(records):
                if (
                    records[index]["image_id"] != record["image_id"]
                    or records[index]["identity"] != identity
                    or records[index]["record_sha256"] != digest(record)
                ):
                    raise ValueError("Resumed semantic image or source changed")
                continue
            item = _item(record)
            vectors = features.load(role, record)
            if not np.array_equal(vectors["ids"], item.ids):
                raise ValueError("Semantic candidate-feature identities differ")
            _, _, current, _, _, _, _ = data.load(role, lookup[item.image_id])
            old_credit = credit(item, supplements(current))
            row = dict(
                image_id=item.image_id,
                identity=identity,
                record_sha256=digest(record),
                baseline=compact(item, supplements(current)),
                baseline_counts=dict(
                    predicted=len(supplements(current)),
                    correct=len(old_credit),
                    false_positives=len(supplements(current)) - len(old_credit),
                    lost_correct=0,
                    net_new_targets=0,
                    new_accepted=0,
                    new_correct=0,
                    removed=0,
                    removed_false=0,
                    removed_correct=0,
                ),
                arms={},
            )
            hard_ids = {int(i) for i in record["hard_probabilities"]}
            existing_supplement_ids = {i for i, _ in supplements(current)}
            teacher = {
                int(i): _teacher_value(teacher_records, item.image_id, int(i))
                for i in item.ids
            }
            margin_cache = {}
            for arm_name, arm in arms.items():
                key = (arm["head"], arm["alpha"], arm["beta"])
                if key not in margin_cache:
                    if arm["head"] == "semantic":
                        margin_cache[key] = np.asarray(
                            vectors["margin"], dtype=np.float64
                        )
                    else:
                        logits = models[arm["head"]].predict_logits(
                            vectors["features"],
                            vectors["base_logits"],
                            arm["alpha"],
                            arm["beta"],
                        )
                        margin_cache[key] = (logits[:, 0] - logits[:, 1]) / 100.0
                margins = margin_cache[key]
                teacher_labels = {i: v[0] for i, v in teacher.items()}
                formal, _, audit = partition(
                    current,
                    item.ids,
                    margins,
                    teacher_labels,
                    record["raw_supplement_scores"],
                    arm["threshold"],
                    cap=arm["cap"],
                    allow_new=arm["allow_new"],
                )
                required = hard_ids | (
                    {
                        int(i)
                        for i, m in zip(item.ids, margins, strict=True)
                        if m > arm["threshold"]
                        and int(i) not in existing_supplement_ids
                    }
                    if arm["allow_new"]
                    else set()
                )
                failures = sum(teacher[i][1] for i in required)
                counts = _compare_rows(item, current, formal, audit)
                row["arms"][arm_name] = dict(
                    compact=compact(item, supplements(formal)),
                    counts=counts,
                    protected_exact=_protected(current, formal),
                    teacher_failures=int(failures),
                    audit=audit,
                )
            stream.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            stream.flush()
            records.append(row)
            if count % 100 == 0:
                print("SEMANTIC_EVAL", role, count, flush=True)
    if count != len(records):
        raise ValueError("Semantic replay differs from complete cohort")
    baseline = _summarize(records)
    candidates = {}
    for arm_name, arm in arms.items():
        value = _summarize(records, arm_name)
        candidates[arm_name] = dict(
            value, **_checks(baseline, value, allow_new=arm["allow_new"])
        )
    result = dict(
        role=role,
        images=count,
        identity=identity,
        baseline=baseline,
        candidates=candidates,
        replay_sha256=sha256_file(replay),
        seconds=time.perf_counter() - started,
        default_changed=False,
    )
    previous = REFERENCE_ROOT / f"{role}.json"
    if previous.exists():
        v2 = read(previous)
        if (
            v2["images"] != count
            or v2["baseline"]["curves"]["per_class"] != baseline["curves"]["per_class"]
        ):
            raise ValueError(
                "Current baseline differs from frozen V1/V2 control evidence"
            )
        result["references"] = {
            label: v2["candidates"][source]
            for label, source in (("tier_v1", "tier_v1"), ("tier_v2", "pen0_cut35"))
        }
    atomic_json(path, result)
    print(
        "SEMANTIC_EVALUATED",
        role,
        {n: (v["delta_pp"], v["passed"]) for n, v in candidates.items()},
        flush=True,
    )
    return result


def select(calibration: dict, stress: dict, development: dict) -> dict:
    """Select a unique candidate using natural, stress and development evidence.

    Args:
        calibration: Natural calibration results, including candidate policies.
        stress: Separate mined stress-cohort results.
        development: Original official-validation development results.

    Returns:
        Selected candidate/policy or an explicit no-winner diagnostic ranking.
    """
    names = (
        set(development["candidates"])
        & set(calibration["candidates"])
        & set(stress["candidates"])
    )
    eligible, reasons = [], {}
    for name in sorted(names):
        natural, hard, dev = [
            cohort["candidates"][name] for cohort in (calibration, stress, development)
        ]
        checks = dict(
            natural_false_reduced=natural["checks"]["fewer_formal_false_positives"],
            natural_correct_preserved=natural["checks"][
                "correct_supplements_preserved"
            ],
            stress_correct_preserved=hard["checks"]["correct_supplements_preserved"],
            stress_false_not_increased=hard["supplements"]["false_positives"]
            <= stress["baseline"]["supplements"]["false_positives"],
            protected_and_review_complete=all(
                v["checks"][k]
                for v in (natural, hard, dev)
                for k in (
                    "protected_arrays_exact",
                    "protected_curves_exact",
                    "complete_teacher_review",
                )
            ),
            development_passed=dev["passed"],
        )
        reasons[name] = checks
        if all(checks.values()):
            eligible.append(name)

    def rank(name):
        value = development["candidates"][name]
        arm = development["identity"]["arms"][name]
        simplicity = {"semantic": 0, "free": 1, "fit42": 2, "fit7": 2}[arm["head"]]
        return (
            -value["supplements"]["false_positives"],
            *(value["curves"]["per_class"]["3"][m] for m in METRICS),
            -simplicity,
            -arm["cap"],
            -arm["threshold"],
            name,
        )

    ordered = sorted(names, key=rank, reverse=True)
    winner = max(eligible, key=rank) if eligible else None
    return dict(
        winner=winner,
        selected_policy=development["identity"]["arms"][winner] if winner else None,
        eligible=sorted(eligible),
        diagnostic_ranking=ordered,
        checks=reasons,
        status="development_passed" if winner else "stopped_after_development",
        automatic_adoption=False,
    )
