"""Human-only paired precision evaluation for a fixed development query pilot."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from multimodal_ecommerce.human_audit_ui import render_review
from multimodal_ecommerce.safety import PROJECT_ROOT, sha256_file
from multimodal_ecommerce.selected_runtime_io import (
    RuntimeAccess,
    atomic_json,
    digest,
    load,
)


def paired_precision(before: dict, after: dict, queries: dict, labels: dict) -> dict:
    """Keep fixed precision denominators and cancel shared unresolved judgments.

    Args:
        before: Baseline full rankings per query.
        after: Expanded-gallery full rankings for the same queries.
        queries: Fixed public query metadata.
        labels: Human judgments only, keyed by query then candidate; None abstains.

    Returns:
        Absolute precision intervals and paired change intervals by modality.

    Raises:
        ValueError: Query coverage, Top10 identities or human grades are invalid.
    """
    if set(before) != set(after) or set(before) != set(queries):
        raise ValueError("Paired query sets differ")
    for ranks in (before, after):
        if any(len(v) < 10 or len(set(v)) != len(v) for v in ranks.values()):
            raise ValueError("Full rankings need unique Top10 identities")
    if any(
        (v is not None and (not isinstance(v, int) or isinstance(v, bool)))
        or v not in (0, 1, None)
        for group in labels.values()
        for v in group.values()
    ):
        raise ValueError("Only explicit human grades or unresolved answers allowed")
    output = {}
    for scope in ("all", "text", "image"):
        keys = [q for q in queries if scope in ("all", queries[q]["mode"])]
        if not keys:
            continue
        output[scope] = {
            "baseline": absolute_precision(before, keys, labels),
            "current": absolute_precision(after, keys, labels),
            "queries": len(keys),
            "paired_delta_interval": precision_change(before, after, keys, labels),
        }
    return output


def absolute_precision(rankings: dict, keys: list[str], labels: dict) -> dict:
    """Calculate fixed-denominator precision without guessing unresolved labels.

    Args:
        rankings: Complete candidate order per query.
        keys: Query IDs in this scope.
        labels: Human relevance values only.

    Returns:
        Explicit coverage, precision interval and optional exact point.
    """
    values = [labels.get(q, {}).get(c) for q in keys for c in rankings[q][:10]]
    positives, unknown = values.count(1), values.count(None)
    denominator = 10 * len(keys)
    return {
        "denominator": denominator,
        "known_positive": positives,
        "binary_labeled": len(values) - unknown,
        "unresolved_or_missing": unknown,
        "interval": [positives / denominator, (positives + unknown) / denominator],
        "point": None if unknown else positives / denominator,
    }


def precision_change(before: dict, after: dict, keys: list[str], labels: dict) -> list:
    """Cancel common unknowns in an exact paired precision difference bound.

    Args:
        before: Baseline candidate orders.
        after: Current candidate orders.
        keys: Query IDs in this scope.
        labels: Human relevance values only.

    Returns:
        Lower and upper possible macro precision differences.
    """
    low = high = 0
    for q in keys:
        incoming = [
            labels.get(q, {}).get(c) for c in set(after[q][:10]) - set(before[q][:10])
        ]
        outgoing = [
            labels.get(q, {}).get(c) for c in set(before[q][:10]) - set(after[q][:10])
        ]
        low += incoming.count(1) - outgoing.count(1) - outgoing.count(None)
        high += incoming.count(1) + incoming.count(None) - outgoing.count(1)
    return [low / (10 * len(keys)), high / (10 * len(keys))]


def recall10_ceiling(known_positive_count: int) -> float:
    """Bound ideal Recall@10 using known positives, without estimating true recall.

    Args:
        known_positive_count: Nonnegative count of confirmed relevant items.

    Returns:
        Optimistic capacity upper bound; zero known positives permits an upper 1.

    Raises:
        ValueError: The count is negative or nonintegral.
    """
    if (
        not isinstance(known_positive_count, int)
        or isinstance(known_positive_count, bool)
        or known_positive_count < 0
    ):
        raise ValueError("A nonnegative confirmed-positive count is required")
    return (
        min(10, known_positive_count) / known_positive_count
        if known_positive_count
        else 1.0
    )


def pilot_inputs(stage: Path, query_file: Path, access: RuntimeAccess) -> tuple:
    """Check fixed query and prediction provenance before preparing an evaluator.

    Args:
        stage: Registered development stage.
        query_file: Public query manifest.
        access: Development input guard.

    Returns:
        Parsed inputs and their named source paths.

    Raises:
        ValueError: A result or its query binding changed.
    """
    paths = {
        "baseline": stage / "baseline_smoke/results.json",
        "current": stage / "reviewed_smoke/results.json",
        "catalog": stage / "reviewed_showcase/public_index/manifest.json",
        "baseline_index": stage / "baseline_showcase/public_index/manifest.json",
        "history": stage / "relevance_assessment/historical_human_development.json",
        "queries": query_file,
    }
    data = {k: load(access.check(p)) for k, p in paths.items()}
    if data["baseline_index"]["model_policy"] != data["catalog"]["model_policy"]:
        raise ValueError("Comparison model identities differ")
    for name in ("baseline", "current"):
        value = data[name]
        if digest({k: v for k, v in value.items() if k != "report_sha256"}) != value[
            "report_sha256"
        ] or value["inputs"]["queries_sha256"] != sha256_file(query_file):
            raise ValueError("Prediction or query binding changed")
        if value["inputs"]["index_manifest_sha256"] != sha256_file(
            paths["baseline_index" if name == "baseline" else "catalog"]
        ):
            raise ValueError("Prediction index binding changed")
    for q in data["queries"]:
        if (
            q.get("image_path")
            and sha256_file(access.check(PROJECT_ROOT / q["image_path"]))
            != q["image_sha256"]
        ):
            raise ValueError("Query image changed")
    return data, paths


def relation_tasks(
    data: dict, queries: dict, ranks: dict, access: RuntimeAccess
) -> tuple:
    """Reuse exact human observations and queue only missing Top10 relations.

    Args:
        data: Checked pilot inputs and historical human observations.
        queries: Exact public query identities.
        ranks: Fixed baseline and current rankings.
        access: Public-media input guard.

    Returns:
        Human observations and deterministically ordered missing relations.

    Raises:
        ValueError: Historical query/product identity or candidate image changed.
    """
    catalog = {r["id"]: r for r in data["catalog"]["products"]}
    historical = {r["id"]: r for r in data["history"]["catalog"]}
    labels: dict = {}
    tasks = []
    for qid, q in queries.items():
        labels[qid] = {}
        matches = [
            v
            for key, v in data["history"]["queries"].items()
            if v["mode"] == q["mode"]
            and (
                v.get("text") == q.get("text")
                if q["mode"] == "text"
                else key == "image/" + q["image_sha256"]
            )
        ]
        if len(matches) > 1:
            raise ValueError("Ambiguous historical query identity")
        for cid, j in (matches[0]["judgments"].items() if matches else []):
            if cid in catalog and cid in historical and j.get("human") is True:
                if any(
                    catalog[cid][k] != historical[cid][k]
                    for k in ("title", "image_sha256")
                ):
                    raise ValueError("Historical labeled product changed")
                labels[qid][cid] = j["grade"]
        union = set(ranks["baseline"][qid][:10]) | set(ranks["current"][qid][:10])
        for cid in sorted(union):
            if cid in labels[qid]:
                continue
            image = access.check(PROJECT_ROOT / catalog[cid]["image_path"])
            if sha256_file(image) != catalog[cid]["image_sha256"]:
                raise ValueError("Candidate image changed")
            tasks.append(
                {
                    "task_id": digest(
                        {"query": q, "document": catalog[cid], "pilot": "20261213"}
                    )[:24],
                    "query_id": qid,
                    "candidate_id": cid,
                    "query": {"text": q.get("text"), "image_path": q.get("image_path")},
                    "candidate": {
                        "title": catalog[cid]["title"],
                        "image_path": str(image),
                    },
                }
            )
    tasks.sort(key=lambda r: r["task_id"])
    return labels, tasks


def prepare(stage: Path, query_file: Path, output: Path) -> dict:
    """Freeze all missing human Top10 relations, reusing exact historical identities.

    Args:
        stage: Public development stage with baseline/current predictions and history.
        query_file: Exact public queries already used for real inference.
        output: New evaluator-only directory inside the development runtime namespace.

    Returns:
        Frozen workload and initial human-only precision diagnostics.

    Raises:
        ValueError: Prediction, catalog, query or historical identities disagree.
        FileExistsError: Review packets cannot be overwritten.
    """
    access = RuntimeAccess()
    output = access.output(output)
    if output.exists():
        raise FileExistsError("Preserve existing evaluation packets")
    data, paths = pilot_inputs(stage, query_file, access)
    queries = {q["id"]: q for q in data["queries"]}
    ranks = {
        name: {q: r["ranking"] for q, r in data[name]["queries"].items()}
        for name in ("baseline", "current")
    }
    if any(set(r) != set(queries) for r in ranks.values()):
        raise ValueError("Query sets differ")
    labels, tasks = relation_tasks(data, queries, ranks, access)
    universe = sum(len(v) for v in ranks["current"].values())
    union_count = sum(
        len(set(ranks["baseline"][q][:10]) | set(ranks["current"][q][:10]))
        for q in queries
    )
    packet = {
        "role": "development_pilot_relevance_evaluator_only",
        "queries": queries,
        "rankings": ranks,
        "human_labels": labels,
        "tasks": tasks,
        "inputs": {
            str(p.relative_to(PROJECT_ROOT)): sha256_file(p) for p in paths.values()
        },
        "media_sha256": {
            **{
                str((PROJECT_ROOT / d["image_path"]).resolve()): d["image_sha256"]
                for d in data["catalog"]["products"]
            },
            **{
                str((PROJECT_ROOT / q["image_path"]).resolve()): q["image_sha256"]
                for q in queries.values()
                if q.get("image_path")
            },
        },
        "query_candidate_universe": universe,
        "top10_union_pairs": union_count,
        "reused_top10_pairs": union_count - len(tasks),
        "new_review_pairs": len(tasks),
        "targeted_review_fraction": len(tasks) / universe,
        "random_sample": False,
        "recall_point": None,
        "formal_acceptance": False,
    }
    atomic_json(output / "packet.private.json", packet)
    render_review(
        tasks,
        output / "human_review",
        title="扩容前后检索相关性：开发试点评测",
        instructions=f"共 {len(tasks)} 对，覆盖两版前十的未判断关系，已复用 {union_count-len(tasks)} 对历史人工判断。"
        "这是按前十定向选取的开发试点，非随机全库抽样；只用于这 6 条查询的 P@10 对照，不能替代总体验收或全库 R@10。"
        "按主体、用途及明确属性判断可替代的相关商品；不要求同一SKU。证据不足保持未决，导出每批 CSV 到本页同目录 answers。",
    )
    atomic_json(
        output / "initial_metrics.json",
        paired_precision(ranks["baseline"], ranks["current"], queries, labels),
    )
    atomic_json(
        output / "manifest.json",
        {
            "packet_sha256": sha256_file(output / "packet.private.json"),
            "tasks": len(tasks),
            "role": packet["role"],
        },
    )
    return {
        k: v
        for k, v in packet.items()
        if k not in {"queries", "rankings", "human_labels", "tasks"}
    }


def score(output: Path) -> dict:
    """Import actual human relevance exports, keeping incomplete precision intervals.

    Args:
        output: Existing frozen evaluator packet directory.

    Returns:
        Human-only paired precision and explicit missing/unresolved task counts.

    Raises:
        ValueError: Input bindings, answer identities, authors or grades are invalid.
    """
    access = RuntimeAccess()
    manifest = load(access.check(output / "manifest.json"))
    if (
        sha256_file(access.check(output / "packet.private.json"))
        != manifest["packet_sha256"]
    ):
        raise ValueError("Frozen evaluation packet changed")
    packet = load(access.check(output / "packet.private.json"))
    for name, checksum in packet["inputs"].items():
        if sha256_file(access.check(PROJECT_ROOT / name)) != checksum:
            raise ValueError("Frozen evaluator input changed")
    for name, checksum in packet["media_sha256"].items():
        if sha256_file(access.check(PROJECT_ROOT / name)) != checksum:
            raise ValueError("Frozen evaluation image changed")
    tasks = {t["task_id"]: t for t in packet["tasks"]}
    seen: set[str] = set()
    files = {}
    for path in sorted((output / "human_review/answers").glob("*.csv")):
        files[str(path.relative_to(PROJECT_ROOT))] = sha256_file(access.check(path))
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                tid = row.get("task_id")
                if not isinstance(tid, str) or tid not in tasks or tid in seen:
                    raise ValueError("Unknown or duplicate relevance task")
                if (
                    row.get("reviewer_type") != "human"
                    or row.get("human_grade") not in {"0", "1", "uncertain"}
                    or any(
                        not row.get(k, "").strip()
                        for k in ("reviewer", "reason", "reviewed_at")
                    )
                ):
                    raise ValueError("Incomplete actual human relevance answer")
                if datetime.fromisoformat(row["reviewed_at"]).tzinfo is None:
                    raise ValueError("Review time needs a timezone")
                task = tasks[tid]
                packet["human_labels"][task["query_id"]][task["candidate_id"]] = {
                    "0": 0,
                    "1": 1,
                    "uncertain": None,
                }[row["human_grade"]]
                seen.add(tid)
    result = {
        "role": packet["role"],
        "complete": len(seen) == len(tasks),
        "completed": len(seen),
        "missing_tasks": sorted(set(tasks) - seen),
        "unresolved_task_ids": sorted(
            t
            for t in seen
            if packet["human_labels"][tasks[t]["query_id"]][tasks[t]["candidate_id"]]
            is None
        ),
        "answer_inputs": files,
        "metrics": paired_precision(
            packet["rankings"]["baseline"],
            packet["rankings"]["current"],
            packet["queries"],
            packet["human_labels"],
        ),
        "recall_point": None,
        "formal_acceptance": False,
    }
    atomic_json(output / "results.json", result)
    return result
