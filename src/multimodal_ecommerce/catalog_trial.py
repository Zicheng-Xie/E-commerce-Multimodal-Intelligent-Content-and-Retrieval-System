"""Build an inactive public gallery trial and measure actual retrieval execution."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

from multimodal_ecommerce.safety import PROJECT_ROOT, sha256_file
from multimodal_ecommerce.selected_runtime_io import (
    RuntimeAccess,
    atomic_json,
    digest,
    load,
    public_records,
)
from multimodal_ecommerce.showcase_engine import ShowcaseEngine


def checked_manifest(folder: Path, access: RuntimeAccess) -> dict:
    """Verify a public index manifest and its actual vector bytes before merging.

    Args:
        folder: Registered development index directory.
        access: Ordinary development-only path guard.

    Returns:
        Verified manifest; no model or human judgments are loaded.

    Raises:
        ValueError: A manifest or vector checksum differs from its receipt.
    """
    manifest = load(access.check(folder / "manifest.json"))
    if (
        digest({k: v for k, v in manifest.items() if k != "manifest_sha256"})
        != manifest["manifest_sha256"]
    ):
        raise ValueError("Index manifest checksum mismatch")
    if sha256_file(access.check(folder / "vectors.npz")) != manifest["vectors_sha256"]:
        raise ValueError("Index vectors checksum mismatch")
    return manifest


def merged_vectors(base: Path, new: Path, counts: tuple[int, int]) -> dict:
    """Concatenate actual row-aligned vectors, rejecting nonfinite or invalid banks.

    Args:
        base: Current public index directory.
        new: Independently encoded candidate index directory.
        counts: Product counts in the two manifests' original order.

    Returns:
        Whole-image, subject-crop and title vectors in concatenated product order.

    Raises:
        ValueError: Dimensions, finite values or unit norms are invalid.
    """
    result = {}
    with (
        np.load(base / "vectors.npz", allow_pickle=False) as left,
        np.load(new / "vectors.npz", allow_pickle=False) as right,
    ):
        for key in ("whole", "crop", "titles"):
            for bank, count in zip((left[key], right[key]), counts):
                if (
                    bank.shape != (count, 2048)
                    or not np.isfinite(bank).all()
                    or not np.allclose(np.linalg.norm(bank, axis=1), 1, atol=1e-3)
                ):
                    raise ValueError("Invalid row-aligned vector bank")
            result[key] = np.concatenate((left[key], right[key]))
    return result


def prepare_trial(base_root: Path, candidate_index: Path, output: Path) -> dict:
    """Create a separate gallery trial without changing any existing launch entry.

    Args:
        base_root: Current showcase root, preserved byte-for-byte.
        candidate_index: Independently built public candidate index.
        output: New inactive showcase directory.

    Returns:
        Public combined manifest with no carried-forward quality score.

    Raises:
        ValueError: Models, public fields, identities or image hashes disagree.
        FileExistsError: A trial directory already exists.
    """
    access = RuntimeAccess()
    base_root, candidate_index = access.check(base_root), access.check(candidate_index)
    output = access.output(output)
    base = checked_manifest(base_root / "public_index", access)
    new = checked_manifest(candidate_index, access)
    if (
        base["model_policy"] != new["model_policy"]
        or base.get("labels_exported") is not False
    ):
        raise ValueError("Matching public model identities required")
    records = base["products"] + new["records"]
    fields = {"id", "title", "image_path", "image_sha256"}
    if (
        any(set(row) != fields for row in records)
        or len({r["id"] for r in records}) != len(records)
        or len({r["image_sha256"] for r in records}) != len(records)
    ):
        raise ValueError("Only unique public products and images are allowed")
    for row in records:
        path = access.check(PROJECT_ROOT / row["image_path"])
        if sha256_file(path) != row["image_sha256"]:
            raise ValueError("Candidate source image changed")
    vectors = merged_vectors(
        base_root / "public_index",
        candidate_index,
        (len(base["products"]), len(new["records"])),
    )
    if output.exists():
        raise FileExistsError("Existing gallery versions must not be overwritten")
    index = output / "public_index"
    index.mkdir(parents=True)
    np.savez_compressed(index / "vectors.npz", **vectors)
    manifest = {
        **base,
        "products": [
            {
                **r,
                "image_path": (PROJECT_ROOT / r["image_path"])
                .relative_to(PROJECT_ROOT)
                .as_posix(),
            }
            for r in records
        ],
        "supported_types": {**base["supported_types"], **new["supported_types"]},
        "inputs_sha256": {
            **base["inputs_sha256"],
            str(
                (base_root / "public_index/manifest.json").relative_to(PROJECT_ROOT)
            ): sha256_file(base_root / "public_index/manifest.json"),
            str(
                (candidate_index / "manifest.json").relative_to(PROJECT_ROOT)
            ): sha256_file(candidate_index / "manifest.json"),
        },
        "formal_metrics": None,
        "vectors_sha256": sha256_file(index / "vectors.npz"),
    }
    for key in ("content_id", "manifest_sha256"):
        manifest.pop(key)
    manifest["content_id"] = digest(manifest)
    manifest["manifest_sha256"] = digest(manifest)
    atomic_json(index / "manifest.json", manifest)
    atomic_json(
        output / "trial_receipt.json",
        {
            "role": "inactive_development_gallery_trial_not_acceptance",
            "baseline_products": len(base["products"]),
            "added_products": len(new["records"]),
            "total_products": len(records),
            "human_quality_audit_pending": True,
            "active_platform_changed": False,
            "formal_metrics": None,
            "index_sha256": sha256_file(index / "manifest.json"),
        },
    )
    return manifest


def validate_search_result(result: dict, engine: ShowcaseEngine, query: dict) -> None:
    """Require complete rankings and Top10 with exact query-image matches excluded.

    Args:
        result: Fresh prediction or validated cached result.
        engine: Current gallery supplying public IDs and image hashes.
        query: Public smoke query, without judgment fields.

    Raises:
        ValueError: A result is incomplete or contains the identical query image.
    """
    excluded = {
        r["id"]
        for r in engine.records
        if r["image_sha256"] == query.get("image_sha256")
    }
    if (set(query["exclusions"]) & set(engine.ids)) - excluded:
        raise ValueError("This web-engine smoke supports only exact-image exclusions")
    expected = set(engine.ids) - excluded
    if (
        len(result["ranking"]) != len(expected)
        or set(result["ranking"]) != expected
        or len(result["results"]) != 10
        or [r["id"] for r in result["results"]] != result["ranking"][:10]
        or result["formal_metrics"] is not None
    ):
        raise ValueError("Incomplete ranking or self-match contamination")


def run_smoke(showcase: Path, queries: Path, output: Path) -> dict:
    """Execute real web-engine retrieval with resumable per-query receipts.

    Args:
        showcase: Baseline or inactive trial showcase directory.
        queries: Public development smoke inputs, never acceptance queries.
        output: New results directory for this exact gallery and query set.

    Returns:
        Actual full rankings and timing, without fabricated precision or recall.

    Raises:
        ValueError: Existing checkpoints have different input or output hashes.
    """
    access = RuntimeAccess()
    output = access.output(output)
    rows = public_records(queries, "queries", access)
    engine = ShowcaseEngine(showcase)
    batch = digest(
        {
            "queries_sha256": sha256_file(queries),
            "index_id": engine.manifest["content_id"],
            "engine_sha256": sha256_file(Path(inspect.getfile(ShowcaseEngine))),
        }
    )
    results = {}
    try:
        for row in rows:
            path = output / (digest(row) + ".json")
            if path.exists():
                saved = load(access.check(path))
                if (
                    saved["batch_id"] != batch
                    or saved["query_id"] != row["id"]
                    or digest(saved["result"]) != saved["result_sha256"]
                ):
                    raise ValueError("Smoke checkpoint input or output changed")
                result = saved["result"]
            else:
                if row["mode"] == "image":
                    request = {
                        "image_token": engine.upload(
                            Path(row["image_path"]).read_bytes()
                        )["token"]
                    }
                else:
                    request = {"text": row["text"]}
                before_hits = engine.cache.hits
                result = engine.search(
                    request, lambda message: print(message, flush=True)
                )
                result["content_cache_hits"] = engine.cache.hits - before_hits
            validate_search_result(result, engine, row)
            if not path.exists():
                atomic_json(
                    path,
                    {
                        "batch_id": batch,
                        "query_id": row["id"],
                        "result_sha256": digest(result),
                        "result": result,
                    },
                )
            results[row["id"]] = result
            print(f"Smoke completed {len(results)}/{len(rows)}", flush=True)
    finally:
        engine.models.close()
    report = {
        "role": "development_functional_smoke_not_quality_measurement",
        "batch_id": batch,
        "products": len(engine.ids),
        "inputs": {
            "queries_sha256": sha256_file(queries),
            "index_manifest_sha256": sha256_file(
                showcase / "public_index/manifest.json"
            ),
        },
        "queries": results,
        "formal_metrics": None,
    }
    report["report_sha256"] = digest(report)
    atomic_json(output / "results.json", report)
    return report
