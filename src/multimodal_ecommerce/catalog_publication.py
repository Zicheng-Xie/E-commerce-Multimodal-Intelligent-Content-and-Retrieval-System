"""Bind catalog-quality answers to a filtered public gallery, keeping abstentions."""

from __future__ import annotations

import csv
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from multimodal_ecommerce.catalog_trial import checked_manifest
from multimodal_ecommerce.safety import PROJECT_ROOT, sha256_file
from multimodal_ecommerce.selected_runtime_io import (
    RuntimeAccess,
    atomic_json,
    digest,
    load,
)


def review_file(path: Path, review: Path) -> Path:
    """Confine non-inference audit reads to the named catalog-quality directory.

    Args:
        path: Audit metadata or answer file.
        review: Owned catalog audit folder.

    Returns:
        Resolved audit path.

    Raises:
        PermissionError: The path escapes the owned catalog-quality namespace.
    """
    review = review.resolve()
    if (
        review.name != "human_review"
        or review.parent.parent != PROJECT_ROOT / "artifacts"
        or not review.parent.name.startswith("module2_ecommerce_expansion_")
        or not path.resolve().is_relative_to(review)
    ):
        raise PermissionError("Only owned catalog-quality audit files may be read")
    return path.resolve()


def quality_audit(review: Path, catalog: Path) -> dict:
    """Validate exact task identities and human answers without assigning relevance.

    Args:
        review: Frozen sample directory containing tasks and exported answers.
        catalog: Public source catalog bound by the sampling receipt.

    Returns:
        Completeness, grade counts, excluded identities and input hashes.

    Raises:
        ValueError: Tasks, source bindings, duplicate answers or required fields fail.
    """
    access = RuntimeAccess()
    sample = load(review_file(review / "sampling_manifest.json", review))
    if sample["candidate_catalog_sha256"] != sha256_file(
        access.check(catalog)
    ) or sample["task_csv_sha256"] != sha256_file(
        review_file(review / "tasks.csv", review)
    ):
        raise ValueError("Quality sample source binding changed")
    products = {r["id"]: r for r in load(catalog)}
    with (review / "tasks.csv").open(encoding="utf-8-sig", newline="") as handle:
        tasks = list(csv.DictReader(handle))
    expected = {r["task_id"]: r for r in tasks}
    if (
        len(expected) != len(tasks)
        or len(tasks) != sample["sample"]
        or len({r["product_id"] for r in tasks}) != len(tasks)
        or set(expected) != set(sample["task_ids"])
        or len(products) != sample["population"]
    ):
        raise ValueError("Quality sample task identities changed")
    for row in tasks:
        product = products.get(row["product_id"])
        if product is None or any(
            row[k] != product[k] for k in ("title", "image_path")
        ):
            raise ValueError("Quality task does not match the public catalog")
    answers: dict = {}
    files = {}
    for path in sorted((review / "answers").glob("*.csv")):
        files[str(path.resolve().relative_to(PROJECT_ROOT))] = sha256_file(
            review_file(path, review)
        )
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                task = expected.get(row.get("task_id"))
                if (
                    task is None
                    or row["task_id"] in answers
                    or any(
                        row.get(k) != task[k]
                        for k in ("product_id", "title", "image_path")
                    )
                ):
                    raise ValueError("Duplicate or foreign quality answer")
                if row.get("human_decision") not in {"1", "0", "uncertain"} or any(
                    not row.get(k, "").strip()
                    for k in ("reviewer", "reason", "reviewed_at")
                ):
                    raise ValueError("Incomplete human quality answer")
                if datetime.fromisoformat(row["reviewed_at"]).tzinfo is None:
                    raise ValueError("Human review timestamp must include a timezone")
                answers[row["task_id"]] = row
    return {
        "role": "catalog_quality_sample_not_retrieval_ground_truth",
        "population": len(products),
        "sample": len(tasks),
        "fraction": len(tasks) / len(products),
        "completed": len(answers),
        "complete": set(answers) == set(expected),
        "counts": dict(Counter(r["human_decision"] for r in answers.values())),
        "excluded": [r for r in answers.values() if r["human_decision"] != "1"],
        "answers": list(answers.values()),
        "answer_files_sha256": files,
        "catalog_sha256": sha256_file(catalog),
        "sampling_manifest_sha256": sha256_file(review / "sampling_manifest.json"),
        "tasks_sha256": sha256_file(review / "tasks.csv"),
        "formal_metrics": None,
    }


def filtered_vectors(index: Path, count: int, keep: list[int]) -> dict:
    """Select matching rows from finite normalized public vector banks.

    Args:
        index: Source public index directory.
        count: Expected source row count.
        keep: Retained row positions in their original order.

    Returns:
        Filtered original-image, crop and title embeddings.

    Raises:
        ValueError: A source vector bank is invalid.
    """
    banks = {}
    with np.load(index / "vectors.npz", allow_pickle=False) as arrays:
        for key in ("whole", "crop", "titles"):
            bank = arrays[key]
            if (
                bank.shape != (count, 2048)
                or not np.isfinite(bank).all()
                or not np.allclose(np.linalg.norm(bank, axis=1), 1, atol=1e-3)
            ):
                raise ValueError("Invalid trial vector bank")
            banks[key] = bank[keep]
    return banks


def reviewed_gallery(trial: Path, review: Path, catalog: Path, output: Path) -> dict:
    """Publish a new filtered bundle without editing the original trial or answers.

    Args:
        trial: Verified public trial showcase root.
        review: Completed human sample folder.
        catalog: Frozen candidate population before review.
        output: New public showcase root; launcher changes happen separately.

    Returns:
        Audit and immutable filtered-index identities.

    Raises:
        ValueError: Review is incomplete or gallery rows and vectors disagree.
        FileExistsError: A version already exists at the output path.
    """
    audit = quality_audit(review, catalog)
    if not audit["complete"]:
        raise ValueError("Complete the existing quality sample before publication")
    access = RuntimeAccess()
    output = access.output(output)
    access.check(trial / "public_index")
    manifest = checked_manifest(trial / "public_index", access)
    candidates = {r["id"]: r for r in load(access.check(catalog))}
    docs = {r["id"]: r for r in manifest["products"]}
    if len(docs) != len(manifest["products"]) or not set(candidates) <= set(docs):
        raise ValueError("Trial does not contain the exact candidate population")
    for row in candidates.values():
        if docs[row["id"]] != row:
            raise ValueError("Trial candidate facts differ from reviewed population")
    for row in docs.values():
        if (
            sha256_file(access.check(PROJECT_ROOT / row["image_path"]))
            != row["image_sha256"]
        ):
            raise ValueError("Public source image changed")
    excluded = {r["product_id"] for r in audit["excluded"]}
    keep = [i for i, r in enumerate(manifest["products"]) if r["id"] not in excluded]
    banks = filtered_vectors(trial / "public_index", len(docs), keep)
    if output.exists():
        raise FileExistsError("Do not overwrite an existing gallery version")
    (output / "public_index").mkdir(parents=True)
    np.savez_compressed(output / "public_index/vectors.npz", **banks)
    manifest = {
        **manifest,
        "products": [manifest["products"][i] for i in keep],
        "supported_types": {
            k: v for k, v in manifest["supported_types"].items() if k not in excluded
        },
        "samples": [r for r in manifest["samples"] if r["id"] not in excluded],
        "formal_metrics": None,
        "vectors_sha256": sha256_file(output / "public_index/vectors.npz"),
    }
    for key in ("manifest_sha256", "content_id"):
        manifest.pop(key)
    manifest["content_id"] = digest(manifest)
    manifest["manifest_sha256"] = digest(manifest)
    atomic_json(output / "public_index/manifest.json", manifest)
    receipt = {
        "audit": audit,
        "baseline_products": len(docs) - len(candidates),
        "added_products": len(candidates) - len(excluded),
        "products": len(keep),
        "quality_review_is_not_complete_population_certification": True,
        "excluded_ids": sorted(excluded),
        "launcher_changed": False,
        "source_trial_sha256": sha256_file(trial / "public_index/manifest.json"),
        "published_manifest_sha256": sha256_file(output / "public_index/manifest.json"),
    }
    atomic_json(output / "quality_publication.json", receipt)
    return receipt
