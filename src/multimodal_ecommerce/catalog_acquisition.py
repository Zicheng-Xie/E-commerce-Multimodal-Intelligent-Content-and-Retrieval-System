"""Prepare bounded development catalogs without opening final evaluation media."""

from __future__ import annotations

import hashlib
import heapq
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx
import ijson
from PIL import Image

from multimodal_ecommerce.business_acceptance import FINE_TYPES, product_family_keys
from multimodal_ecommerce.evaluation_access import require_data_access
from multimodal_ecommerce.holdout_data import fingerprints, is_exposed
from multimodal_ecommerce.safety import PROJECT_ROOT, ensure_output_path, sha256_file
from multimodal_ecommerce.selected_runtime_io import atomic_json, digest, load
from multimodal_ecommerce.taxonomy import normalize_label

BASELINE = (
    PROJECT_ROOT
    / "artifacts/module2_selected_runtime_20261110"
    / "ecommerce_expansion_20261113/showcase/public_index/manifest.json"
)
SOURCE = (
    PROJECT_ROOT
    / "Alibaba阿里算法实习/多模态电商数据/product1m_product5m_train_id_label.json"
)
MAX_BYTES = 12 * 1024 * 1024
QUOTAS = {
    label: (8 if group == "家居日用" else 6)
    for group, labels in FINE_TYPES.items()
    for label in labels
}


def image_url(value: str) -> str:
    """Accept only the source image CDN, upgrading HTTP and validating redirects.

    Args:
        value: Original or redirected public image URL.

    Returns:
        HTTPS URL with no embedded credentials or fragment.

    Raises:
        ValueError: The URL targets another host, port or protocol.
    """
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname != "img.alicdn.com"
        or any((parsed.username, parsed.password))
        or parsed.port not in {None, 80, 443}
        or not parsed.path.startswith("/")
    ):
        raise ValueError("Only public img.alicdn.com images are allowed")
    return urlunsplit(("https", "img.alicdn.com", parsed.path, parsed.query, ""))


def exclusion_guard(current_output: Path | None = None) -> dict:
    """Build a fail-closed exclusion snapshot from explicitly permitted metadata.

    Args:
        current_output: Resumed batch whose own journal is validated separately.

    Returns:
        Source identities, family keys, signatures and hashes of all inputs read.

    Raises:
        ValueError: The current public index is invalid or metadata is incomplete.
    """
    registry = load(PROJECT_ROOT / "configs/evaluation_registry.json")
    catalogs = sorted(
        (PROJECT_ROOT / "data").glob("module2_ecommerce_expansion_*/catalog.json")
    )
    catalogs = [p for p in catalogs if p.parent != current_output]
    require_data_access(catalogs + [BASELINE], "development", registry)
    paths = [PROJECT_ROOT / "configs/evaluation_registry.json", BASELINE, *catalogs]
    ids: set[str] = set()
    families: set[str] = set()
    signatures: dict[str, dict] = {}
    hashes: set[str] = set()
    baseline = load(BASELINE)
    if (
        digest({k: v for k, v in baseline.items() if k != "manifest_sha256"})
        != baseline["manifest_sha256"]
    ):
        raise ValueError("Public baseline manifest changed")
    # These are exclusion-only metadata; never dereference their image paths.
    for name in registry["exclusion_metadata_allowlist"]:
        path = PROJECT_ROOT / name
        require_data_access([path], "exclusion_metadata", registry)
        paths.append(path)
        if path.suffix == ".jsonl":
            rows = [
                json.loads(line)
                for line in path.read_text().splitlines()
                if line.strip()
            ]
            for row in rows:
                ids.add(str(row.get("source_id") or row["id"].rsplit("/", 1)[-1]))
                families.update(row.get("family_keys", []))
                if row.get("image_sha256"):
                    hashes.add(row["image_sha256"])
                if row.get("fingerprints"):
                    sig = row["fingerprints"]
                    signatures[sig["sha256"]] = sig
        else:
            metadata = load(path)
            ids.update(str(value) for value in metadata["product_source_ids"])
            families.update(metadata["family_keys"])
            for sig in metadata["image_fingerprints"]:
                signatures[sig["sha256"]] = sig
    # Previously acquired development pixels are allowed; sealed pixels are not.
    for row in baseline["products"] + [row for path in catalogs for row in load(path)]:
        ids.add(row["id"].rsplit("/", 1)[-1])
        families.update(product_family_keys(row))
        path = (PROJECT_ROOT / row["image_path"]).resolve()
        require_data_access([path], "development", registry)
        if sha256_file(path) != row["image_sha256"]:
            raise ValueError("Previously acquired image changed")
        sig = fingerprints(path)
        signatures[sig["sha256"]] = sig
    hashes.update(signatures)
    return {
        "ids": ids,
        "families": families,
        "signatures": list(signatures.values()),
        "hashes": hashes,
        "inputs": {str(p.relative_to(PROJECT_ROOT)): sha256_file(p) for p in paths},
    }


def select_candidates(
    source: Path,
    guard: dict,
    quotas: dict[str, int],
    seed: int,
    reserve_factor: int = 5,
) -> tuple[list[dict], dict]:
    """Stream the entire training metadata using deterministic stratified reservoirs.

    Args:
        source: Public training JSON object, never heldout input.
        guard: Exclusion snapshot prepared before selection.
        quotas: Exact product-type counts for the acquisition target.
        seed: Fixed selection seed independent of scores or answers.
        reserve_factor: Bounded backup count for failed URLs and duplicates.

    Returns:
        Ranked candidate metadata and source-scan counts; no model predictions.
    """
    heaps: dict[str, list] = {label: [] for label in quotas}
    counts: Counter = Counter()
    with source.open("rb") as handle:
        for source_id, row in ijson.kvitems(handle, ""):
            counts["scanned"] += 1
            label = normalize_label(str(row.get("label", "")))
            if label not in heaps:
                continue
            counts["in_scope"] += 1
            if (
                not re.fullmatch(r"[0-9]+", source_id)
                or source_id in guard["ids"]
                or not isinstance(row.get("title"), str)
                or not row["title"].strip()
            ):
                counts["excluded_identity_or_invalid"] += 1
                continue
            try:
                url = image_url(row.get("url") or "")
            except ValueError:
                counts["invalid_url"] += 1
                continue
            family = product_family_keys(dict(row, source_id=source_id))
            if family & guard["families"]:
                counts["excluded_family"] += 1
                continue
            entry = (
                -int(hashlib.sha256(f"{seed}:{source_id}".encode()).hexdigest(), 16),
                source_id,
                {
                    "source_id": source_id,
                    "title": row["title"],
                    "url": url,
                    "fine_type": label,
                    "family_keys": sorted(family),
                },
            )
            if len(heaps[label]) < quotas[label] * reserve_factor:
                heapq.heappush(heaps[label], entry)
            elif entry[:2] > heaps[label][0][:2]:
                heapq.heapreplace(heaps[label], entry)
    selected = [
        entry[2]
        for label in sorted(heaps)
        for entry in sorted(heaps[label], key=lambda e: (-e[0], e[1]))
    ]
    return selected, dict(counts)


def fetch_image(client: httpx.Client, url: str, destination: Path) -> dict:
    """Stream a bounded image, following only explicitly validated CDN redirects.

    Args:
        client: HTTP transport with bounded timeouts and automatic redirects disabled.
        url: Public source URL.
        destination: New staging file; renamed only after exclusion checks.

    Returns:
        Decoded image fingerprint after dimensions and byte size validation.

    Raises:
        ValueError: Redirect, size, content type or image dimensions are invalid.
        httpx.HTTPError: The source request fails.
    """
    for _ in range(4):
        url = image_url(url)
        with client.stream("GET", url) as response:
            if response.is_redirect:
                url = image_url(urljoin(url, response.headers["location"]))
                continue
            response.raise_for_status()
            if not response.headers.get("content-type", "").startswith("image/"):
                raise ValueError("Source is not an image")
            total = 0
            with destination.open("xb") as handle:
                for chunk in response.iter_bytes():
                    total += len(chunk)
                    if total > MAX_BYTES:
                        raise ValueError("Image exceeds byte limit")
                    handle.write(chunk)
            with Image.open(destination) as image:
                if image.format not in {"JPEG", "PNG", "WEBP"}:
                    raise ValueError("Unsupported browser image format")
                if min(image.size) < 64 or image.width * image.height > 25_000_000:
                    raise ValueError("Image dimensions outside allowed range")
                image.verify()
            return fingerprints(destination)
    raise ValueError("Too many redirects")


def prepare(output: Path) -> dict:
    """Freeze a new development-only acquisition plan without downloading images.

    Args:
        output: New version directory beneath the dedicated data expansion prefix.

    Returns:
        Plan including quotas, provenance hashes and bounded backup candidates.

    Raises:
        FileExistsError: An existing plan must not be replaced.
    """
    output = expansion_output(output)
    if output.exists():
        raise FileExistsError("Use a new output version; existing plans are immutable")
    guard = exclusion_guard(output)
    before = SOURCE.stat()
    rows, counts = select_candidates(SOURCE, guard, QUOTAS, 20261213)
    source_hash = sha256_file(SOURCE)
    if (before.st_size, before.st_mtime_ns) != (
        SOURCE.stat().st_size,
        SOURCE.stat().st_mtime_ns,
    ):
        raise ValueError("Source changed during planning")
    plan = {
        "format": 1,
        "role": "development_only_catalog_acquisition",
        "seed": 20261213,
        "target": sum(QUOTAS.values()),
        "quotas": QUOTAS,
        "candidates": rows,
        "source": str(SOURCE.relative_to(PROJECT_ROOT)),
        "source_sha256": source_hash,
        "exclusion_inputs": guard["inputs"],
        "counts": counts,
        "models_run": False,
        "active_platform_changed": False,
        "formal_metrics": None,
    }
    plan["plan_sha256"] = digest(plan)
    output.mkdir(parents=True)
    atomic_json(output / "plan.json", plan)
    return plan


def expansion_output(path: Path) -> Path:
    """Restrict writes to a new catalog version, never an evaluation directory.

    Args:
        path: Proposed acquisition directory.

    Returns:
        Checked absolute destination.

    Raises:
        ValueError: The directory is outside the owned expansion prefix.
    """
    output = ensure_output_path(path)
    if output.parent != PROJECT_ROOT / "data" or not output.name.startswith(
        "module2_ecommerce_expansion_"
    ):
        raise ValueError("Use data/module2_ecommerce_expansion_<version>")
    return output


def restore_attempts(output: Path, plan: dict, state: dict, guard: dict) -> tuple:
    """Validate resumed identities and assets without opening network connections.

    Args:
        output: Owned version directory.
        plan: Immutable metadata selection.
        state: Existing attempt journal.
        guard: Exclusion snapshot extended with accepted fingerprints.

    Returns:
        Attempted identities, public rows and accepted counts by type.

    Raises:
        ValueError: A journal entry or previously accepted asset changed.
    """
    if state["plan_sha256"] != plan["plan_sha256"]:
        raise ValueError("Resume state belongs to another plan")
    if state.get("state_sha256") != digest(
        {k: v for k, v in state.items() if k != "state_sha256"}
    ):
        raise ValueError("Resume journal changed")
    allowed = {row["source_id"]: row for row in plan["candidates"]}
    attempted: set[str] = set()
    counts: Counter = Counter()
    rows = []
    for item in state["attempts"]:
        sid = item["source_id"]
        if (
            sid not in allowed
            or sid in attempted
            or item["status"] not in {"accepted", "rejected"}
        ):
            raise ValueError("Invalid or duplicate resume task")
        attempted.add(sid)
        if item["status"] != "accepted":
            continue
        row = item["record"]
        path = (PROJECT_ROOT / row["image_path"]).resolve()
        if (
            path.parent != output / "media"
            or path.stem != sid
            or path.suffix not in {".jpg", ".png", ".webp"}
        ):
            raise ValueError("Previously accepted media path changed")
        expected = {
            "id": "expanded/ecommerce/" + sid,
            "title": allowed[sid]["title"],
            "image_path": str(path.relative_to(PROJECT_ROOT)),
            "image_sha256": sha256_file(path),
        }
        if row != expected:
            raise ValueError("Previously accepted media or identity changed")
        signature = fingerprints(path)
        if (
            is_exposed(signature, guard["signatures"], 4)
            or set(allowed[sid]["family_keys"]) & guard["families"]
        ):
            raise ValueError("Previously accepted media intersects exclusions")
        guard["signatures"].append(signature)
        guard["families"].update(allowed[sid]["family_keys"])
        rows.append(row)
        counts[allowed[sid]["fine_type"]] += 1
    return attempted, rows, counts


def acquire_candidate(
    client: httpx.Client, candidate: dict, output: Path, guard: dict
) -> dict:
    """Publish one candidate only after image and exclusion validation.

    Args:
        client: Bounded CDN-only transport.
        candidate: Frozen public metadata.
        output: Owned version directory.
        guard: Exclusion snapshot extended only on success.

    Returns:
        Accepted public row or explicit rejection reason.
    """
    sid = candidate["source_id"]
    item = {"source_id": sid, "status": "rejected", "reason": ""}
    temporary = output / "media" / f"{sid}.partial"
    temporary.unlink(missing_ok=True)
    try:
        if sid in guard["ids"] or set(candidate["family_keys"]) & guard["families"]:
            raise ValueError("Source identity or family excluded")
        signature = fetch_image(client, candidate["url"], temporary)
        if signature["sha256"] in guard["hashes"] or is_exposed(
            signature, guard["signatures"], 4
        ):
            raise ValueError("Exact or near-duplicate image excluded")
        with Image.open(temporary) as image:
            suffix = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}[str(image.format)]
        destination = output / "media" / f"{sid}{suffix}"
        temporary.replace(destination)
        row = {
            "id": "expanded/ecommerce/" + sid,
            "title": candidate["title"],
            "image_path": str(destination.relative_to(PROJECT_ROOT)),
            "image_sha256": signature["sha256"],
        }
        guard["signatures"].append(signature)
        guard["families"].update(candidate["family_keys"])
        item.update(status="accepted", record=row)
    except (httpx.HTTPError, ValueError, OSError, Image.DecompressionBombError) as exc:
        item["reason"] = type(exc).__name__ + ": " + str(exc)[:240]
    finally:
        temporary.unlink(missing_ok=True)
    return item


def acquire(output: Path) -> dict:
    """Resume a frozen plan, validating exclusions before any model sees images.

    Args:
        output: Existing version directory containing its immutable plan.

    Returns:
        Acquisition receipt; candidates remain inactive with no quality score.

    Raises:
        ValueError: Plan, source, exclusions or accepted media changed.
    """
    output = expansion_output(output)
    plan = load(output / "plan.json")
    if (
        digest({k: v for k, v in plan.items() if k != "plan_sha256"})
        != plan["plan_sha256"]
    ):
        raise ValueError("Acquisition plan changed")
    guard = exclusion_guard(output)
    if (
        guard["inputs"] != plan["exclusion_inputs"]
        or sha256_file(SOURCE) != plan["source_sha256"]
    ):
        raise ValueError("Source or exclusion snapshot changed; prepare a new version")
    state_path = output / "state.json"
    state = (
        load(state_path)
        if state_path.exists()
        else {"plan_sha256": plan["plan_sha256"], "attempts": []}
    )
    if not state_path.exists():
        state["state_sha256"] = digest(state)
    attempted, rows, counts = restore_attempts(output, plan, state, guard)
    (output / "media").mkdir(exist_ok=True)
    with httpx.Client(
        timeout=httpx.Timeout(20, connect=10),
        follow_redirects=False,
        trust_env=False,
        headers={"User-Agent": "MultimodalCatalog/1.0"},
    ) as client:
        for candidate in plan["candidates"]:
            if (
                candidate["source_id"] in attempted
                or counts[candidate["fine_type"]]
                >= plan["quotas"][candidate["fine_type"]]
            ):
                continue
            item = acquire_candidate(client, candidate, output, guard)
            if item["status"] == "accepted":
                rows.append(item["record"])
                counts[candidate["fine_type"]] += 1
            state["attempts"].append(item)
            state["state_sha256"] = digest(
                {k: v for k, v in state.items() if k != "state_sha256"}
            )
            atomic_json(state_path, state)
            print(
                f"acquisition: {len(rows)}/{plan['target']} accepted; "
                f"{len(state['attempts'])} attempted",
                flush=True,
            )
    if any(
        sha256_file(PROJECT_ROOT / name) != checksum
        for name, checksum in plan["exclusion_inputs"].items()
    ):
        raise ValueError("Exclusion snapshot changed during acquisition")
    atomic_json(output / "catalog.json", rows)
    report = {
        "role": plan["role"],
        "plan_sha256": plan["plan_sha256"],
        "accepted": len(rows),
        "target": plan["target"],
        "per_type": dict(counts),
        "shortfalls": {
            k: n - counts[k] for k, n in plan["quotas"].items() if counts[k] < n
        },
        "attempted": len(state["attempts"]),
        "models_run": False,
        "active_platform_changed": False,
        "formal_metrics": None,
        "catalog_sha256": sha256_file(output / "catalog.json"),
    }
    atomic_json(output / "receipt.json", report)
    return report
