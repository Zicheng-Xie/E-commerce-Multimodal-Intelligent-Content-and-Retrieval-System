"""Deterministic expansion and validation of official-split development lists."""

import hashlib
from collections import Counter

LEGACY_SPEC = dict(
    train_images=211,
    validation_images=106,
    min_train_instances=20,
    min_validation_instances=10,
)


def order(image_id):
    return hashlib.sha256(image_id.encode()).hexdigest(), image_id


def counts(rows):
    return Counter(o["category_id"] for row in rows for o in row["objects"])


def validate_subsets(source, spec):
    for split, minimum in [
        ("train", spec["min_train_instances"]),
        ("validation", spec["min_validation_instances"]),
    ]:
        rows = source[split]
        if len(rows) != spec[f"{split}_images"]:
            raise ValueError("Declared subset size mismatch")
        if len({r["image_id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate image ID")
        if len({r["image_sha256"] for r in rows}) != len(rows):
            raise ValueError("Duplicate image bytes within split")
        if any(
            r["split"] != split
            or not r["eligible"]
            or not r["objects"]
            or any(
                not o.get("eligible", True) or o["category_id"] not in range(1, 14)
                for o in r["objects"]
            )
            for r in rows
        ):
            raise ValueError("Split/quality/category mismatch")
        distribution = counts(rows)
        if any(distribution[c] < minimum for c in range(1, 14)):
            raise ValueError("Insufficient class coverage")
    if {r["image_sha256"] for r in source["train"]} & {
        r["image_sha256"] for r in source["validation"]
    }:
        raise ValueError("Train/validation byte collision")


def select_ids(metadata, original, target, minimum):
    """Metadata already contains one canonical candidate per image SHA-256."""
    selected = [r["image_id"] for r in original]
    totals = counts(original)
    candidates = sorted(metadata, key=lambda r: order(r["image_id"]))
    if len(selected) > target:
        raise ValueError("Target cannot remove original images")
    chosen = set(selected)
    for row in candidates:
        if row["image_id"] not in chosen and any(
            totals[int(c)] < minimum for c in row["counts"]
        ):
            selected.append(row["image_id"])
            chosen.add(row["image_id"])
            totals.update({int(c): n for c, n in row["counts"].items()})
    if len(selected) > target or any(totals[c] < minimum for c in range(1, 14)):
        raise ValueError("Coverage cannot fit target")
    for row in candidates:
        if len(selected) == target:
            break
        if row["image_id"] not in chosen:
            selected.append(row["image_id"])
            chosen.add(row["image_id"])
    if len(selected) != target:
        raise ValueError("Insufficient unique eligible images")
    return selected
