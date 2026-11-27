"""Freeze an expanded train list without moving official splits or changing GT."""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.segmentation_subsets import (
    counts,
    order,
    select_ids,
    validate_subsets,
)


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def distribution(rows):
    result = dict(
        images=len(rows),
        instances=sum(counts(rows).values()),
        categories=dict(counts(rows)),
    )
    for key in ["occlusion", "viewpoint", "scale", "zoom_in"]:
        result[key] = dict(
            Counter(str(o.get(key, "missing")) for r in rows for o in r["objects"])
        )
    result["image_size"] = dict(
        Counter(
            (
                "small"
                if r["width"] * r["height"] < 250000
                else "medium" if r["width"] * r["height"] < 750000 else "large"
            )
            for r in rows
        )
    )
    result["size_bins_pixels"] = [250000, 750000]
    return result


def main(args):
    started = time.time()
    budget = json.loads(args.budget.read_text())

    def check_budget():
        if time.time() >= budget["started_unix"] + budget["budget_seconds"]:
            raise TimeoutError(
                "Preflight budget exhausted; no expansion training started"
            )

    check_budget()
    release = json.loads((args.data / "manifest.json").read_text())
    original = json.loads(args.original.read_text())
    validate_subsets(
        original,
        dict(
            train_images=211,
            validation_images=106,
            min_train_instances=20,
            min_validation_instances=10,
        ),
    )
    base = {r["image_id"]: r for r in original["train"]}
    base_sha = {r["image_sha256"]: r["image_id"] for r in original["train"]}
    held_out = {r["image_sha256"]: r["image_id"] for r in original["validation"]}
    canonical, excluded, seen_ids, base_seen = {}, [], set(), set()
    digest = hashlib.sha256()
    with (args.data / "train.jsonl").open("rb") as handle:
        for index, line in enumerate(handle):
            if index % 1024 == 0:
                check_budget()
            digest.update(line)
            row = json.loads(line)
            ident = row["image_id"]
            if ident in seen_ids or row["split"] != "train":
                raise ValueError("Duplicate ID or non-train source row")
            seen_ids.add(ident)
            if ident in base:
                if row != base[ident]:
                    raise ValueError("Original train record changed")
                base_seen.add(ident)
                continue
            if not row["eligible"]:
                continue
            sha = row["image_sha256"]
            reason = (
                "validation_byte_collision"
                if sha in held_out
                else "original_train_byte_duplicate" if sha in base_sha else None
            )
            if reason:
                excluded.append(
                    dict(
                        image_id=ident,
                        reason=reason,
                        image_sha256=sha,
                        canonical_id=(held_out if sha in held_out else base_sha)[sha],
                    )
                )
                continue
            meta = dict(image_id=ident, counts=dict(counts([row])), image_sha256=sha)
            prior = canonical.get(sha)
            if prior is not None:
                winner, loser = sorted(
                    [prior, meta], key=lambda r: order(r["image_id"])
                )
                excluded.append(
                    dict(
                        image_id=loser["image_id"],
                        reason="candidate_train_byte_duplicate",
                        image_sha256=sha,
                        canonical_id=winner["image_id"],
                    )
                )
                canonical[sha] = winner
            else:
                canonical[sha] = meta
    if digest.hexdigest() != release["files"]["train.jsonl"] or base_seen != set(base):
        raise ValueError("Release hash mismatch or missing original image")
    ids = select_ids(canonical.values(), original["train"], args.images, args.minimum)
    wanted = set(ids)
    selected, second_digest = {}, hashlib.sha256()
    with (args.data / "train.jsonl").open("rb") as handle:
        for index, line in enumerate(handle):
            if index % 1024 == 0:
                check_budget()
            second_digest.update(line)
            row = json.loads(line)
            if row["image_id"] in wanted:
                selected[row["image_id"]] = row
    if second_digest.hexdigest() != digest.hexdigest():
        raise ValueError("Release changed during selection")
    train = [selected[ident] for ident in ids]
    source = dict(
        train=train,
        validation=original["validation"],
        train_counts=dict(counts(train)),
        validation_counts=dict(counts(original["validation"])),
    )
    spec = dict(
        train_images=args.images,
        validation_images=106,
        min_train_instances=args.minimum,
        min_validation_instances=10,
    )
    validate_subsets(source, spec)
    for row in train + original["validation"]:
        check_budget()
        if any(
            sha256_file(Path(row[key + "_path"])) != row[key + "_sha256"]
            for key in ["image", "annotation"]
        ):
            raise ValueError("Selected source file changed")
    args.output.mkdir(parents=True, exist_ok=False)
    dump(args.output / "subsets.json", source)
    dump(
        args.output / "distribution.json",
        dict(
            original_train=distribution(original["train"]),
            expanded_train=distribution(train),
            validation=distribution(original["validation"]),
        ),
    )
    dump(
        args.output / "exclusions.json",
        dict(
            counts=dict(Counter(r["reason"] for r in excluded)),
            records=sorted(excluded, key=lambda r: r["image_id"]),
        ),
    )
    weak = {
        str(c): [
            dict(image_id=r["image_id"], annotation_path=r["annotation_path"])
            for r in sorted(train, key=lambda r: order(r["image_id"]))
            if any(o["category_id"] == c for o in r["objects"])
        ][:6]
        for c in [2, 5]
    }
    dump(args.output / "weak_audit_candidates.json", weak)
    manifest = dict(
        spec=spec,
        release_manifest_sha256=sha256_file(args.data / "manifest.json"),
        parent_subsets_sha256=sha256_file(args.original),
        files={p.name: sha256_file(p) for p in sorted(args.output.iterdir())},
        selection="retain_211_then_hash_order_class_coverage_then_hash_fill; one image per byte hash",
        source_rows=len(seen_ids),
        eligible_unique_candidates=len(canonical),
        selected_files_verified=len(train) + 106,
        test_used=False,
        elapsed_seconds=time.time() - started,
    )
    dump(args.output / "manifest.json", manifest)
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data", type=Path, default=Path("data/module3_segmentation_official_v2")
    )
    p.add_argument(
        "--original",
        type=Path,
        default=Path("artifacts/module3_learning_v1/subsets.json"),
    )
    p.add_argument("--images", type=int, default=1000)
    p.add_argument("--minimum", type=int, default=50)
    p.add_argument("--budget", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
