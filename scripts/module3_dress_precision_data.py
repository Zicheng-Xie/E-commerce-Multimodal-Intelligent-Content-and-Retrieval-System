"""Seal mining and two-tier confirmation manifests for the precision study."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from module3_dress_admission_isolate import _exclusions
from module3_dress_hard_data import OFFICIAL, ROOT as HARD_ROOT
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_rank_capture import _write_rows
from multimodal_ecommerce.grounded_segmentation import iter_rows
from multimodal_ecommerce.segmentation import sha256_file


ROOT = Path("artifacts/module3_dress_precision_v2")
SEED = "module3_dress_precision_v2"
MINING_BATCH_SIZES = (1024, 512, 512, 512, 512)
COUNTS = dict(legacy=2048, calibration=1024, development=500, formal=5000, reviewed=1000,
              image_confirmation=2000, group_confirmation=341, mining=sum(MINING_BATCH_SIZES))
LEGACY_ROLES = dict(legacy="train", calibration="calibration", development="development",
                    formal="formal", reviewed="confirmation")
STRATUM_WEIGHTS = {"separates": 2, "upper_only": 1, "dress": 1}


def rows(root, role):
    if role not in COUNTS:
        raise ValueError("Unknown precision study role: " + role)
    return list(iter_rows(Path(root) / "subsets" / f"{role}.jsonl"))


def _order(image_id, role):
    return sha256(f"{SEED}:{role}:{image_id}".encode()).hexdigest(), image_id


def _pair(row):
    raw = Path(row["annotation_path"]).read_bytes()
    if sha256(raw).hexdigest() != row["annotation_sha256"]:
        raise ValueError("Annotation changed: " + row["image_id"])
    pair_id = json.loads(raw)["pair_id"]
    if isinstance(pair_id, bool) or not isinstance(pair_id, int) or pair_id < 1:
        raise ValueError("Invalid official pair_id: " + row["image_id"])
    if "pair_id" in row and row["pair_id"] != pair_id:
        raise ValueError("Frozen pair_id differs from official annotation: " + row["image_id"])
    return pair_id


def _eligible(path, split):
    return (row for row in iter_rows(path) if row["split"] == split and row["eligible"])


def _stratum(row):
    all_labels = {item["category_id"] for item in row["objects"]}
    labels = {item["category_id"] for item in row["objects"] if item.get("eligible", True)}
    if any(10 <= label <= 13 for label in labels):
        return "dress"
    if any(label >= 10 for label in all_labels) or not any(1 <= label <= 6 for label in labels):
        return None
    if 9 in labels:
        return "separates"
    if 9 not in all_labels:
        return "upper_only"
    return None


def _confirmation(validation, excluded_ids, excluded_hashes):
    known_groups = {row["pair_id"] for row in validation
                    if row["image_id"] in excluded_ids or row["image_sha256"] in excluded_hashes}
    unavailable = excluded_hashes | {row["image_sha256"] for row in validation
                                    if row["image_id"] in excluded_ids}
    available = [row for row in validation if row["image_id"] not in excluded_ids
                 and row["image_sha256"] not in unavailable]
    groups = []
    used = set()
    for row in sorted(available, key=lambda r: _order(r["image_id"], "group_confirmation")):
        if row["pair_id"] not in known_groups and row["image_sha256"] not in used:
            groups.append(row)
            used.add(row["image_sha256"])
    reserved = {row["pair_id"] for row in groups}
    if len(groups) != COUNTS["group_confirmation"] or len(reserved) != 70:
        raise ValueError(f"Untouched-group cohort differs from the approved count: {len(groups)} images, {len(reserved)} groups")
    images = []
    for row in sorted(available, key=lambda r: _order(r["image_id"], "image_confirmation")):
        if row["pair_id"] in reserved or row["image_sha256"] in used:
            continue
        images.append(row)
        used.add(row["image_sha256"])
        if len(images) == COUNTS["image_confirmation"]:
            break
    return images, groups, known_groups


def _mining(path, excluded_ids, excluded_hashes, excluded_groups):
    pools = {name: [] for name in STRATUM_WEIGHTS}
    for row in _eligible(path, "train"):
        if row["image_id"] in excluded_ids or row["image_sha256"] in excluded_hashes:
            continue
        group = _stratum(row)
        if group is not None:
            # Retain the few sorting and identity fields until selection is complete.
            pools[group].append({key: row[key] for key in ("image_id", "image_sha256", "annotation_path", "annotation_sha256")})
    queues = {name: iter(sorted(pool, key=lambda r: _order(r["image_id"], name)))
              for name, pool in pools.items()}
    groups = set(excluded_groups)
    hashes = set(excluded_hashes)
    chosen = {}
    for batch, size in enumerate(MINING_BATCH_SIZES):
        for name, weight in STRATUM_WEIGHTS.items():
            needed = size * weight // 4
            for row in queues[name]:
                checksum = row["image_sha256"]
                if checksum in hashes:
                    continue
                pair_id = _pair(row)
                if pair_id in groups:
                    continue
                groups.add(pair_id)
                hashes.add(checksum)
                chosen[row["image_id"]] = dict(batch=batch, cohort=name, pair_id=pair_id)
                needed -= 1
                if not needed:
                    break
            if needed:
                raise ValueError(f"Mining batch {batch} lacks {needed} suitable {name} groups")
    full_rows = {row["image_id"]: row for row in _eligible(path, "train") if row["image_id"] in chosen}
    return [dict(full_rows[image_id], **identity) for image_id, identity in chosen.items()]


def _audit(roles, train_pairs, exposed_val_pairs):
    used_hashes = set()
    used_ids = set()
    for role, items in roles.items():
        expected = "train" if role in ("mining", "legacy", "calibration") else "validation"
        hashes = {row["image_sha256"] for row in items}
        ids = {row["image_id"] for row in items}
        if (len(items) != COUNTS[role] or len(hashes) != len(items) or len(ids) != len(items)
                or used_hashes & hashes or used_ids & ids or any(row["split"] != expected for row in items)):
            raise ValueError("Duplicate, wrong split or incomplete precision cohort: " + role)
        used_hashes.update(hashes)
        used_ids.update(ids)
    mining_groups = {r["pair_id"] for r in roles["mining"]}
    if len(mining_groups) != COUNTS["mining"] or mining_groups & train_pairs:
        raise ValueError("Mining product overlap with training or calibration")
    if {r["pair_id"] for r in roles["legacy"]} & {r["pair_id"] for r in roles["calibration"]}:
        raise ValueError("Legacy training and calibration share product groups")
    group_confirmation = {r["pair_id"] for r in roles["group_confirmation"]}
    image_confirmation = {r["pair_id"] for r in roles["image_confirmation"]}
    if group_confirmation & (image_confirmation | exposed_val_pairs):
        raise ValueError("Untouched product groups leaked to another validation cohort")


def prepare(root=ROOT):
    root = Path(root)
    historical = {role: HARD_ROOT / "subsets" / f"{name}.jsonl" for role, name in LEGACY_ROLES.items()}
    official_train, official_val = OFFICIAL / "train.jsonl", OFFICIAL / "validation.jsonl"
    sources = {str(path): sha256_file(path) for path in (official_train, official_val, *historical.values())}
    folder = root / "subsets"
    marker = folder / "manifest.json"
    if marker.is_file():
        existing = read(marker)
        if (existing["seed"] != SEED or existing["sources"] != sources or existing["images"] != COUNTS
                or existing["mining_batch_sizes"] != list(MINING_BATCH_SIZES)):
            raise ValueError("Frozen precision manifest sources changed")
        for role, checksum in existing["hashes"].items():
            if sha256_file(folder / f"{role}.jsonl") != checksum:
                raise ValueError("Frozen precision manifest changed: " + role)
        return existing

    previous = read(HARD_ROOT / "subsets" / "manifest.json")["hashes"]
    if any(sources[str(path)] != previous[LEGACY_ROLES[role]] for role, path in historical.items()):
        raise ValueError("Prior hard-negative experiment manifests changed")
    roles = {role: [dict(row, pair_id=_pair(row)) for row in iter_rows(path)] for role, path in historical.items()}
    ids, hashes, exposures, demo_assets = _exclusions(root)
    ids.update(r["image_id"] for items in roles.values() for r in items)
    hashes.update(r["image_sha256"] for items in roles.values() for r in items)
    validation = [dict(row, pair_id=_pair(row)) for row in _eligible(official_val, "validation")]
    images, groups, exposed_val_pairs = _confirmation(validation, ids, hashes)
    roles.update(image_confirmation=images, group_confirmation=groups)
    train_pairs = {r["pair_id"] for role in ("legacy", "calibration") for r in roles[role]}
    roles["mining"] = _mining(official_train, ids, hashes | {r["image_sha256"] for r in validation}, train_pairs)
    _audit(roles, train_pairs, exposed_val_pairs)
    folder.mkdir(parents=True, exist_ok=True)
    for role, items in roles.items():
        _write_rows(folder / f"{role}.jsonl", items)
    mining_counts = [dict(Counter(r["cohort"] for r in roles["mining"] if r["batch"] == i))
                     for i in range(len(MINING_BATCH_SIZES))]
    result = dict(seed=SEED, images=COUNTS, sources=sources, historical_exposures=exposures,
                  demo_assets=demo_assets, mining_batch_sizes=list(MINING_BATCH_SIZES), mining_batch_strata=mining_counts,
                  confirmation_groups={role: len({r["pair_id"] for r in roles[role]})
                                       for role in ("image_confirmation", "group_confirmation")},
                  hashes={role: sha256_file(folder / f"{role}.jsonl") for role in COUNTS})
    atomic_json(marker, result)
    return result
