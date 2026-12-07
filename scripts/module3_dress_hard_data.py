"""Seal train-only and official validation roles for the hard-negative experiment."""

from hashlib import sha256
from pathlib import Path

from module3_dress_admission_isolate import _exclusions
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_rank_capture import _write_rows
from multimodal_ecommerce.grounded_segmentation import iter_rows
from multimodal_ecommerce.segmentation import sha256_file

ROOT = Path("artifacts/module3_dress_hard_verifier_v1")
OFFICIAL = Path("data/module3_segmentation_official_v2")
SEED = "module3_dress_hard_verifier_v1"
COUNTS = {"train": 2048, "calibration": 1024, "development": 500, "formal": 5000, "confirmation": 1000}


def order(row, role):
    return sha256(f"{SEED}:{role}:{row['image_id']}".encode()).hexdigest()


def fit_stratum(row):
    objects = [o for o in row["objects"] if o.get("eligible", True)]
    labels = {o["category_id"] for o in objects}
    upper = any(c <= 6 for c in labels)
    dress = any(c >= 10 for c in labels)
    if dress and any(c < 10 for c in labels):
        return "mixed"
    if not dress and upper and 9 in labels:
        return "separates"
    if not dress and any(o["category_id"] <= 6 and o["bbox"][3] >= .4 * row["height"] for o in objects):
        return "long_upper"
    return None


def select_training(old, official):
    def paired(row):
        path = Path(row["annotation_path"])
        if sha256_file(path) != row["annotation_sha256"]:
            raise ValueError("Original annotation changed: " + row["image_id"])
        return read(path)["pair_id"]

    fit = [dict(row, cohort="legacy", pair_id=paired(row)) for row in old]
    used = {row["image_sha256"] for row in fit}
    groups = {row["pair_id"] for row in fit}
    for name, count in (("mixed", 768), ("separates", 512), ("long_upper", 256)):
        eligible = sorted((r for r in official if fit_stratum(r) == name), key=lambda r: order(r, name))
        for row in eligible:
            if row["image_sha256"] in used:
                continue
            pair = paired(row)
            if pair in groups:
                continue
            fit.append(dict(row, cohort=name, pair_id=pair))
            used.add(row["image_sha256"])
            groups.add(pair)
            count -= 1
            if not count:
                break
        if count:
            raise ValueError("Incomplete training stratum: " + name)
    calibration = []
    for row in sorted(official, key=lambda r: order(r, "calibration")):
        if row["image_sha256"] in used:
            continue
        pair = paired(row)
        if pair in groups:
            continue
        calibration.append(dict(row, pair_id=pair))
        groups.add(pair)
        if len(calibration) == COUNTS["calibration"]:
            break
    return fit, calibration


def prepare(study, root):
    folder = root / "subsets"
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "manifest.json"
    sources = {split: sha256_file(OFFICIAL / f"{split}.jsonl") for split in ("train", "validation")}
    sources.update({"original_" + role: sha256_file(study.manifests[role])
                    for role in ("train", "development", "formal")})
    if marker.exists():
        saved = read(marker)
        if saved["sources"] != sources or saved["seed"] != SEED:
            raise ValueError("Frozen cohort source changed")
        for role in COUNTS:
            if sha256_file(folder / f"{role}.jsonl") != saved["hashes"][role]:
                raise ValueError("Frozen cohort changed: " + role)
        return saved
    fit, cal = select_training(study.rows["train"], [
        row for row in iter_rows(OFFICIAL / "train.jsonl") if row["split"] == "train" and row["eligible"]
    ])
    ids, hashes, exposures, demo_assets = _exclusions(root)
    hashes.update(row["image_sha256"] for row in fit + cal)
    eligible = [r for r in iter_rows(OFFICIAL / "validation.jsonl") if r["split"] == "validation"
                and r["eligible"] and r["image_id"] not in ids and r["image_sha256"] not in hashes]
    confirmation = []
    for row in sorted(eligible, key=lambda r: order(r, "confirmation")):
        if row["image_sha256"] in hashes:
            continue
        hashes.add(row["image_sha256"])
        confirmation.append(row)
        if len(confirmation) == COUNTS["confirmation"]:
            break
    roles = dict(train=fit, calibration=cal, development=study.rows["development"],
                 formal=study.rows["formal"], confirmation=confirmation)
    used = set()
    for role, rows in roles.items():
        distinct = {r["image_sha256"] for r in rows}
        if len(rows) != COUNTS[role] or len(distinct) != len(rows) or distinct & used:
            raise ValueError("Unexpected size or cross-role duplicate: " + role)
        used.update(distinct)
        _write_rows(folder / f"{role}.jsonl", rows)
    if {r["pair_id"] for r in fit} & {r["pair_id"] for r in cal}:
        raise ValueError("Training product groups leaked to calibration")
    saved = dict(seed=SEED, images=COUNTS, sources=sources, historical_exposures=exposures,
                 demo_assets=demo_assets, hashes={r: sha256_file(folder / f"{r}.jsonl") for r in COUNTS})
    atomic_json(marker, saved)
    return saved
