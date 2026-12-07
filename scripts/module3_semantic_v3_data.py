"""Prepare semantic-review candidates from immutable image-only predictions."""

from pathlib import Path
import hashlib
import json

import numpy as np

from module3_dress_hard_capture import paths
from module3_tier_v2_capture import Study as ParentStudy
from multimodal_ecommerce.dress_hard_verifier import compact, example
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_repair import classification_targets
from multimodal_ecommerce.grounded_segmentation import (
    digest,
    gt_arrays,
    iter_rows,
    mapped_row,
)
from multimodal_ecommerce.segmentation import sha256_file

ROOT = Path("artifacts/module3_semantic_tiers_v3")
CONFIG = Path("configs/module3_semantic_tiers_v3.json")
HARD_ROOT = Path("artifacts/module3_dress_hard_verifier_v1")
PRECISION_ROOT = Path("artifacts/module3_dress_precision_v2")
COUNTS = dict(
    train=2048,
    calibration=1024,
    mining=3072,
    development=500,
    formal=5000,
    confirmation=1000,
    image_confirmation=2000,
    group_confirmation=341,
)


def order(image_id, index, purpose):
    return hashlib.sha256(
        f"semantic-tiers-v3:{purpose}:{image_id}:{index}".encode()
    ).hexdigest()


def product_group(row):
    """Resolve product metadata offline without passing annotations to models."""
    if "pair_id" in row:
        return row["pair_id"]
    path = Path(row["annotation_path"])
    if sha256_file(path) != row["annotation_sha256"]:
        raise ValueError("Product-group annotation bytes changed")
    return read(path)["pair_id"]


class Data:
    """Separate supervision and scoring metadata from all prediction interfaces."""

    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.parent = ParentStudy(Path("artifacts/module3_supplement_tiers_v2"))
        self.params = read(CONFIG)
        self._rows = {}

    def manifest(self, role):
        if role not in COUNTS:
            raise ValueError("Unsupported semantic study role")
        source = (
            PRECISION_ROOT
            if role in ("mining", "image_confirmation", "group_confirmation")
            else HARD_ROOT
        )
        return source / "subsets" / f"{role}.jsonl"

    def rows(self, role):
        if role not in self._rows:
            values = list(iter_rows(self.manifest(role)))
            split = (
                "train" if role in ("train", "calibration", "mining") else "validation"
            )
            if (
                len(values) != COUNTS[role]
                or len({v["image_id"] for v in values}) != len(values)
                or len({v["image_sha256"] for v in values}) != len(values)
                or any(v["split"] != split for v in values)
            ):
                raise ValueError("Frozen semantic cohort changed")
            self._rows[role] = values
        return self._rows[role]

    def load(self, role, row):
        if role in ("image_confirmation", "group_confirmation"):
            from module3_semantic_v3_fresh import load_fresh

            return load_fresh(self, role, row)
        return self.parent._load(role, row)

    def catalog(self, role):
        directory = self.root / "catalog"
        directory.mkdir(exist_ok=True)
        output = directory / f"{role}.jsonl"
        marker = directory / f"{role}.json"
        identity = dict(
            config_sha256=sha256_file(CONFIG),
            manifest_sha256=sha256_file(self.manifest(role)),
            source_sha256=sha256_file(Path(__file__)),
            baseline_sha256=sha256_file(Path(self.params["baseline_release"])),
        )
        if marker.exists():
            saved = read(marker)
            if saved["identity"] != identity or saved["sha256"] != sha256_file(output):
                raise ValueError("Semantic catalog identity changed")
            return saved
        count = 0
        candidates = positives = negatives = 0
        temporary = output.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            for row in sorted(self.rows(role), key=lambda v: v["image_id"]):
                prediction, vectors, current, probabilities, support, _, capture = (
                    self.load(role, row)
                )
                gt = gt_arrays(mapped_row(row))
                item = example(
                    row["image_id"], prediction, vectors, gt, self.parent.config
                )
                selected = [
                    (
                        int(current["linked_baseline_indices"][i]),
                        float(current["scores"][i]),
                    )
                    for i in np.flatnonzero(current["is_supplement"])
                ]
                native_classes = classification_targets(item.gt_labels, item.mask_ious)
                candidates += len(item.ids)
                positives += int(np.count_nonzero(item.class_targets == 3))
                negatives += int(np.count_nonzero(np.isin(item.class_targets, [1, 2])))
                source = (
                    self.root
                    if role in ("image_confirmation", "group_confirmation")
                    else PRECISION_ROOT if role == "mining" else HARD_ROOT
                )
                pred_path, feature_path, _ = paths(source, role, row)
                value = dict(
                    image_id=row["image_id"],
                    split=row["split"],
                    pair_id=product_group(row),
                    image_path=row["image_path"],
                    image_sha256=row["image_sha256"],
                    width=row["width"],
                    height=row["height"],
                    prediction_path=str(pred_path),
                    feature_path=str(feature_path),
                    source_receipt_sha256=digest(capture),
                    native_count=len(item.labels),
                    native_classes=native_classes.tolist(),
                    labels=item.labels.tolist(),
                    native_scores=item.scores.tolist(),
                    gt_labels=item.gt_labels.tolist(),
                    mask_ious=item.mask_ious.tolist(),
                    candidate_ids=item.ids.tolist(),
                    targets=item.class_targets.tolist(),
                    raw_supplement_scores=item.supplement_scores.tolist(),
                    old_dual_links=list(item.old_links),
                    current_supplements=selected,
                    hard_probabilities={str(i): p for i, p in probabilities.items()},
                    baseline=compact(item, selected),
                )
                stream.write(
                    json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
                count += 1
                if count % 250 == 0:
                    print("CATALOG", role, count, flush=True)
        temporary.replace(output)
        result = dict(
            role=role,
            images=count,
            candidates=candidates,
            clear_dress=positives,
            clear_other=negatives,
            identity=identity,
            sha256=sha256_file(output),
        )
        atomic_json(marker, result)
        print("CATALOG_DONE", result, flush=True)
        return result

    def records(self, role):
        self.catalog(role)
        return iter_rows(self.root / "catalog" / f"{role}.jsonl")

    def teacher_pilot(self):
        self.catalog("train")
        pools = {3: [], 0: []}
        for row in self.records("train"):
            hard = {int(i) for i in row["hard_probabilities"]}
            for index, kind in enumerate(row["native_classes"]):
                if kind not in (1, 2, 3):
                    continue
                bucket = 3 if kind == 3 else 0
                difficult = (
                    index in row["candidate_ids"] if bucket == 3 else index in hard
                )
                pools[bucket].append(
                    (
                        not difficult,
                        order(row["image_id"], index, "teacher-pilot"),
                        row,
                        index,
                        kind,
                    )
                )
        chosen = []
        used_groups = set()
        for bucket in (3, 0):
            for _, _, row, index, kind in sorted(
                pools[bucket], key=lambda v: (v[0], v[1])
            ):
                if row["pair_id"] in used_groups:
                    continue
                used_groups.add(row["pair_id"])
                chosen.append(
                    dict(
                        image_id=row["image_id"],
                        split="train",
                        pair_id=row["pair_id"],
                        image_path=row["image_path"],
                        image_sha256=row["image_sha256"],
                        prediction_path=row["prediction_path"],
                        native_index=index,
                        gt_label=kind,
                    )
                )
                if sum((v["gt_label"] == 3) == (bucket == 3) for v in chosen) == 32:
                    break
            else:
                raise ValueError(
                    "Not enough distinct reliable training regions for the 64-region pilot"
                )
        if len(chosen) != 64:
            raise ValueError("Teacher pilot must contain exactly 64 regions")
        path = self.root / "teacher_pilot.jsonl"
        payload = "".join(json.dumps(v, ensure_ascii=False) + "\n" for v in chosen)
        if path.exists() and path.read_text(encoding="utf-8") != payload:
            raise ValueError("Teacher pilot identities changed")
        path.write_text(payload, encoding="utf-8")
        atomic_json(
            self.root / "teacher_pilot_manifest.json",
            dict(
                images=64,
                dress=32,
                other=32,
                source_split="train",
                sha256=sha256_file(path),
                gt_used_for_selection_and_evaluation_only=True,
            ),
        )
        return path

    def close(self):
        self.parent.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("catalog", "pilot"))
    parser.add_argument("--role", choices=tuple(COUNTS), default="train")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    data = Data(args.root)
    try:
        print(
            data.teacher_pilot() if args.command == "pilot" else data.catalog(args.role)
        )
    finally:
        data.close()
