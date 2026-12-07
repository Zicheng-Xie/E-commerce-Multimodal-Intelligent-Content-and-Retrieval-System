"""Explain complete adopted-policy regressions without changing predictions."""

from collections import Counter
import json
from pathlib import Path

import numpy as np

from module3_semantic_expanded_regression import ARM, ROOT, ROLES
from module3_semantic_v3_data import Data
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.segmentation import sha256_file


def classify(compact, native_count):
    """Separate uncredited supplements using GT only on the evaluation side.

    These mutually exclusive categories explain duplicate coverage and mask
    matching at 0.5. They are not the score-ordered AP false-positive taxonomy.
    """
    gt = np.asarray(compact["gt_labels"])
    labels = np.asarray(compact["labels"])
    ious = np.asarray(compact["mask_ious"], dtype=float).reshape(len(labels), len(gt))
    covered = set(np.flatnonzero((ious[:native_count][labels[:native_count] == 3] >= .5).any(axis=0)))
    native_covered = covered.copy()
    rows = []
    for index in range(native_count, len(labels)):
        matches = np.flatnonzero((gt == 3) & (ious[index] >= .5))
        if not len(matches):
            kind, target = "no_dress_mask_match_at_0.5", None
        else:
            target = int(matches[np.argmax(ious[index, matches])])
            if target in native_covered:
                kind = "native_dress_already_covers_target"
            elif target in covered:
                kind = "duplicate_supplement_target"
            else:
                kind = "new_target_by_mask_overlap"
                covered.add(target)
        rows.append(dict(row=index, diagnosis=kind, target=target))
    return rows


def main():
    data = Data()
    try:
        for role, expected in ROLES.items():
            result_path, replay = ROOT / f"{role}.json", ROOT / f"{role}.replay.jsonl"
            if not result_path.exists():
                continue
            result = read(result_path)
            if result["images"] != expected or sha256_file(replay) != result["replay_sha256"]:
                raise ValueError("Complete immutable regression is required")
            catalogs = {r["image_id"]: r for r in data.records(role)}
            totals = {"baseline": Counter(), "candidate": Counter(), "decisions": Counter()}
            cases = {"new_correct": [], "new_uncredited": [], "removed_correct": [], "removed_uncredited": []}
            for line in replay.open(encoding="utf-8"):
                row = json.loads(line)
                item = catalogs[row["image_id"]]
                new = row["arms"][ARM]
                for name, value in (("baseline", row["baseline"]), ("candidate", new["compact"])):
                    totals[name].update(r["diagnosis"] for r in classify(value, item["native_count"]))
                for event in new["audit"]:
                    totals["decisions"][event["reason"]] += 1
                    key = None
                    if event["kind"] == "new" and event["decision"] == "formal":
                        key = "new_correct" if event["correct_after"] else "new_uncredited"
                    elif event["kind"] == "existing" and event["decision"] == "supplemental":
                        key = "removed_correct" if event["correct_before"] else "removed_uncredited"
                    if key:
                        cases[key].append(dict(image_id=row["image_id"], **event))
            for values in cases.values():
                values.sort(key=lambda v: (v["image_id"], v["native_index"]))
            atomic_json(ROOT / f"{role}_diagnostics.json", dict(
                role=role, images=expected, source_sha256=sha256_file(Path(__file__)),
                result_sha256=sha256_file(result_path),
                overlap_categories={name: dict(value) for name, value in totals.items()},
                events=cases, inference_gt_used=False,
                note="Overlap diagnostics do not replace credited-target counts or score-ordered AP matching.",
            ))
    finally:
        data.close()


if __name__ == "__main__":
    main()
