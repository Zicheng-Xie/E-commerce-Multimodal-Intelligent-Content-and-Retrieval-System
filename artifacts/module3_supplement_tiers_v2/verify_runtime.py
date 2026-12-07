"""Verify the explicit image-only V2 runtime against collected region evidence."""

import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from module3_tier_v2_capture import Study
from multimodal_ecommerce.dress_inference import read, atomic_json
from multimodal_ecommerce.dress_supplement_tiers_v2 import partition_reviewed
from multimodal_ecommerce.grounded_segmentation import load_prediction
from multimodal_ecommerce.segmentation import sha256_file

root = Path("artifacts/module3_supplement_tiers_v2")
config = Path("configs/module3_supplement_tiers_v2_diagnostic.json")
policy = read(config)["policy"]
targets = [("mining", "train/075505"), ("mining", "train/085891"),
           ("confirmation", "validation/002277")]
study = Study(root)
rows = [(role, next(r for r in study.rows(role) if r["image_id"] == image_id))
        for role, image_id in targets]
output = root / "real_cli"
command = [sys.executable, "scripts/module3_supplement_tiers_v2_predict.py", "--config", str(config),
           "--output", str(output), *(r["image_path"] for _, r in rows)]
start = time.perf_counter()
subprocess.run(command, check=True)
records = []
for role, row in rows:
    _, _, current, probabilities, support, requested, marker = study._load(role, row)
    views = {i: study._view(role, row, i, marker)["scores"] for i in requested}
    expected_formal, expected_side, audit = partition_reviewed(current, probabilities, support, views, policy)
    destination = output / (row["image_sha256"] + ".npz")
    receipt = read(destination.with_suffix(".json"))
    sidecar = output / receipt["supplemental"]["path"]
    for actual, expected in [(load_prediction(destination), expected_formal),
                             (load_prediction(sidecar), expected_side)]:
        if actual.keys() != expected.keys() or any(not np.array_equal(actual[k], expected[k]) for k in actual):
            raise ValueError("Image-only V2 output differs from cached review " + row["image_id"])
    if receipt["gt_used"] or receipt["selection_sha256"] != sha256_file(config):
        raise ValueError("Experimental runtime receipt changed")
    if (receipt["prediction_sha256"] != sha256_file(destination)
            or receipt["supplemental"]["prediction_sha256"] != sha256_file(sidecar)):
        raise ValueError("Experimental prediction bundle hashes changed")
    decisions = receipt["timing"]["supplement_tiers_v2"]["decisions"]
    if [(e["native_index"], e["decision"]) for e in decisions] != [(e["native_index"], e["decision"]) for e in audit]:
        raise ValueError("Experimental runtime decision differs")
    records.append(dict(image_id=row["image_id"], formal=len(expected_formal["labels"]),
                        supplemental=len(expected_side["labels"]), exact_predictions=True,
                        gt_used=False, requested=len(requested), receipt_sha256=sha256_file(destination.with_suffix(".json"))))
atomic_json(root / "runtime_verification.json", dict(images=len(records), records=records,
            command=command, config_sha256=sha256_file(config), seconds=time.perf_counter()-start,
            current_default_sha256=sha256_file(Path("configs/module3_selected_hard_verifier.json"))))
study.close()
print("IMAGE_ONLY_V2_VERIFIED", len(records))
