"""Check real image-only tier CLI predictions against the frozen replay."""

import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import iter_rows, load_prediction
from multimodal_ecommerce.segmentation import sha256_file


ROOT = Path("artifacts/module3_supplement_tiers_v1")
PARENT = Path("artifacts/module3_dress_hard_verifier_v1")
CONFIG = Path("configs/module3_supplement_tiers_diagnostic.json")
IDS = ["validation/000136", "validation/001028", "validation/001750",
       "validation/002277", "validation/000645"]
roles = {role: {row["image_id"]: row for row in iter_rows(PARENT / "subsets" / f"{role}.jsonl")}
         for role in ("formal", "confirmation")}
rows = {key: value for cohort in roles.values() for key, value in cohort.items()}
if not set(IDS) <= rows.keys():
    raise ValueError("Runtime test images are missing from the evaluated manifests")

output = ROOT / "real_cli"
command = [sys.executable, "scripts/module3_selected.py", "--config", str(CONFIG),
           "--output", str(output), *(rows[key]["image_path"] for key in IDS)]
start = time.perf_counter()
subprocess.run(command, check=True)
records = []
for image_id in IDS:
    row = rows[image_id]
    role = next(role for role, cohort in roles.items() if image_id in cohort)
    stem = image_id.replace("/", "_")
    receipt = read(output / (row["image_sha256"] + ".json"))
    formal_path = output / (row["image_sha256"] + ".npz")
    side_path = output / receipt["supplemental"]["path"]
    formal, side = load_prediction(formal_path), load_prediction(side_path)
    expected = ROOT / "exports" / role / "formal" / (stem + ".npz")
    if expected.exists():
        expected_side = load_prediction(ROOT / "exports" / role / "supplemental" / (stem + ".npz"))
        expected_formal = load_prediction(expected)
    else:
        expected_formal = load_prediction(PARENT / "inputs" / role / (stem + ".npz"))
        expected_side = {name: value[:0] for name, value in expected_formal.items()}
    for actual, reference in ((formal, expected_formal), (side, expected_side)):
        if actual.keys() != reference.keys() or any(not np.array_equal(actual[k], reference[k]) for k in actual):
            raise ValueError("Real CLI differs from frozen replay " + image_id)
    if receipt["gt_used"] or receipt["prediction_sha256"] != sha256_file(formal_path):
        raise ValueError("Formal output receipt differs")
    if receipt["supplemental"]["prediction_sha256"] != sha256_file(side_path):
        raise ValueError("Supplemental output receipt differs")
    records.append(dict(image_id=image_id, formal=len(formal["labels"]),
                        supplemental=len(side["labels"]), exact_arrays=True,
                        decisions=receipt["timing"]["supplement_tiers"]["decisions"],
                        gt_used=False, receipt_sha256=sha256_file(formal_path.with_suffix(".json"))))

atomic_json(ROOT / "runtime_verification.json", dict(
    images=len(records), elapsed_seconds=time.perf_counter()-start,
    config_sha256=sha256_file(CONFIG), command=command, records=records,
    main_evaluation_reads_formal_only=True,
))
print(json.dumps(dict(images=len(records), exact=True), ensure_ascii=False))
