"""One real-weight native HQ-SAM parity check; not a quality benchmark."""

import json
from pathlib import Path
import numpy as np
from PIL import Image
from multimodal_ecommerce.grounded_segmentation import (
    GroundedPredictor,
    iter_rows,
    mapped_row,
    gt_arrays,
    dump,
)


def main():
    cfg = json.loads(Path("configs/module3_grounded_v1.json").read_text())
    model = GroundedPredictor(cfg)
    row = mapped_row(
        next(iter_rows(Path("data/module3_grounded_official_v1/pilot.jsonl")))
    )
    boxes = gt_arrays(row)[2]
    # More than one prompt is needed to compare the actual batched decoder.
    boxes = np.concatenate([boxes, boxes[:1]], axis=0)
    with Image.open(row["image_path"]) as image:
        image = image.convert("RGB")
        model.config["box_batch_size"] = 1
        single, s1, _ = model.segment(image, boxes)
        model.config["box_batch_size"] = 4
        batched, s4, _ = model.segment(image, boxes)
    pixel_difference = int(np.count_nonzero(single != batched))
    result = dict(
        image_id=row["image_id"],
        prompts=len(boxes),
        pixel_difference=pixel_difference,
        quality_max_abs_diff=float(np.abs(s1 - s4).max()),
        all_parameters_frozen=all(
            not p.requires_grad for m in [model.dino, model.sam] for p in m.parameters()
        ),
        both_models_eval=not model.dino.training and not model.sam.training,
        image_cache_reset=not model.sam_predictor.is_image_set,
        gt_prompted=True,
        not_end_to_end=True,
    )
    dump(Path("artifacts/module3_grounded_v1/native_check.json"), result)
    assert pixel_difference == 0, result
    assert result["quality_max_abs_diff"] < 1e-5, result
    assert (
        result["all_parameters_frozen"]
        and result["both_models_eval"]
        and result["image_cache_reset"]
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
