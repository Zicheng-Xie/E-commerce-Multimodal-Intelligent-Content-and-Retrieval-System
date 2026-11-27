"""GT-box guided HQ-SAM diagnostic, explicitly excluded from end-to-end scores."""

import json, time
from pathlib import Path
import numpy as np
from PIL import Image
from multimodal_ecommerce.grounded_segmentation import (
    GroundedPredictor,
    iter_rows,
    mapped_row,
    gt_arrays,
    dump,
    save_prediction,
    verify_input,
    digest,
    run_identity,
)


def main(root):
    folder = root / "diagnostic_gt_boxes"
    folder.mkdir(exist_ok=True)
    cfg = json.loads(Path("configs/module3_grounded_v1.json").read_text())
    manifest = Path("data/module3_grounded_official_v1/pilot.jsonl")
    identity = run_identity(cfg, manifest, "grounded")
    protocol = dict(
        identity=identity,
        gt_boxes_used=True,
        gt_classes_used=True,
        not_end_to_end=True,
        metrics="diagonal GT-prompt mask IoU/Dice; not AP",
    )
    if (folder / "protocol.json").exists() and json.loads(
        (folder / "protocol.json").read_text()
    ) != protocol:
        raise ValueError("Diagnostic protocol mismatch")
    dump(folder / "protocol.json", protocol)
    model = GroundedPredictor(cfg)
    records = []
    started = time.time()
    for raw in iter_rows(manifest):
        verify_input(raw)
        row = mapped_row(raw)
        stem = row["image_id"].replace("/", "_")
        out = folder / (stem + ".json")
        if out.exists():
            records.extend(json.loads(out.read_text()))
            continue
        labels, gt, boxes = gt_arrays(row)
        with Image.open(row["image_path"]) as im:
            image = im.convert("RGB")
        masks, quality, seconds = model.segment(image, boxes)
        local = []
        for index, (a, b, c) in enumerate(zip(masks, gt, labels)):
            union = np.logical_or(a, b).sum()
            inter = np.logical_and(a, b).sum()
            iou = float(inter / union) if union else 0.0
            local.append(
                dict(
                    image_id=row["image_id"],
                    object_index=index,
                    top_category_id=int(c),
                    iou=iou,
                    dice=2 * iou / (1 + iou),
                    predicted_quality=float(quality[index]),
                    gt_prompted=True,
                )
            )
        save_prediction(
            folder / (stem + ".npz"),
            dict(
                labels=labels,
                boxes=boxes,
                scores=np.ones(len(labels)),
                masks=masks,
                sam_quality=quality,
            ),
            (row["height"], row["width"]),
        )
        dump(out, local)
        records.extend(local)
    dump(
        folder / "summary.json",
        dict(
            status="completed",
            images=30,
            objects=len(records),
            mean_iou=float(np.mean([r["iou"] for r in records])),
            mean_dice=float(np.mean([r["dice"] for r in records])),
            gt_boxes_used=True,
            gt_classes_used=True,
            not_end_to_end=True,
            seconds=time.time() - started,
        ),
    )
    dump(folder / "objects.json", records)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
