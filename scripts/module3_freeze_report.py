"""Analyse saved development predictions without changing model selection."""

import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from module3_instances import sample
from multimodal_ecommerce.instance_accumulator import InstanceAccumulator


def main(a):
    summary = json.loads((a.experiment / "summary.json").read_text())
    best = summary["best_epoch"]
    folder = a.experiment / f"dev_epoch_{best}"
    rows = json.loads(a.subsets.read_text())["validation"]
    counts = Counter()
    images = []
    output = a.experiment / "failure_analysis"
    output.mkdir(exist_ok=False)
    for row in rows:
        file = folder / (row["image_id"].replace("/", "_") + ".npz")
        with np.load(file) as saved:
            pred = {k: saved[k] for k in saved.files}
        _, gt = sample(row)
        acc = InstanceAccumulator()
        acc.update(
            dict(
                gt_labels=gt["labels"],
                gt_masks=gt["masks"],
                labels=pred["labels"],
                masks=pred["masks"],
                scores=pred["scores"],
            )
        )
        overlap = acc.images[0]["overlaps"]
        objects = []
        for k, label in enumerate(gt["labels"]):
            nearby = np.where(overlap[:, k] >= 0.5)[0]
            correct = [j for j in nearby if int(pred["labels"][j]) == int(label)]
            reason = (
                "duplicate"
                if len(correct) > 1
                else (
                    "matched"
                    if correct
                    else (
                        "wrong_class"
                        if len(nearby)
                        else (
                            "boundary_shift"
                            if np.max(overlap[:, k], initial=0) > 0.1
                            else "missed"
                        )
                    )
                )
            )
            counts[reason] += 1
            objects.append(
                dict(
                    object_index=k,
                    category=int(label),
                    reason=reason,
                    best_mask_iou=float(np.max(overlap[:, k], initial=0)),
                )
            )
        result = acc.compute()
        images.append(
            dict(
                image_id=row["image_id"],
                ap50=result["mask_ap50"],
                ap=result["mask_map"],
                objects=objects,
            )
        )
    # Worst per-image AP50 then stable ID; selection is for diagnostics only.
    worst = sorted(images, key=lambda r: (r["ap50"], r["image_id"]))[:8]
    by_id = {r["image_id"]: r for r in rows}
    for entry in worst:
        row = by_id[entry["image_id"]]
        _, gt = sample(row)
        with np.load(folder / (row["image_id"].replace("/", "_") + ".npz")) as saved:
            pm = saved["masks"]
            labels = saved["labels"]
            scores = saved["scores"]
        with Image.open(row["image_path"]) as image:
            base = image.convert("RGB")
            panels = [base]
            for masks, ls, ss in [
                (gt["masks"], gt["labels"], [1] * len(gt["labels"])),
                (pm, labels, scores),
            ]:
                layer = base.copy()
                for i, (mask, label, score) in enumerate(zip(masks, ls, ss)):
                    color = (
                        (i * 73 + 80) % 255,
                        (i * 91 + 50) % 255,
                        (i * 41 + 120) % 255,
                    )
                    layer.paste(
                        Image.new("RGB", base.size, color),
                        mask=Image.fromarray(np.asarray(mask, dtype="uint8") * 100),
                    )
                    ImageDraw.Draw(layer).text(
                        (5, 5 + 14 * i), f"{int(label)} {float(score):.2f}", fill="red"
                    )
                panels.append(layer)
            canvas = Image.new("RGB", (900, 320), "white")
            ImageDraw.Draw(canvas).text(
                (5, 300),
                f'{row["image_id"]} | image AP50={entry["ap50"]:.4f} | original / GT / prediction',
                fill="black",
            )
            for i, panel in enumerate(panels):
                canvas.paste(panel.resize((300, 300)), (300 * i, 0))
            canvas.save(output / (row["image_id"].replace("/", "_") + ".png"))
    report = dict(
        best_epoch=best,
        images=len(rows),
        object_diagnosis_counts=dict(counts),
        per_image=images,
        worst_visuals=worst,
        note="Rule-based diagnostic labels, not human adjudication; per-image AP is not the dataset AP; worst images do not affect checkpoint selection",
    )
    (output / "report.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            dict(
                images=len(rows),
                counts=dict(counts),
                worst_images=[v["image_id"] for v in worst],
            )
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", type=Path, required=True)
    p.add_argument("--subsets", type=Path, required=True)
    main(p.parse_args())
