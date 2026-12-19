"""Diagnose fixed lower boxes using higher effective resolution inside an image crop."""

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from module3_class_regression import _mask_overlaps
from module3_classwise_study import Study
from module3_lower_prompt_capture import ROOT, EARLY_PAUSE, BASE
from module3_lower_prompt_evaluate import CurrentReplay
from module3_lower_selective import freeze
from multimodal_ecommerce.dress_class_edges import boundary_f1
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_scoring import NativeSegmenter
from multimodal_ecommerce.grounded_segmentation import gt_arrays, mapped_row
from multimodal_ecommerce.joint_storage import StorageGuard, StorageReserveError
from multimodal_ecommerce.segmentation import sha256_file

OUT = ROOT / "contour_pilot"
METRICS = ("iou", "dice", "boundary_f1")


def box_iou(boxes, truth):
    wh = np.maximum(
        0,
        np.minimum(boxes[:, None, 2:], truth[None, :, 2:])
        - np.maximum(boxes[:, None, :2], truth[None, :, :2]),
    )
    intersections = wh.prod(2)
    area_a = (boxes[:, 2:] - boxes[:, :2]).prod(1)
    area_b = (truth[:, 2:] - truth[:, :2]).prod(1)
    union = area_a[:, None] + area_b[None, :] - intersections
    return intersections / np.maximum(union, 1e-12)


def crop_mask(segmenter, image, box):
    """Keep the original prompt rectangle. The crop adds context around it."""
    import torch

    height, width = image.shape[:2]
    extra = 0.15 * (box[2:] - box[:2])
    x0, y0 = np.maximum(0, np.floor(box[:2] - extra)).astype(int)
    x1, y1 = np.minimum((width, height), np.ceil(box[2:] + extra)).astype(int)
    crop = image[y0:y1, x0:x1]
    local = box - np.array([x0, y0, x0, y0])
    p = segmenter.sam_predictor
    try:
        with torch.inference_mode():
            p.set_image(crop.copy())
            prompt = p.transform.apply_boxes_torch(
                torch.as_tensor(local[None], dtype=torch.float32, device=p.device),
                crop.shape[:2],
            )
            mask, _, _ = p.predict_torch(
                point_coords=None,
                point_labels=None,
                boxes=prompt,
                multimask_output=False,
                hq_token_only=True,
            )
        result = np.zeros((height, width), bool)
        result[y0:y1, x0:x1] = mask[0, 0].cpu().numpy()
        return result
    finally:
        p.reset_image()


def item_metrics(mask, gt):
    iou = _mask_overlaps(mask[None], gt[None])[0, 0]
    radius = max(1, round(0.002 * np.hypot(*gt.shape)))
    return dict(
        iou=float(iou),
        dice=float(2 * iou / (1 + iou)),
        boundary_f1=boundary_f1(mask, gt, radius),
    )


def panel(path, image, masks, box, guard):
    x0, y0 = np.maximum(0, np.floor(box[:2] - 20)).astype(int)
    x1, y1 = np.minimum((image.shape[1], image.shape[0]), np.ceil(box[2:] + 20)).astype(
        int
    )
    roi = np.s_[y0:y1, x0:x1]
    base = image[roi]
    from PIL import ImageDraw

    canvas = Image.new("RGB", (660, 245), "white")
    draw = ImageDraw.Draw(canvas)
    for k, (mask, label) in enumerate(
        zip(masks, ("Official mask", "Current B1", "Crop HQ-SAM"), strict=True)
    ):
        pixels = base.copy()
        m = mask[roi]
        pixels[m] = 0.60 * pixels[m] + 0.40 * np.array([41, 155, 172])
        frame = Image.fromarray(pixels)
        frame.thumbnail((206, 215))
        canvas.paste(frame, (8 + 220 * k, 24))
        draw.text((8 + 220 * k, 8), label, fill="black")
    guard._save(path, 1_000_000, lambda f: canvas.save(f, format="PNG"))


def run():
    guard = StorageGuard(ROOT / "storage")
    study = Study()
    try:
        binding = dict(
            baseline_sha256=sha256_file(BASE),
            source_sha256=sha256_file(Path(__file__)),
            official_development_sha256=sha256_file(study.data.manifest("development")),
            method="crop original box with 15% context, original prompt translated, native HQ-only",
            selection="diagnostic: 16 box-covered lower misses, 16 high IoU controls",
            route_gt_controls_membership_only=True,
        )
        freeze(OUT / "protocol.json", binding, guard)
        replay = CurrentReplay(study, "development")
        review = {}
        controls = []
        # Use GT only to describe and select the diagnostic groups.
        for row in replay.rows:
            labels = np.asarray(row["labels"])
            targets = np.asarray(row["gt_labels"])
            targets_lower = np.flatnonzero(targets == 2)
            if not len(targets_lower) or not np.any(labels == 2):
                continue
            overlaps = np.asarray(row["mask_ious"]).reshape(len(labels), len(targets))
            good = overlaps[:, targets_lower].max(0, initial=0)
            same = overlaps[labels == 2][:, targets_lower].max(0, initial=0)
            if np.any(good < 0.5):
                review[row["image_id"]] = (row, targets_lower[good < 0.5])
            if np.any(same >= 0.75):
                controls.append((row, targets_lower[same >= 0.75]))

        def order(image_id):
            return hashlib.sha256(f"lower-contour:{image_id}".encode()).digest()

        chosen = []
        for group, pool in (
            (
                "box_covered_no_mask",
                sorted(review.values(), key=lambda p: order(p[0]["image_id"])),
            ),
            ("ordinary", sorted(controls, key=lambda p: order(p[0]["image_id"]))),
        ):
            for r, targets in pool:
                image_id = r["image_id"]
                if image_id in {x["image_id"] for x in chosen}:
                    continue
                meta = replay.metadata[image_id]
                boxes = np.array(
                    [mapped_row(meta)["objects"][k]["bbox"] for k in targets], float
                )
                boxes[:, 2:] += boxes[:, :2]
                baseline = replay.prediction(image_id, r)
                ids = np.flatnonzero(baseline["labels"] == 2)
                joint = box_iou(baseline["boxes"][ids], boxes)
                if not len(ids) or float(joint.max()) < 0.5:
                    continue
                j, k = np.unravel_index(joint.argmax(), joint.shape)
                if (
                    group == "ordinary"
                    and r["mask_ious"][int(ids[j])][int(targets[k])] < 0.75
                ):
                    continue
                chosen.append(
                    dict(
                        image_id=image_id,
                        index=int(ids[j]),
                        target=int(targets[k]),
                        box_iou=float(joint[j, k]),
                        group=group,
                    )
                )
                if sum(x["group"] == group for x in chosen) == 16:
                    break
        freeze(OUT / "manifest.json", chosen, guard)
        settings = read(ROOT / "protocol.json")["settings"]
        segmenter = NativeSegmenter(settings["hq"])
        segmenter.sam.to(settings["sam_device"])
        outputs = []
        lookup = {r["image_id"]: r for r in replay.rows}
        for item in chosen:
            path = OUT / "rows" / (item["image_id"].replace("/", "_") + ".json")
            if path.exists():
                outputs.append(read(path))
                continue
            if guard.check() < EARLY_PAUSE:
                raise StorageReserveError("Pause at 28 GB")
            meta = replay.metadata[item["image_id"]]
            row = lookup[item["image_id"]]
            prior = replay.prediction(item["image_id"], row)
            box = prior["boxes"][item["index"]]
            old = prior["masks"][item["index"]]
            if sha256_file(Path(meta["image_path"])) != meta["image_sha256"]:
                raise ValueError("Source image changed")
            with Image.open(meta["image_path"]) as im:
                rgb = np.asarray(im.convert("RGB"))
            new = crop_mask(segmenter, rgb, box)
            if sha256_file(Path(meta["annotation_path"])) != meta["annotation_sha256"]:
                raise ValueError("Evaluation annotation changed")
            _, gt, _ = gt_arrays(mapped_row(meta))
            target = gt[item["target"]]
            result = dict(
                item,
                baseline=item_metrics(old, target),
                cropped=item_metrics(new, target),
                sam_encode=1,
                sam_decode=1,
            )
            if sum(x["group"] == item["group"] for x in outputs) < 4:
                panel(path.with_suffix(".png"), rgb, (target, old, new), box, guard)
            freeze(path, result, guard)
            outputs.append(result)
        counts = {}
        for group in ("box_covered_no_mask", "ordinary"):
            subset = [x for x in outputs if x["group"] == group]
            counts[group] = dict(
                images=len(subset),
                delta={
                    m: (
                        float(
                            np.mean(
                                [x["cropped"][m] - x["baseline"][m] for x in subset]
                            )
                        )
                        if subset
                        else None
                    )
                    for m in METRICS
                },
                crossings_50=sum(
                    x["baseline"]["iou"] < 0.5 <= x["cropped"]["iou"] for x in subset
                ),
            )
        freeze(
            OUT / "summary.json",
            dict(
                groups=counts,
                rows=outputs,
                diagnostic_only=True,
                new_hq_calls=len(outputs),
                changes_current_predictions=False,
            ),
            guard,
        )
        print("Separate crop contour diagnostic", counts, flush=True)
    finally:
        study.close()


if __name__ == "__main__":
    run()
