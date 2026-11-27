"""Four frozen checkpoints: input audit, pixels-only trace and post-hoc GT matching."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps

from module3_instances import build, image_input, sample
from module3_learning import dump
from multimodal_ecommerce.segmentation import sha256_file, polygon_mask
from multimodal_ecommerce.segmentation_subsets import order, counts
from multimodal_ecommerce.segmentation_probe import (
    probe_pixels,
    match_gt,
    resize_boxes,
    state_digest,
)


def check_budget(root):
    budget = json.loads((root / "budget.json").read_text())
    if time.time() >= budget["started_unix"] + budget["budget_seconds"]:
        raise TimeoutError("Diagnostic execution budget exhausted; no new training")


def distributions(rows):
    result = dict(images=len(rows), instances=dict(counts(rows)))
    for name in ["occlusion", "viewpoint", "scale", "zoom_in"]:
        result[name] = dict(
            Counter(str(o.get(name, "missing")) for r in rows for o in r["objects"])
        )
    result["cooccurrence_3"] = {
        str(c): sum(
            any(o["category_id"] == 3 for o in r["objects"])
            and any(o["category_id"] == c for o in r["objects"])
            for r in rows
        )
        for c in [1, 2, 3]
    }
    result["image_pixels"] = dict(
        min=min(r["width"] * r["height"] for r in rows),
        max=max(r["width"] * r["height"] for r in rows),
    )
    return result


def annotation_gallery(root, rows):
    output = root / "annotation_audit"
    output.mkdir()
    audits = []
    pages = []
    tiles = []
    for row in sorted(rows, key=lambda r: order(r["image_id"])):
        if not any(o["category_id"] == 3 for o in row["objects"]):
            continue
        check_budget(root)
        raw = json.loads(Path(row["annotation_path"]).read_text())
        originals = [
            v for v in raw.values() if isinstance(v, dict) and v.get("category_id") == 3
        ]
        objects = [o for o in row["objects"] if o["category_id"] == 3]
        assert len(originals) == len(objects)
        with Image.open(row["image_path"]) as im:
            base = im.convert("RGB")
        overlay = base.copy()
        for original, obj in zip(originals, objects):
            assert (
                obj["category_name"]
                == original["category_name"]
                == "short sleeve outwear"
            )
            x, y, w, h = obj["bbox"]
            assert (
                original["bounding_box"] == [x, y, x + w, y + h]
                if "bounding_box" in original
                else original.get("bbox", [x, y, x + w, y + h]) == [x, y, x + w, y + h]
            )
            assert obj["polygons"] == original["segmentation"]
            overlay.paste(
                Image.new("RGB", base.size, (40, 130, 230)),
                mask=Image.fromarray(
                    np.asarray(polygon_mask(base.size, obj["polygons"]), dtype="uint8")
                    * 90
                ),
            )
        tile = Image.new("RGB", (480, 260), "white")
        tile.paste(ImageOps.contain(base, (240, 235)), (0, 0))
        tile.paste(ImageOps.contain(overlay, (240, 235)), (240, 0))
        ImageDraw.Draw(tile).text(
            (5, 240), f"{row['image_id']} | original / GT class3", fill="black"
        )
        name = row["image_id"].replace("/", "_") + ".png"
        tile.save(output / name)
        tiles.append(tile)
        audits.append(
            dict(
                image_id=row["image_id"],
                raw_category_name_matches=True,
                raw_bbox_polygon_match=True,
                image_sha256=row["image_sha256"],
                annotation_sha256=row["annotation_sha256"],
                semantic_status="unresolved_visual_review_not_relabelled",
                image=name,
            )
        )
    for start in range(0, len(tiles), 6):
        sheet = Image.new("RGB", (960, 780), "white")
        for index, tile in enumerate(tiles[start : start + 6]):
            sheet.paste(tile, ((index % 2) * 480, (index // 2) * 260))
        name = f"page_{start//6+1:02}.png"
        sheet.save(output / name)
        pages.append(name)
    html = [
        '<!doctype html><meta charset="utf-8"><title>Class 3 source audit</title><h1>Source class 3: image and polygon</h1><p>Raw mapping checks are not semantic ground truth confirmation. No labels changed.</p>'
    ]
    for page in pages:
        html.append(
            f'<p><a href="{page}"><img src="{page}" style="max-width:960px"></a></p>'
        )
    (output / "index.html").write_text("\n".join(html))
    dump(output / "records.json", audits)


def visual(root, tag, row, probe):
    base = Image.open(row["image_path"]).convert("RGB")
    _, gt = sample(row)
    panels = [base.copy() for _ in range(4)]
    for mask in gt["masks"]:
        panels[1].paste(
            Image.new("RGB", base.size, (50, 160, 220)),
            mask=Image.fromarray(mask.numpy().astype("uint8") * 75),
        )
    pred = probe["prediction"]
    for mask, label, score in zip(pred["masks"][:, 0], pred["labels"], pred["scores"]):
        c = int(label)
        color = ((c * 73 + 80) % 255, (c * 91 + 50) % 255, (c * 41 + 120) % 255)
        panels[2].paste(
            Image.new("RGB", base.size, color),
            mask=Image.fromarray((mask >= 0.5).numpy().astype("uint8") * 80),
        )
    d = ImageDraw.Draw(panels[2])
    for i, (label, score) in enumerate(zip(pred["labels"], pred["scores"])):
        d.text((5, 5 + 12 * i), f"{int(label)} {float(score):.3f}", fill="red")
    boxes = resize_boxes(probe["proposals"], probe["resized_hw"], probe["original_hw"])
    d = ImageDraw.Draw(panels[3])
    for box in boxes:
        d.rectangle(box.tolist(), outline="orange", width=1)
    canvas = Image.new("RGB", (1000, 280), "white")
    for index, panel in enumerate(panels):
        canvas.paste(ImageOps.contain(panel, (250, 250)), (index * 250, 0))
    ImageDraw.Draw(canvas).text(
        (5, 255),
        f"{tag} | {row['image_id']} | original / GT / prediction / RPN",
        fill="black",
    )
    folder = root / "visuals"
    folder.mkdir(exist_ok=True)
    canvas.save(folder / (row["image_id"].replace("/", "_") + ".png"))


def main(args):
    root = args.output
    check_budget(root)
    torch.set_num_threads(2)
    source_path = Path("artifacts/module3_scale_preflight_v1/data/subsets.json")
    source = json.loads(source_path.read_text())
    train = source["train"]
    val = source["validation"]
    chosen = {
        r["image_id"]: r
        for r in train
        if any(o["category_id"] == 3 for o in r["objects"])
    }
    for category in [1, 2]:
        controls = sorted(
            [
                r
                for r in train
                if any(o["category_id"] == category for o in r["objects"])
            ],
            key=lambda r: order(r["image_id"]),
        )[:20]
        chosen.update({r["image_id"]: r for r in controls})
    train = sorted(chosen.values(), key=lambda r: order(r["image_id"]))
    rows = train + val
    dump(
        root / "diagnostic_subsets.json",
        dict(train=train, validation=val, source_sha256=sha256_file(source_path)),
    )
    dump(
        root / "distribution.json",
        dict(train=distributions(train), validation=distributions(val)),
    )
    for row in rows:
        check_budget(root)
        for key in ["image", "annotation"]:
            if sha256_file(Path(row[key + "_path"])) != row[key + "_sha256"]:
                raise ValueError("Input bytes changed")
    annotation_gallery(root, rows)
    cases = []
    for seed, config_path in [
        (42, "configs/module3_scale1000_60min.json"),
        (7, "configs/module3_scale1000_seed7_60min.json"),
    ]:
        config = json.loads(Path(config_path).read_text())
        cases.append(
            dict(
                name=f"seed{seed}_train211",
                seed=seed,
                train_images=211,
                checkpoint=str(Path(config["reference"]["folder"]) / "checkpoint.pt"),
                sha256=config["reference"]["checkpoint_sha256"],
            )
        )
        receipt = json.loads(
            Path(
                f'artifacts/module3_scale1000_{"completion_v1" if seed==42 else "seed7_v1"}/receipt.json'
            ).read_text()
        )
        cases.append(
            dict(
                name=f"seed{seed}_train1000",
                seed=seed,
                train_images=1000,
                checkpoint=receipt["checkpoint"],
                sha256=receipt["checkpoint_sha256"],
            )
        )
    dump(
        root / "protocol.json",
        dict(
            cases=cases,
            diagnostic_images=len(rows),
            train_images=len(train),
            validation_images=len(val),
            gt_input_to_model=False,
            training=False,
            thresholds_changed=False,
            test_used=False,
            source_sha256=sha256_file(Path(__file__)),
        ),
    )
    for case in cases:
        check_budget(root)
        folder = root / case["name"]
        folder.mkdir()
        (folder / "raw").mkdir()
        path = Path(case["checkpoint"])
        if sha256_file(path) != case["sha256"]:
            raise ValueError("Checkpoint hash changed")
        state = torch.load(path, map_location="cpu", weights_only=True)
        cfg = state["config"]
        assert state["epoch"] == 9 and cfg["seed"] == case["seed"]
        model = build(
            freeze_policy=cfg["freeze_policy"],
            min_size=cfg["min_size"],
            max_size=cfg["max_size"],
        )
        model.load_state_dict(state["model"])
        del state
        model.eval()
        before = state_digest(model)
        all_records = []
        start = time.time()
        for index, row in enumerate(rows):
            if (
                time.time()
                >= json.loads((root / "budget.json").read_text())["started_unix"] + 1800
            ):
                break
            pixels = image_input(row["image_path"])
            probe = probe_pixels(model, pixels)
            _, gt = sample(
                row
            )  # GT is first consulted after both pixels-only forwards.
            records = match_gt(probe, gt)
            for record in records:
                record.update(image_id=row["image_id"], split=row["split"])
            all_records.extend(records)
            raw = {
                k: probe[k].cpu().numpy()
                for k in ["proposals", "logits", "scores", "decoded"]
            }
            raw.update(
                resized_hw=np.array(probe["resized_hw"]),
                original_hw=np.array(probe["original_hw"]),
            )
            for stage, values in probe["stages"].items():
                for key, value in values.items():
                    raw[stage + "_" + key] = value.cpu().numpy()
            np.savez_compressed(
                folder / "raw" / (row["image_id"].replace("/", "_") + ".npz"), **raw
            )
            if row["split"] == "validation":
                saved = Path(case["checkpoint"]).parent / (
                    row["image_id"].replace("/", "_") + ".npz"
                )
                with np.load(saved) as original:
                    assert np.array_equal(
                        original["labels"], probe["prediction"]["labels"].numpy()
                    )
                    np.testing.assert_allclose(
                        original["scores"],
                        probe["prediction"]["scores"].numpy(),
                        rtol=1e-5,
                        atol=1e-6,
                    )
                    np.testing.assert_allclose(
                        original["boxes"],
                        probe["prediction"]["boxes"].numpy(),
                        rtol=1e-5,
                        atol=1e-6,
                    )
                    assert np.array_equal(
                        original["masks"],
                        (probe["prediction"]["masks"][:, 0] >= 0.5).numpy(),
                    )
            if any(o["category_id"] == 3 for o in row["objects"]) and (
                row["split"] == "validation"
                or row["image_id"] in {r["image_id"] for r in train[:6]}
            ):
                visual(folder, case["name"], row, probe)
            dump(folder / "objects.json", all_records)
            if (index + 1) % 20 == 0:
                print(case["name"], index + 1, "/", len(rows), flush=True)
        after = state_digest(model)
        assert before == after and sha256_file(path) == case["sha256"]
        processed = len({r["image_id"] for r in all_records})
        dump(
            folder / "receipt.json",
            dict(
                status="completed" if processed == len(rows) else "incomplete",
                images=processed,
                standard_forward_matches=True,
                checkpoint_unchanged=True,
                model_state_unchanged=before == after,
                model_state_sha256=before,
                seconds=time.time() - start,
            ),
        )
        del model
        if processed != len(rows):
            break
    print("DIAGNOSTIC_RUN_FINISHED", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
