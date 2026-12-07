"""Compact case images for diagnosis and auditable before/after comparisons."""

from html import escape
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from multimodal_ecommerce.dress_class_evaluation import ground_truth
from multimodal_ecommerce.grounded_segmentation import iter_rows, load_prediction
from multimodal_ecommerce.dress_inference import atomic_json, read

COLORS = {1: (231, 107, 57), 2: (66, 119, 222), 3: (48, 185, 129)}
NAMES = {1: "upper", 2: "lower", 3: "dress"}


def panel(image, label, masks=None, classes=None, focus=None, max_size=(430, 470), boxes=None):
    out = image.copy()
    out.thumbnail(max_size, Image.Resampling.LANCZOS)
    pixels = np.asarray(out).copy()
    image_masks = [] if masks is None else masks
    for i, mask in enumerate(image_masks):
        color = np.asarray(COLORS[int(classes[i])], float)
        which = np.asarray(Image.fromarray(mask).resize(out.size, Image.Resampling.NEAREST))
        pixels[which] = (pixels[which] * 0.66 + color * 0.34).astype(np.uint8)
    canvas = Image.new("RGB", (max_size[0], max_size[1]+36), "#f7f9fc")
    x, y = (max_size[0]-out.width)//2, 28 + (max_size[1]-out.height)//2
    canvas.paste(Image.fromarray(pixels), (x, y))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), label, fill="#26364c")
    if boxes is not None:
        sx, sy = out.width/image.width, out.height/image.height
        for i, box in enumerate(boxes):
            u, v, r, b = box
            c = COLORS[int(classes[i])]
            shape = (x+u*sx, y+v*sy, x+r*sx, y+b*sy)
            draw.rectangle(shape, outline=c, width=3 if i == focus else 1)
            draw.text((shape[0], max(y, shape[1]-10)), NAMES[int(classes[i])], fill=c,
                      stroke_width=1, stroke_fill="#ffffff")
    return canvas


def triptych(row, baseline, candidate=None, focus=None, ids=None):
    with Image.open(row["image_path"]) as im:
        image = im.convert("RGB")
    gt_c, gt_m, gt_b = ground_truth(row)
    if ids is None:
        ids = np.arange(len(baseline["labels"]))
    parts = [panel(image, row["image_id"]),
             panel(image, "Ground truth", gt_m, gt_c, focus, boxes=gt_b),
             panel(image, "Baseline prediction", baseline["masks"][ids],
                   baseline["labels"][ids], boxes=baseline["boxes"][ids])]
    if candidate is not None:
        parts.append(panel(image, "Candidate prediction", candidate["masks"],
                           candidate["labels"], boxes=candidate["boxes"]))
    output = Image.new("RGB", (sum(p.width for p in parts), parts[0].height), "white")
    for i, part in enumerate(parts):
        output.paste(part, (i * part.width, 0))
    return output


def comparison_cases(root, spec, split, variants, changes, fixed, dress, models):
    from multimodal_ecommerce.dress_class_study import predict_variant

    data = {r["image_id"]: r for r in iter_rows(root / "subsets" / f"{split}.jsonl")}
    folder = root / "evaluation" / split / "cases"
    folder.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, records in changes.items():
        if name.endswith("_seed7"):
            continue
        filters = {
            "whole_class_restored": lambda r: any(e["reason"] == "whole_wrong_class_recovered" for e in r["restored"]),
            "new_whole_candidate": lambda r: any(e["reason"] == "whole_candidate_recovered" for e in r["restored"]),
            "coverage_lost": lambda r: bool(r["lost"]),
            "incorrect_new_dress": lambda r: any(e["outcome"] == "incorrect_or_ambiguous_dress" for e in r["edits"]),
        }
        selected = {}
        for kind, predicate in filters.items():
            for rec in [r for r in records if predicate(r)][:6]:
                selected.setdefault(rec["image_id"], []).append(kind)
        for key, kinds in selected.items():
            row = data[key]
            cache = {}
            base, _ = predict_variant(root, spec, row, split, variants["v4"], fixed, dress, None, cache)
            v = variants[name]
            cand, _ = predict_variant(root, spec, row, split, v, fixed, dress, models.get(v.get("seed")), cache)
            filename = f"{name}_{key.replace('/','_')}.jpg"
            triptych(row, base, cand).save(folder / filename, quality=90)
            entries.append(dict(arm=name, image_id=key, kinds=kinds, file=filename))
    atomic_json(folder / "index.json", entries)
    (folder / "index.html").write_text(
        '<!doctype html><html lang="zh"><meta charset="utf-8"><title>连衣裙错类对照</title>'
        '<style>body{font:16px system-ui;background:#f7f9fc;margin:2rem}img{max-width:100%;height:auto}</style>'
        '<h1>连衣裙错类对照</h1><p>橙色上装，蓝色下装，绿色连衣裙</p>'
        + "".join(f'<h2>{escape(e["arm"])} · {escape(e["image_id"])}</h2>'
                  f'<p>{escape(", ".join(e["kinds"]))}</p><img src="{escape(e["file"])}" loading="lazy">'
                  for e in entries),
        encoding="utf-8")


def historical_split_cases(root, spec):
    parent = Path("artifacts/module3_dress_repair_v1")
    events = read(parent / "evaluation/formal/dress_events.json")["targets"]["baseline"]
    selected = [e for e in events if "split_without_correct_geometric" in e["reasons"]]
    if len(selected) != 22:
        raise ValueError("Historical set of 22 split cases changed")
    data = {r["image_id"]: r for r in iter_rows(root / "subsets/formal.jsonl")}
    out = root / "split_audit"
    out.mkdir(parents=True, exist_ok=True)
    for n, event in enumerate(selected, 1):
        key = event["image_id"]
        stem = key.replace("/", "_")
        raw = load_prediction(parent / "fresh/formal" / (stem+".npz"))
        ids = sorted(set(event["wrong_class_instances"]) | {
            pair[k] for pair in event["split_pairs"] for k in ("upper", "lower")
        })
        name = f"{n:02d}_{stem}.jpg"
        triptych(data[key], raw, focus=event["target"], ids=ids).save(out / name, quality=89)
        event["case_file"] = name
    atomic_json(out / "cases.json", selected)
    return selected
