"""Execute the frozen 32/16/16 dress-only HQ-SAM LoRA pilot."""

from itertools import islice
from pathlib import Path
import platform
import resource
import time

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
import torch
from torch import nn

from module3_class_regression import _mask_overlaps
from module3_dress_guard_edges import (
    PAST, REQUIRED, historical_rows, montage, output_stem, protocol,
)
from multimodal_ecommerce.dress_class_evaluation import ground_truth
from multimodal_ecommerce.dress_class_inference import DressPromptPredictor, load_fresh
from multimodal_ecommerce.dress_class_study import heads
from multimodal_ecommerce.dress_guard_edges import (
    adapted_decoder, decode, encode_image, hem_boundary_f1, refine_masks,
)
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_quality import score_branch
from multimodal_ecommerce.grounded_segmentation import (
    digest, file_bundle_identity, load_prediction, verify_input,
)
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file


def approved_samples(root):
    directory = root / "audit"
    review = read(directory / "approved.json")
    lists = {}
    for name in ("train", "edge", "ordinary", "extra"):
        path = directory / f"{name}.json"
        if review["lists_sha256"][name] != sha256_file(path):
            raise ValueError("Reviewed audit list changed: " + name)
        records = read(path)
        approved = review["accept"][name]
        seen = {item["image_id"] for item in records}
        if len(set(approved)) != len(approved) or not set(approved) <= seen:
            raise ValueError("Visual review contains duplicate/unknown candidates")
        # Keep the predetermined audit order, irrespective of review completion order.
        lists[name] = [item for item in records if item["image_id"] in approved]
    return dict(train=(lists["train"] + lists["extra"])[:32],
                edge=lists["edge"][:16], ordinary=lists["ordinary"][:16])


def sample_inputs(root, spec, sample_records):
    train = historical_rows("train")
    dev = historical_rows("development")
    new = {row["image_id"]: row for row in read(root / "pool.json")["rows"]}
    identity = digest(spec)
    for item in sample_records:
        origin = item["source"]
        row = {"train": train, "development": dev, "extra": new}[origin][item["image_id"]]
        verify_input(row)
        if item["image_sha256"] != row["image_sha256"]:
            raise ValueError("Frozen reviewed image changed")
        if origin == "extra":
            stem = output_stem(root, row)
            receipt = read(stem.with_suffix(".json"))
            path = stem.with_suffix(".npz")
            if receipt["prediction_sha256"] != sha256_file(path):
                raise ValueError("Reviewed supplement prediction changed")
            raw = load_prediction(path)
            features = None
        else:
            raw, features = load_fresh(PAST, origin, "v4", row, identity)
        labels, gt, _ = ground_truth(row)
        if labels[item["target"]] != 3 or raw["labels"][item["instance"]] != 3:
            raise ValueError("Reviewed instance is no longer a dress")
        yield item, row, raw, features, gt


def edge_loss(logit, target, band):
    probability = logit.sigmoid()
    global_dice = (2 * (probability * target).sum() + 1) / (probability.sum() + target.sum() + 1)
    return nn.functional.binary_cross_entropy_with_logits(
        logit, target, weight=band) + (1 - global_dice)


def train_examples(predictor, stream):
    for item, row, raw, _, gt in stream:
        target = gt[item["target"]]
        k = item["instance"]
        # The visible lower boundary receives higher weight. Compute its
        # margin before cropping so the horizontal ROI seam is never a target.
        edge = target & ~binary_erosion(target)
        edge[:item["lower_start"]] = False
        band = binary_dilation(edge, iterations=item["tolerance_px"])
        weights = 1. + 2. * band.astype(np.float32)
        yield (item["image_id"], encode_image(predictor, row), raw["boxes"], raw["masks"][k],
               k, torch.from_numpy(target.astype(np.float32)), torch.from_numpy(weights))


def train_step(predictor, decoder, parameters, optimizer, example):
    key, embedding, boxes, _, k, target, weights = example
    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    loss = edge_loss(decode(predictor, decoder, embedding, boxes[k:k+1])[0], target, weights)
    loss.backward()
    valid = all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters.values())
    if (not valid or not any(torch.count_nonzero(p.grad) for p in parameters.values())
            or any(p.grad is not None for p in decoder.parameters() if not p.requires_grad)
            or any(p.grad is not None for p in predictor.model.parameters())):
        raise ValueError("Decoder adaptation gradient escaped the adapters or was non-finite")
    optimizer.step()
    return dict(image_id=key, loss=float(loss.detach()), seconds=time.perf_counter()-started)


def compare(root, spec, predictor, decoder, cases):
    fixed, head = heads(spec)
    folder = root / "comparisons"
    folder.mkdir(exist_ok=True)
    metrics, rows = {}, []
    for group in ("edge", "ordinary"):
        before, after = [], []
        for item, row, raw, features, gt in sample_inputs(root, spec, cases[group]):
            scores = score_branch(raw, features, raw, features, fixed, head)["scores"]
            improved = refine_masks(predictor, decoder, encode_image(predictor, row), raw)
            protected = raw["labels"] != 3
            if not np.array_equal(raw["masks"][protected], improved["masks"][protected]):
                raise ValueError("LoRA changed a protected mask")
            g, _, _ = ground_truth(row)
            common = dict(image_id=row["image_id"], gt_labels=g.tolist(), labels=raw["labels"].tolist(),
                          scores=scores.tolist())
            old_iou = _mask_overlaps(raw["masks"], gt)
            new_iou = _mask_overlaps(improved["masks"], gt)
            before.append(dict(common, mask_ious=old_iou.tolist()))
            after.append(dict(common, mask_ious=new_iou.tolist()))
            j, k = item["instance"], item["target"]
            f1 = hem_boundary_f1(improved["masks"][j], gt[k], item["lower_start"], item["tolerance_px"])
            rows.append(dict(group=group, image_id=row["image_id"], iou_before=float(old_iou[j,k]),
                             iou_after=float(new_iou[j,k]), f1_before=item["hem_boundary_f1"],
                             f1_after=f1))
            montage(item, row, raw, improved["masks"][j]).save(
                folder / (row["image_id"].replace("/", "_") + ".jpg"), quality=94)
        means = [v for v in rows if v["group"] == group]
        metrics[group] = {
            k: float(np.mean([v[k] for v in means]))
            for k in ("iou_before", "iou_after", "f1_before", "f1_after")
        } | {f"ap75_{tag}": evaluate_curves(value, "mask_ious")["per_class"]["3"]["ap75"]
             for tag, value in (("before", before), ("after", after))}
    m = metrics["edge"]
    n = metrics["ordinary"]
    checks = dict(
        hem_f1_gain=m["f1_after"] - m["f1_before"] >= .02,
        hard_ap75_gain=m["ap75_after"] > m["ap75_before"],
        hard_iou_maintained=m["iou_after"] >= m["iou_before"],
        normal_ap75_maintained=n["ap75_after"] >= n["ap75_before"],
    )
    atomic_json(root / "paired_cases.json", rows)
    return dict(checked=checks, groups=metrics)


def save_result(root, result):
    atomic_json(root / "result.json", result)
    print("PILOT_RESULT", result["status"], flush=True)


def run(root):
    import multimodal_ecommerce.dress_guard_edges as edges_module

    spec = protocol()
    cases = approved_samples(root)
    sizes = {tag: len(values) for tag, values in cases.items()}
    if sizes != REQUIRED:
        save_result(root, dict(status="insufficient_verified_samples", available=sizes, required=REQUIRED))
        return
    hashes = [item["image_sha256"] for group in cases.values() for item in group]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Pilot sets are not disjoint")
    sources = [Path(__file__), Path(edges_module.__file__), Path("scripts/module3_dress_guard_edges.py")]
    frozen = dict(cases=cases, rank=4, seed=42, epochs=3, optimizer="AdamW", lr=.0001,
                  weight_decay=.0001, ms=digest(spec), policy="BCE+Dice, lower contour BCE weight=3",
                  source_hashes={str(p): sha256_file(p) for p in sources})
    identity = digest(frozen)
    freeze_file = root / "pilot_manifest.json"
    if freeze_file.exists() and identity != digest(read(freeze_file)):
        raise ValueError("Pilot manifest or implementation changed")
    atomic_json(freeze_file, frozen)
    result_file = root / "result.json"
    if result_file.exists() and read(result_file).get("identity") == identity:
        print("PILOT_ALREADY_COMPLETE", read(result_file)["status"])
        return

    if file_bundle_identity(spec["base"]["sam_path"]) != spec["models"]["sam"]:
        raise ValueError("Original native HQ-SAM checkpoint changed")
    torch.manual_seed(42)
    model = DressPromptPredictor(spec["base"], "dress")
    predictor = model.engine.sam_predictor
    del model
    # Check two images before holding the full frozen training cache in memory.
    stream = train_examples(predictor, sample_inputs(root, spec, cases["train"]))
    examples = list(islice(stream, 2))
    decoder, parameters = adapted_decoder(predictor)
    initial = {k: v.detach().clone() for k, v in parameters.items()}
    optimizer = torch.optim.AdamW(parameters.values(), lr=.0001, weight_decay=.0001)
    smoke = []
    for example in examples[:2]:
        key, embedding, boxes, expected, k, _, _ = example
        start = k // 4 * 4
        with torch.no_grad():
            raw = decode(predictor, decoder, embedding, boxes[start:start+4])[k-start]
        if not np.array_equal(raw.cpu().numpy() > predictor.model.mask_threshold, expected):
            save_result(root, dict(status="zero_adapter_parity_failed", identity=identity, image_id=key))
            return
    for example in examples[:2]:
        smoke.append(train_step(predictor, decoder, parameters, optimizer, example))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() != "Darwin":
        rss *= 1024
    steps = 96
    feasible = rss < 34 * 1024**3 and max(s["seconds"] for s in smoke) * steps <= 3600
    atomic_json(root / "smoke.json", dict(identity=identity, steps=smoke, cpu_threads=2, zero_parity=True,
                max_rss_bytes=rss, feasible=feasible, adapter_parameters=sum(p.numel() for p in parameters.values())))
    if not feasible:
        save_result(root, dict(status="local_budget_exceeded", identity=identity, smoke_updates=2))
        return
    examples.extend(stream)
    with torch.no_grad():
        for k, v in parameters.items():
            v.copy_(initial[k])
    optimizer = torch.optim.AdamW(parameters.values(), lr=.0001, weight_decay=.0001)
    generator = torch.Generator().manual_seed(42)
    logs = []
    for epoch in range(1, 4):
        for i in torch.randperm(len(examples), generator=generator):
            logs.append(dict(epoch=epoch, **train_step(predictor, decoder, parameters, optimizer, examples[i])))
        print("EPOCH", epoch, "updates", len(logs), flush=True)
        atomic_json(root / "training_steps.json", logs)
    assert len(logs) == steps
    examples.clear()
    checkpoint = root / "decoder_lora_rank4.pt"
    temporary = checkpoint.with_suffix(".writing")
    torch.save(dict(identity=identity, weights={k: v.detach().cpu() for k, v in parameters.items()}), temporary)
    temporary.replace(checkpoint)
    result = compare(root, spec, predictor, decoder, cases)
    passed = all(result["checked"].values())
    save_result(root, dict(status="pilot_passed" if passed else "pilot_gate_failed",
                           identity=identity, adapter_sha256=sha256_file(checkpoint),
                           sample_counts=sizes, training_updates=steps, smoke_updates=2, **result))
