"""Train a lower-only pixel correction model and screen it on the frozen cohorts."""

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, uniform_filter

from module3_class_regression import _mask_overlaps
from module3_classwise_study import (
    ROOT,
    Study,
    deltas,
    exclusive_run,
    improves,
    summarize,
)
from module3_joint_data import load_cache
from module3_lower_confirmation_evaluation import replace_lower_overlaps
from module3_lower_selective import freeze
from multimodal_ecommerce.dress_class_edges import boundary_f1
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_segmentation import gt_arrays, mapped_row
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file

OUT = ROOT / "lower_boundary"
SEED = 42
THRESHOLDS = (0.65, 0.80, 0.95)
GEOMETRY = ("best_mask_iou", "dice", "boundary_f1")


def rank_id(image_id):
    return hashlib.sha256(f"module3:B1:lower-boundary:{image_id}".encode()).hexdigest()


def read_image(row):
    path = Path(row["image_path"])
    if sha256_file(path) != row["image_sha256"]:
        raise ValueError("Boundary image changed")
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def band_features(image, mask, box):
    """Describe pixels near the mask boundary inside the original box with band padding."""
    height, width = mask.shape
    radius = max(2, round(0.005 * min(height, width)))
    x0, y0 = np.maximum(0, np.floor(box[:2]).astype(int) - radius)
    x1, y1 = np.minimum((width, height), np.ceil(box[2:]).astype(int) + radius)
    roi = (slice(y0, y1), slice(x0, x1))
    cropped = mask[roi]
    if not cropped.any():
        return (np.array([], int), np.array([], int)), np.empty((0, 12), np.float32)
    pad = radius + 1
    outside_roi = np.pad(mask, pad)[y0 : y1 + 2 * pad, x0 : x1 + 2 * pad]
    inside = distance_transform_edt(outside_roi)[pad:-pad, pad:-pad]
    outside = distance_transform_edt(~outside_roi)[pad:-pad, pad:-pad]
    signed = (inside - outside) / radius
    yy, xx = np.nonzero(np.abs(signed) <= 1)
    rgb = image[roi].astype(np.float32) / 255
    context = uniform_filter(rgb, size=(5, 5, 1), mode="nearest")
    gray = rgb.mean(2)
    if min(gray.shape) >= 2:
        dy, dx = np.gradient(gray)
    else:
        dy = dx = np.zeros_like(gray)
    x = np.column_stack(
        (
            rgb[yy, xx],
            context[yy, xx],
            signed[yy, xx],
            cropped[yy, xx],
            dy[yy, xx],
            dx[yy, xx],
            yy / max(1, len(gray) - 1),
            xx / max(1, gray.shape[1] - 1),
        )
    ).astype(np.float32)
    return (yy + y0, xx + x0), x


def inputs(study, role, row):
    image_id = row["image_id"]
    with study.lower_cache(role, image_id) as z:
        ids = z["ids"]
        masks = np.unpackbits(
            z["mask_bits"], axis=-1, count=int(z["mask_shape"][-1])
        ).astype(bool)
        matrix, boundary = z["B1"], z["bf_B1"]
    boxes = np.empty((0, 4), np.float32)
    if len(ids):
        old, _ = load_cache(
            Path(study.config["source_study"]),
            "C",
            role,
            study.records(role)[image_id],
            study.execution["C_execution_id"],
        )
        g0 = old["branches"] == "G0"
        boxes = old["boxes"][g0][ids]
    return ids, masks, matrix, boundary, boxes


def manifest(study):
    hard, ordinary = [], []
    for row in study.rows["train"]:
        with study.lower_cache("train", row["image_id"]) as z:
            gt = z["gt_labels"]
            indices = np.flatnonzero(gt == 2)
            matrix = z["B1"]
            best = matrix.max(0, initial=0.0)
            pairs = [
                (int(matrix[:, k].argmax()), int(k)) for k in indices if best[k] >= 0.50
            ]
            if not pairs:
                continue
            difficult = [(i, k) for i, k in pairs if best[k] < 0.75]
            # Exclude ambiguous candidates that are also close to another garment.
            available = []
            metadata = mapped_row(row)["objects"]
            for j, k in difficult or pairs:
                other = np.delete(matrix[j], k).max(initial=0.0)
                polygons = metadata[k]["polygons"]
                if (
                    matrix[j, k] - other >= 0.10
                    and polygons
                    and all(
                        len(poly) >= 6 and np.isfinite(poly).all() for poly in polygons
                    )
                ):
                    available.append((j, k))
            if not available:
                continue
            j, k = max(available, key=lambda jk: matrix[jk])
            target = hard if difficult else ordinary
            target.append(
                dict(
                    image_id=row["image_id"],
                    image_sha256=row["image_sha256"],
                    annotation_sha256=row["annotation_sha256"],
                    candidate=j,
                    target=k,
                    iou=float(matrix[j, k]),
                    group="hard" if difficult else "ordinary",
                )
            )

    def take(candidates):
        return sorted(candidates, key=lambda row: rank_id(row["image_id"]))[:256]

    selected = take(hard) + take(ordinary)
    value = dict(
        groups=dict(hard=len(hard), ordinary=len(ordinary)),
        selected=selected,
        rule="sha256 order per group, unambiguous matches and finite polygons",
    )
    freeze(OUT / "train_manifest.json", value, study.guard)
    return selected


def panel(selected, path, guard):
    canvas = Image.new("RGB", (640, 140 * len(selected)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (info, image, old, gt, box) in enumerate(selected):
        left, top = np.maximum(0, np.floor(box[:2]).astype(int) - 12)
        right, bottom = np.minimum(
            (image.shape[1], image.shape[0]), np.ceil(box[2:]).astype(int) + 12
        )
        roi = np.s_[top:bottom, left:right]
        crop = image[roi]
        for j, (mask, color) in enumerate(
            ((old, [24, 164, 204]), (gt, [231, 122, 52]))
        ):
            view = crop.copy()
            visible = mask[roi]
            view[visible] = 0.55 * view[visible] + 0.45 * np.asarray(color)
            rendered = Image.fromarray(view)
            rendered.thumbnail((298, 115))
            canvas.paste(rendered, (12 + 310 * j, i * 140 + 20))
        draw.text((12, i * 140 + 4), f"{info['image_id']} | B1", fill="black")
        draw.text((322, i * 140 + 4), "Ground truth", fill="black")
    guard._save(path, 4_000_000, lambda p: canvas.save(p, format="PNG"))


def training_rows(study, selected, take=None, make_panel=False):
    lookup = {row["image_id"]: row for row in study.rows["train"]}
    rng = np.random.default_rng(SEED)
    examples = []
    features, targets = [], []
    changed, skipped = 0, 0
    for number, item in enumerate(selected[:take], 1):
        if number % 20 == 1:
            study.check_disk()
        row = lookup[item["image_id"]]
        if sha256_file(Path(row["annotation_path"])) != row["annotation_sha256"]:
            raise ValueError("Training annotation changed")
        image = read_image(row)
        _, masks, _, _, boxes = inputs(study, "train", row)
        j, k = item["candidate"], item["target"]
        _, truths, _ = gt_arrays(mapped_row(row))
        old, target = masks[j], truths[k]
        if target.sum() < 64:
            skipped += 1
            continue
        where, x = band_features(image, old, boxes[j])
        flip = old[where] != target[where]
        if not len(flip):
            skipped += 1
            continue
        chosen = rng.choice(len(flip), min(1536, len(flip)), replace=False)
        changed += int(flip[chosen].sum())
        features.append(x[chosen])
        targets.append(flip[chosen].astype(np.float32))
        if make_panel and len(examples) < 6:
            examples.append((item, image, old, target, boxes[j]))
    if make_panel and examples:
        panel(examples, OUT / "boundary_annotation_examples.png", study.guard)
    stats = dict(
        images=len(features),
        rejected_images=skipped,
        correction_pixels=changed,
        sampled_pixels=sum(len(v) for v in targets),
    )
    if not features:
        return None, None, stats
    return np.concatenate(features), np.concatenate(targets), stats


def network():
    import torch

    return torch.nn.Sequential(
        torch.nn.Linear(12, 32), torch.nn.GELU(), torch.nn.Linear(32, 1)
    )


def train(study, x, target, seed):
    import torch
    from torch.nn import functional as F

    from multimodal_ecommerce.upper_lower_quality import array_hash

    epochs = 4
    path = OUT / f"pixel_head_{seed}.pt"
    binding = dict(
        protocol_id=study.identity,
        seed=seed,
        epochs=epochs,
        features_sha256=array_hash(x),
        labels_sha256=array_hash(target),
        source_sha256=sha256_file(Path(__file__)),
    )
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    net = network()
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["binding"] != binding:
            raise ValueError("Boundary model binding changed")
        net.load_state_dict(saved["model"])
        return net.eval()
    optim = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
    tx, ty = torch.from_numpy(x), torch.from_numpy(target)
    history = []
    for epoch in range(epochs):
        study.check_disk()
        losses = []
        for ids in torch.randperm(len(tx)).split(2048):
            logits = net(tx[ids])[:, 0]
            # Mild weight for pixels whose segmentation actually needs correction.
            loss = F.binary_cross_entropy_with_logits(
                logits, ty[ids], pos_weight=torch.tensor(2.0)
            )
            if not torch.isfinite(loss):
                raise ValueError("Boundary loss is not finite")
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            losses.append(float(loss.detach()))
        history.append(float(np.mean(losses)))
        print("boundary train epoch", epoch + 1, "loss", history[-1], flush=True)
    study.guard.atomic_torch(
        path, dict(binding=binding, model=net.state_dict(), losses=history)
    )
    return net.eval()


def evaluate(study, model, role, thresholds, seed):
    import torch

    rows, reference = study.reference(role)
    lookup = {row["image_id"]: row for row in study.rows[role]}
    outputs = {t: [] for t in thresholds}
    geometry = {t: [] for t in thresholds}
    base_geometry = []
    counts = {t: [0, 0] for t in thresholds}

    def measure(matrix, bf, target_ids):
        result = []
        for k in target_ids:
            if len(matrix):
                j = int(matrix[:, k].argmax())
                a, b = float(matrix[j, k]), float(bf[j, k])
            else:
                a = b = 0.0
            result.append([a, 2 * a / (1 + a), b])
        return result

    for number, row in enumerate(rows, 1):
        if number % 100 == 1:
            study.check_disk()
            print("boundary", role, number, "/", len(rows), flush=True)
        raw_row = lookup[row["image_id"]]
        ids, masks, before, bf_before, boxes = inputs(study, role, raw_row)
        target_ids = np.flatnonzero(np.asarray(row["gt_labels"]) == 2)
        base_geometry.extend(measure(before, bf_before, target_ids))
        prob = []
        if len(ids):
            rgb = read_image(raw_row)
            with torch.inference_mode():
                for mask, box in zip(masks, boxes, strict=True):
                    where, x = band_features(rgb, mask, box)
                    prob.append(
                        (where, model(torch.from_numpy(x))[:, 0].sigmoid().numpy())
                    )
        gt = None
        for t in thresholds:
            revised = masks.copy()
            changed = []
            for j, (where, score) in enumerate(prob):
                take = score >= t
                yy, xx = where[0][take], where[1][take]
                if len(yy):
                    revised[j, yy, xx] = ~revised[j, yy, xx]
                    if revised[j].any():
                        changed.append(j)
                        counts[t][0] += 1
                        counts[t][1] += len(yy)
                    else:
                        revised[j] = masks[j]
            matrix, bf = before.copy(), bf_before.copy()
            if changed:
                if gt is None:
                    if (
                        sha256_file(Path(raw_row["annotation_path"]))
                        != raw_row["annotation_sha256"]
                    ):
                        raise ValueError("Evaluation annotation changed")
                    gt = gt_arrays(mapped_row(raw_row))[1]
                matrix[changed] = _mask_overlaps(revised[changed], gt)
                tolerance = max(1, round(0.002 * np.hypot(*gt.shape[1:])))
                for j in changed:
                    for k in target_ids:
                        bf[j, k] = boundary_f1(revised[j], gt[k], tolerance)
            geometry[t].extend(measure(matrix, bf, target_ids))
            outputs[t].append(
                dict(row, mask_ious=replace_lower_overlaps(row, ids, matrix).tolist())
            )
    baseline = np.asarray(base_geometry).mean(0)
    results = []
    for t in thresholds:
        curves = evaluate_curves(outputs[t], "mask_ious")
        if any(curves["per_class"][c] != reference["per_class"][c] for c in ("1", "3")):
            raise AssertionError("Boundary pilot changed other-class results")
        d = deltas(curves, reference, 2)
        g = dict(
            zip(
                GEOMETRY,
                (np.asarray(geometry[t]).mean(0) - baseline).tolist(),
                strict=True,
            )
        )
        results.append(
            dict(
                threshold=t,
                delta=d,
                geometry_delta=g,
                metrics=summarize(curves),
                changed_masks=counts[t][0],
                changed_pixels=counts[t][1],
                eligible=improves(d) and min(g.values()) >= 0 and counts[t][0] > 0,
            )
        )
    freeze(
        OUT / f"{role}_{seed}.json",
        dict(
            role=role,
            seed=seed,
            images=len(rows),
            results=results,
            model_sha256=sha256_file(OUT / f"pixel_head_{seed}.pt"),
        ),
        study.guard,
    )
    return results


def run(study, action):
    study.stage("lower_boundary_annotation_audit")
    protocol = dict(
        score_trial_sha256=sha256_file(ROOT / "lower_followup_selection.json"),
        baseline_sha256=study.protocol["baseline_sha256"],
        source_sha256=sha256_file(Path(__file__)),
        thresholds=list(THRESHOLDS),
        train_group_targets={"hard": 256, "ordinary": 256},
        one_short_hard_group_allowed=True,
        epochs=4,
        pilot_budget_images=20,
        model="32-unit CPU MLP, RGB/local mean/gradients/mask/distance/position",
        editable_band="inside or outside up to short side 0.5%, minimum 2 pixels",
    )
    freeze(OUT / "protocol.json", protocol, study.guard)
    selected = manifest(study)
    hard = [item for item in selected if item["group"] == "hard"]
    ordinary = [item for item in selected if item["group"] == "ordinary"]
    if len(hard) < 255 or len(ordinary) != 256:
        study.guard.atomic_json(
            OUT / "decision.json",
            dict(
                eligible=False,
                reason="insufficient_unambiguous_training_pairs",
                selected_images=len(selected),
            ),
        )
        return
    if action == "audit":
        started = time.perf_counter()
        pilot = hard[:10] + ordinary[:10]
        _, _, measured = training_rows(study, pilot, make_panel=True)
        measured.update(
            seconds=time.perf_counter() - started, free_bytes=study.guard.free()
        )
        study.guard.atomic_json(OUT / "first_20.json", measured)
        print("boundary preflight", measured, flush=True)
        return
    measured = read(OUT / "first_20.json")
    if measured["images"] < 16 or measured["correction_pixels"] < 100:
        study.guard.atomic_json(
            OUT / "decision.json",
            dict(eligible=False, reason="insufficient_pixel_supervision", **measured),
        )
        return
    x, y, stats = training_rows(study, selected)
    freeze(OUT / "train_data_summary.json", stats, study.guard)
    study.stage("lower_boundary_train", **stats)
    model = train(study, x, y, SEED)
    results = evaluate(study, model, "calibration", THRESHOLDS, SEED)
    eligible = [result for result in results if result["eligible"]]
    record = dict(eligible=False, calibration=results)
    if eligible:
        chosen = max(
            eligible,
            key=lambda r: (r["delta"]["ap"], r["delta"]["ap75"], r["threshold"]),
        )
        threshold = chosen["threshold"]
        freeze(OUT / "frozen_choice.json", chosen, study.guard)
        record["development"] = evaluate(
            study, model, "development", [threshold], SEED
        )[0]
        if record["development"]["eligible"]:
            repeat = train(study, x, y, 7)
            record["seed7"] = evaluate(study, repeat, "development", [threshold], 7)[0]
            record["eligible"] = record["seed7"]["eligible"]
    freeze(OUT / "decision.json", record, study.guard)
    study.stage("lower_boundary_complete", eligible=record["eligible"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "run"))
    args = parser.parse_args()
    with exclusive_run():
        study = Study()
        try:
            run(study, args.command)
        finally:
            study.close()
