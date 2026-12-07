"""Small CPU pilot for native HQ-SAM decoder attention adapters."""

from pathlib import Path
import resource
import time

import numpy as np
from PIL import Image
import torch
from torch import nn

from multimodal_ecommerce.dress_class_edges import boundary_f1
from multimodal_ecommerce.dress_class_evaluation import ground_truth
from multimodal_ecommerce.dress_class_inference import DressPromptPredictor, load_fresh
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import digest, iter_rows
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file


class LowRankLinear(nn.Module):
    def __init__(self, base, rank=4):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


def attach_adapters(sam):
    sam.requires_grad_(False)
    transformer = sam.mask_decoder.transformer
    injected = []
    for name, module in list(transformer.named_modules()):
        if all(isinstance(getattr(module, attr, None), nn.Linear) for attr in ("q_proj", "v_proj")):
            for attr in ("q_proj", "v_proj"):
                setattr(module, attr, LowRankLinear(getattr(module, attr), 4))
                injected.append(f"{name}.{attr}")
    if not injected:
        raise ValueError("Cannot identify native HQ-SAM attention projections")
    return injected


def encoder_cache(predictor, row):
    with Image.open(row["image_path"]) as im, torch.no_grad():
        predictor.set_image(np.asarray(im.convert("RGB")))
        output = (predictor.features.detach(), tuple(f.detach() for f in predictor.interm_features),
                  predictor.input_size, predictor.original_size)
    predictor.reset_image()
    return output


def decode(predictor, image_cache, boxes):
    features, intermediate, input_size, original_size = image_cache
    sam = predictor.model
    boxes = predictor.transform.apply_boxes_torch(torch.from_numpy(boxes).float(), original_size)
    with torch.no_grad():
        sparse, dense = sam.prompt_encoder(points=None, boxes=boxes, masks=None)
        position = sam.prompt_encoder.get_dense_pe()
    logits, _ = sam.mask_decoder(
        image_embeddings=features, image_pe=position, sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense, multimask_output=False, hq_token_only=True,
        interm_embeddings=intermediate)
    return sam.postprocess_masks(logits, input_size, original_size)[:, 0]


def edge_loss(logit, label):
    p = logit.sigmoid()
    bce = nn.functional.binary_cross_entropy_with_logits(logit, label)
    return bce + 1 - (2*(p*label).sum()+1)/(p.sum()+label.sum()+1)


def run_pilot(root, spec, records, _classification_decision):
    from module3_class_regression import _mask_overlaps

    out = root / "edge_audit"
    torch.manual_seed(42)
    # Construct the same native predictor as v4. This pilot uses the verified
    # fresh v4 boxes and runs the frozen image encoder only once per image.
    model = DressPromptPredictor(spec["base"], "dress")
    predictor, sam = model.engine.sam_predictor, model.engine.sam
    selected = {s: {r["image_id"]: r for r in recs} for s, recs in records.items()}
    manifests = {split: {row["image_id"]: row for row in iter_rows(root / "subsets" / f"{split}.jsonl")}
                 for split in selected}
    identity = digest(spec)
    train = {}
    for key, r in selected["train"].items():
        row = manifests["train"][key]
        raw, _ = load_fresh(root, "train", "v4", row, identity)
        _, gt, _ = ground_truth(row)
        j = r["instance"]
        train[key] = (encoder_cache(predictor, row), raw["boxes"][j:j+1],
                      torch.from_numpy(gt[r["target"]].astype(np.float32)),
                      raw["masks"][j])
    pilot_identity = digest(dict(inputs=identity, samples=records, rank=4,
                                 source=sha256_file(Path(__file__)), epochs=3, lr=0.0001))
    inject = attach_adapters(sam)
    parameters = {k: v for k, v in sam.named_parameters() if v.requires_grad}
    if any(not k.endswith(("down.weight", "up.weight")) for k in parameters):
        raise ValueError("Non-adapter parameter enabled")
    for key in list(train)[:2]:
        cached, box, _, expected = train[key]
        with torch.no_grad():
            got = decode(predictor, cached, box)[0].numpy() > sam.mask_threshold
        if not np.array_equal(got, expected):
            atomic_json(out / "decision.json", dict(status="zero_adapter_parity_failed",
                         image_id=key, lora_training_started=False))
            return
    optimizer = torch.optim.AdamW(parameters.values(), lr=.0001, weight_decay=.0001)

    def step(key):
        cached, box, target, _ = train[key]
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = edge_loss(decode(predictor, cached, box)[0], target)
        loss.backward()
        if (any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters.values())
                or any(p.grad is not None for p in sam.parameters() if not p.requires_grad)):
            raise ValueError("LoRA gradient isolation failed")
        if not any(torch.count_nonzero(p.grad) for p in parameters.values()):
            raise ValueError("No adapter received a nonzero gradient")
        optimizer.step()
        return dict(loss=float(loss.detach()), seconds=time.perf_counter()-start)

    smoke = [step(key) for key in list(train)[:2]]
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    feasible = rss < 34 * 1024**3 and max(s["seconds"] for s in smoke) * 96 < 60*60
    atomic_json(out / "smoke.json", dict(identity=pilot_identity, steps=smoke, max_rss_bytes=rss,
                projections=inject, parameters=sum(p.numel() for p in parameters.values()), feasible=feasible))
    if not feasible:
        atomic_json(out / "decision.json", dict(status="local_budget_exceeded", lora_training_started=True,
                     training_updates=2))
        return

    rng = torch.Generator().manual_seed(42)
    keys = list(train)
    losses = []
    for _ in range(3):
        losses.append(float(np.mean([step(keys[i])["loss"] for i in torch.randperm(len(keys), generator=rng)])))
    train.clear()
    cp = out / "decoder_lora_rank4.pt"
    torch.save(dict(identity=pilot_identity, weights={k: v.detach() for k, v in parameters.items()}), cp)
    development = manifests["development"]
    controls = []
    for key in sorted(development):
        if key in selected["development"]:
            continue
        row = development[key]
        if not any(o["category_id"] >= 10 for o in row["objects"]):
            continue
        raw, _ = load_fresh(root, "development", "v4", row, identity)
        if np.any(raw["labels"] == 3):
            controls.append(key)
        if len(controls) == 16:
            break
    from multimodal_ecommerce.dress_class_study import heads
    from multimodal_ecommerce.dress_quality import score_branch
    fixed, dress = heads(spec)
    details, comparisons = [], {}
    for tag, keys in (("edge", sorted(selected["development"])), ("ordinary", controls)):
        before, after = [], []
        for key in keys:
            row = development[key]
            raw, x = load_fresh(root, "development", "v4", row, identity)
            scored = score_branch(raw, x, raw, x, fixed, dress)
            idx = np.flatnonzero(raw["labels"] == 3)
            image_cache = encoder_cache(predictor, row)
            masks = raw["masks"].copy()
            with torch.no_grad():
                for j in range(0, len(idx), 4):
                    ids = idx[j:j+4]
                    masks[ids] = decode(predictor, image_cache, raw["boxes"][ids]).numpy() > sam.mask_threshold
            g, gt, _ = ground_truth(row)
            common = dict(image_id=key, gt_labels=g.tolist(), labels=raw["labels"].tolist(),
                          scores=scored["scores"].tolist())
            bi, ai = _mask_overlaps(raw["masks"], gt), _mask_overlaps(masks, gt)
            before.append(dict(common, mask_ious=bi.tolist()))
            after.append(dict(common, mask_ious=ai.tolist()))
            if tag == "edge":
                e = selected["development"][key]
                j, k = e["instance"], e["target"]
                details.append(dict(image_id=key, target=k, mask_iou_before=float(bi[j,k]),
                                    mask_iou_after=float(ai[j,k]),
                                    boundary_f1_before=boundary_f1(raw["masks"][j], gt[k], e["tolerance_px"]),
                                    boundary_f1_after=boundary_f1(masks[j], gt[k], e["tolerance_px"])))
        comparisons[tag] = dict(images=len(keys),
             before=evaluate_curves(before, "mask_ious")["per_class"]["3"]["ap75"],
             after=evaluate_curves(after, "mask_ious")["per_class"]["3"]["ap75"])
    means = {key: float(np.mean([v[key] for v in details])) for key in details[0] if key.endswith(("before","after"))}
    improved = (means["mask_iou_after"] > means["mask_iou_before"]
                and means["boundary_f1_after"] > means["boundary_f1_before"]
                and comparisons["edge"]["after"] > comparisons["edge"]["before"]
                and comparisons["ordinary"]["after"] >= comparisons["ordinary"]["before"])
    atomic_json(out / "decision.json", dict(
        status="pilot_completed", lora_training_started=True, adapter=str(cp), adapter_sha256=sha256_file(cp),
        identity=pilot_identity, losses=losses, early_smoke=smoke, samples=records, training_updates=98,
        paired_cases=details, paired_means=means, dress_ap75=comparisons,
        next_full_regression_recommended=improved, default="v4"))
