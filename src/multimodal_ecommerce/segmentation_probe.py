"""Pixels-only detection trace. Ground truth is matched only after inference."""

import hashlib

import torch
from torchvision.ops import boxes as box_ops


def state_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def resize_boxes(boxes, source_hw, target_hw):
    sh, sw = source_hw
    th, tw = target_hw
    return boxes * boxes.new_tensor([tw / sw, th / sh, tw / sw, th / sh])


def filter_trace(decoded, logits, image_hw, score_threshold, nms_threshold, limit):
    """Mirror installed torchvision RoIHeads, retaining proposal lineage."""
    classes = logits.shape[-1]
    boxes = box_ops.clip_boxes_to_image(decoded, image_hw)[:, 1:].reshape(-1, 4)
    scores = logits.softmax(-1)[:, 1:].reshape(-1)
    labels = (
        torch.arange(1, classes, device=logits.device)
        .expand(len(logits), -1)
        .reshape(-1)
    )
    proposal_ids = (
        torch.arange(len(logits), device=logits.device)[:, None]
        .expand(-1, classes - 1)
        .reshape(-1)
    )

    def pack():
        return dict(
            boxes=boxes, scores=scores, labels=labels, proposal_ids=proposal_ids
        )

    def select(keep):
        nonlocal boxes, scores, labels, proposal_ids
        boxes, scores, labels, proposal_ids = (
            boxes[keep],
            scores[keep],
            labels[keep],
            proposal_ids[keep],
        )

    stages = dict(decoded=pack())
    select(torch.where(scores > score_threshold)[0])
    stages["score"] = pack()
    select(box_ops.remove_small_boxes(boxes, min_size=1e-2))
    stages["size"] = pack()
    select(box_ops.batched_nms(boxes, scores, labels, nms_threshold))
    stages["nms"] = pack()
    select(torch.arange(min(limit, len(scores)), device=scores.device))
    stages["final"] = pack()
    return stages


@torch.no_grad()
def probe_pixels(model, pixels):
    model.eval()
    images, _ = model.transform([pixels], None)
    features = model.backbone(images.tensors)
    proposals, _ = model.rpn(images, features, None)
    pooled = model.roi_heads.box_roi_pool(features, proposals, images.image_sizes)
    logits, regression = model.roi_heads.box_predictor(model.roi_heads.box_head(pooled))
    decoded = model.roi_heads.box_coder.decode(regression, proposals)
    trace = filter_trace(
        decoded,
        logits,
        images.image_sizes[0],
        model.roi_heads.score_thresh,
        model.roi_heads.nms_thresh,
        model.roi_heads.detections_per_img,
    )
    official = model.roi_heads.postprocess_detections(
        logits, regression, proposals, images.image_sizes
    )
    for key, values in zip(["boxes", "scores", "labels"], official):
        if key == "labels":
            assert torch.equal(trace["final"][key], values[0])
        else:
            torch.testing.assert_close(
                trace["final"][key], values[0], rtol=1e-5, atol=1e-6
            )
    # Independent standard forward, still pixels only. Never use GT proposals.
    prediction = model([pixels])[0]
    original_boxes = resize_boxes(
        trace["final"]["boxes"], images.image_sizes[0], pixels.shape[-2:]
    )
    torch.testing.assert_close(
        original_boxes, prediction["boxes"], rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        trace["final"]["scores"], prediction["scores"], rtol=1e-5, atol=1e-6
    )
    assert torch.equal(trace["final"]["labels"], prediction["labels"])
    return dict(
        proposals=proposals[0],
        logits=logits,
        scores=logits.softmax(-1),
        decoded=decoded,
        stages=trace,
        resized_hw=images.image_sizes[0],
        original_hw=tuple(pixels.shape[-2:]),
        prediction=prediction,
        standard_forward_matches=True,
    )


@torch.no_grad()
def score_fixed_proposals(model, pixels, proposals, resized_hw):
    """Score saved detector proposals; no ground truth enters this diagnostic."""
    model.eval()
    images, _ = model.transform([pixels], None)
    if tuple(images.image_sizes[0]) != tuple(resized_hw):
        raise ValueError("Fixed-proposal resize identity mismatch")
    features = model.backbone(images.tensors)
    pooled = model.roi_heads.box_roi_pool(features, [proposals], images.image_sizes)
    logits, _ = model.roi_heads.box_predictor(model.roi_heads.box_head(pooled))
    return logits, logits.softmax(-1)


def best_iou(target, boxes):
    return float(box_ops.box_iou(target[None], boxes).max()) if len(boxes) else 0.0


def match_gt(probe, gt):
    """Offline per-GT candidate coverage, not AP or one-to-one confusion."""
    boxes = resize_boxes(gt["boxes"], probe["original_hw"], probe["resized_hw"])
    prediction = probe["prediction"]
    output = []
    for index, (box, label) in enumerate(zip(boxes, gt["labels"])):
        label = int(label)
        overlaps = box_ops.box_iou(box[None], probe["proposals"])[0]
        recalled = overlaps >= 0.5
        best = int(overlaps.argmax()) if len(overlaps) else None
        record = dict(
            object_index=index,
            category_id=label,
            rpn_best_iou=float(overlaps.max()) if len(overlaps) else 0.0,
            best_proposal_id=best,
            top_class=int(probe["scores"][best].argmax()) if best is not None else None,
            p0=None,
            p1=None,
            p2=None,
            p3=None,
            logit_margin_3_vs_1_2=None,
            target_score_on_recalled_proposals=(
                float(probe["scores"][recalled, label].max())
                if recalled.any()
                else None
            ),
        )
        if best is not None:
            record.update(
                {f"p{c}": float(probe["scores"][best, c]) for c in [0, 1, 2, 3]}
            )
            record["logit_margin_3_vs_1_2"] = float(
                probe["logits"][best, 3] - probe["logits"][best, [1, 2]].max()
            )
        for name, stage in probe["stages"].items():
            record[f"{name}_best_iou"] = best_iou(
                box, stage["boxes"][stage["labels"] == label]
            )
        correct = prediction["labels"] == label
        record["final_any_box_iou"] = best_iou(gt["boxes"][index], prediction["boxes"])
        record["final_target_box_iou"] = best_iou(
            gt["boxes"][index], prediction["boxes"][correct]
        )
        mask = gt["masks"][index] > 0

        def mask_overlap(ms):
            vals = []
            for pred in ms:
                union = torch.logical_or(pred, mask).sum()
                vals.append(
                    float(torch.logical_and(pred, mask).sum() / union) if union else 0.0
                )
            return max(vals, default=0.0)

        masks = prediction["masks"][:, 0] >= 0.5
        record["final_any_mask_iou"] = mask_overlap(masks)
        record["final_target_mask_iou"] = mask_overlap(masks[correct])
        record["rpn_recalled_50"] = record["rpn_best_iou"] >= 0.5
        for first, last in [
            ("decoded", "score"),
            ("score", "size"),
            ("size", "nms"),
            ("nms", "final"),
        ]:
            record[f"lost_{first}_to_{last}"] = (
                record[first + "_best_iou"] >= 0.5 and record[last + "_best_iou"] < 0.5
            )
        record["regression_loss"] = (
            record["rpn_recalled_50"] and record["decoded_best_iou"] < 0.5
        )
        record["mask_loss"] = (
            record["final_target_box_iou"] >= 0.5
            and record["final_target_mask_iou"] < 0.5
        )
        output.append(record)
    return output
