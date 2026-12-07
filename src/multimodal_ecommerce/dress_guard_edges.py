"""Frozen native HQ-SAM decoder adapters for the protected dress experiment."""

from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt
import torch
from torch import nn

from multimodal_ecommerce.dress_edge_lora import LowRankLinear
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.segmentation import sha256_file


def snapshot_embedding(predictor):
    return (predictor.features.detach(), tuple(f.detach() for f in predictor.interm_features),
            predictor.input_size, predictor.original_size)


@torch.no_grad()
def encode_image(predictor, row):
    with Image.open(row["image_path"]) as image:
        predictor.set_image(np.asarray(image.convert("RGB")))
    try:
        return snapshot_embedding(predictor)
    finally:
        predictor.reset_image()


def adapted_decoder(predictor):
    decoder = deepcopy(predictor.model.mask_decoder).requires_grad_(False).eval()
    for _, module in list(decoder.transformer.named_modules()):
        if all(isinstance(getattr(module, name, None), nn.Linear) for name in ("q_proj", "v_proj")):
            for name in ("q_proj", "v_proj"):
                original = getattr(module, name)
                adapter = LowRankLinear(original, rank=4).to(
                    device=original.weight.device, dtype=original.weight.dtype)
                setattr(module, name, adapter)
    parameters = {k: v for k, v in decoder.named_parameters() if v.requires_grad}
    if len(parameters) != 28 or sum(p.numel() for p in parameters.values()) != 23552:
        raise ValueError("Unexpected native HQ-SAM decoder attention layout")
    return decoder, parameters


def decode(predictor, decoder, image_cache, boxes):
    features, intermediate, input_size, original_size = image_cache
    sam = predictor.model
    boxes = predictor.transform.apply_boxes_torch(
        torch.as_tensor(boxes, dtype=torch.float32, device=features.device), original_size)
    with torch.no_grad():
        sparse, dense = sam.prompt_encoder(points=None, boxes=boxes, masks=None)
        position = sam.prompt_encoder.get_dense_pe()
    logits, _ = decoder(
        image_embeddings=features, image_pe=position, sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense, multimask_output=False, hq_token_only=True,
        interm_embeddings=intermediate)
    return sam.postprocess_masks(logits, input_size, original_size)[:, 0]


@torch.no_grad()
def refine_masks(predictor, decoder, image_cache, prediction):
    selected = np.flatnonzero(prediction["labels"] == 3)
    if not len(selected):
        return prediction
    masks = prediction["masks"].copy()
    for offset in range(0, len(selected), 4):
        ids = selected[offset:offset + 4]
        logits = decode(predictor, decoder, image_cache, prediction["boxes"][ids]).cpu().numpy()
        if logits.shape != (len(ids), *masks.shape[1:]):
            continue
        finite = np.isfinite(logits).all(axis=(1, 2))
        proposed = logits > predictor.model.mask_threshold
        valid = finite & proposed.any(axis=(1, 2))
        masks[ids[valid]] = proposed[valid]
    return dict(prediction, masks=masks)


def load_refiner(ready_artifact_dir, hq_predictor):
    """Load a pilot-eligible adapter without mutating the baseline decoder."""
    root = Path(ready_artifact_dir)
    result = read(root / "result.json")
    checkpoint = root / "decoder_lora_rank4.pt"
    if result["status"] != "pilot_passed" or result["adapter_sha256"] != sha256_file(checkpoint):
        raise ValueError("Dress boundary adapter did not pass the sealed pilot")
    decoder, parameters = adapted_decoder(hq_predictor)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if set(state["weights"]) != set(parameters) or state["identity"] != result["identity"]:
        raise ValueError("Dress boundary adapter checkpoint does not match the receipt")
    with torch.no_grad():
        for name, param in parameters.items():
            value = state["weights"][name]
            if value.shape != param.shape or not torch.isfinite(value).all():
                raise ValueError("Invalid attention adapter state")
            param.copy_(value)
    return lambda image_cache, prediction: refine_masks(
        hq_predictor, decoder, image_cache, prediction)


def hem_boundary_f1(predicted, target, start, tolerance):
    """Extract full edges first, to avoid measuring a false edge at the crop seam."""
    first, second = (mask & ~binary_erosion(mask) for mask in (predicted, target))
    first[:start] = False
    second[:start] = False
    if not first.any() or not second.any():
        return float(np.array_equal(first, second))
    p = float(np.mean(distance_transform_edt(~second)[first] <= tolerance))
    r = float(np.mean(distance_transform_edt(~first)[second] <= tolerance))
    return 2 * p * r / (p + r) if p + r else 0.0
