"""Train-only AP50 supervision and pixel-only lightweight scoring features."""

from __future__ import annotations

import time

import numpy as np
from PIL import Image

from multimodal_ecommerce.selected_segmentation import SelectedPredictor

FEATURE_NAMES = (
    ["dino_score", "native_quality"]
    + [f"phrase_{i}" for i in range(10)]
    + ["box_x0", "box_y0", "box_x1", "box_y1", "box_area", "box_log_aspect"]
    + [
        "mask_area",
        "mask_box_fill",
        "mask_outside_box",
        "mask_extent_x",
        "mask_extent_y",
        "mask_centroid_x",
        "mask_centroid_y",
        "mask_edge_density",
        "mask_image_border",
    ]
    + [f"mask_mean_{c}" for c in "rgb"]
    + [f"mask_std_{c}" for c in "rgb"]
    + [f"ring_mean_{c}" for c in "rgb"]
)


def extract_features(image_path: str, prediction: dict) -> np.ndarray:
    """Extract only image and prediction information, never annotations.

    Args:
        image_path: Source image pixels.
        prediction: Frozen H1 masks, boxes, labels and native detector scores.

    Returns:
        Finite ordered float32 features for each retained instance.
    """
    with Image.open(image_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255
    height, width = rgb.shape[:2]
    count = len(prediction["labels"])
    if prediction["alias_scores"].shape != (count, 10):
        raise ValueError("Original ten-phrase scores required")
    if prediction["masks"].shape != (count, height, width):
        raise ValueError("Mask/image dimensions differ")
    result = []
    for j, box in enumerate(prediction["boxes"]):
        mask = prediction["masks"][j]
        if mask.dtype != bool:
            raise ValueError("Native boolean masks required")
        area = int(mask.sum())
        x0, y0 = np.floor(box[:2]).astype(int)
        x1, y1 = np.ceil(box[2:]).astype(int)
        bw, bh = float(box[2] - box[0]), float(box[3] - box[1])
        inside = int(
            mask[max(0, y0) : min(height, y1), max(0, x0) : min(width, x1)].sum()
        )
        yy, xx = np.nonzero(mask)
        edge = int(
            np.count_nonzero(mask[1:] != mask[:-1])
            + np.count_nonzero(mask[:, 1:] != mask[:, :-1])
        )
        border = int(
            mask[0].sum() + mask[-1].sum() + mask[:, 0].sum() + mask[:, -1].sum()
        )
        pixels = rgb[mask]
        mean, std = (
            (pixels.mean(0), pixels.std(0)) if area else (np.zeros(3), np.zeros(3))
        )
        dx, dy = max(1, int(bw * 0.1)), max(1, int(bh * 0.1))
        region = rgb[
            max(0, y0 - dy) : min(height, y1 + dy),
            max(0, x0 - dx) : min(width, x1 + dx),
        ]
        ring_mask = ~mask[
            max(0, y0 - dy) : min(height, y1 + dy),
            max(0, x0 - dx) : min(width, x1 + dx),
        ]
        ring = region[ring_mask]
        ring_mean = ring.mean(0) if len(ring) else rgb.mean((0, 1))
        shape = [
            area / (width * height),
            inside / max(1, bw * bh),
            (area - inside) / max(1, area),
            (xx.max() - xx.min() + 1) / width if area else 0,
            (yy.max() - yy.min() + 1) / height if area else 0,
            (xx.mean() / width) if area else 0,
            (yy.mean() / height) if area else 0,
            edge / max(1, np.sqrt(area)),
            border / max(1, area),
        ]
        result.append(
            [
                float(prediction["scores"][j]),
                float(prediction["sam_quality"][j]),
                *prediction["alias_scores"][j].tolist(),
                box[0] / width,
                box[1] / height,
                box[2] / width,
                box[3] / height,
                bw * bh / (width * height),
                np.log(max(bw, 1) / max(bh, 1)),
                *shape,
                *mean.tolist(),
                *std.tolist(),
                *ring_mean.tolist(),
            ]
        )
    array = np.asarray(result, dtype=np.float32).reshape(count, len(FEATURE_NAMES))
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite feature")
    return array


def ap50_targets(
    predicted_labels: np.ndarray, gt_labels: np.ndarray, mask_ious: np.ndarray
) -> np.ndarray:
    """Build training labels for class-correct masks reaching IoU 0.5.

    Args:
        predicted_labels: Frozen predicted categories.
        gt_labels: Official train ground-truth categories only.
        mask_ious: Candidate-to-GT mask overlaps.

    Returns:
        Binary quality labels; duplicate good masks can both be positive.
    """
    if mask_ious.shape != (len(predicted_labels), len(gt_labels)):
        raise ValueError("Training overlap shape mismatch")
    return np.array(
        [
            max(mask_ious[j, gt_labels == c], default=0.0) >= 0.5
            for j, c in enumerate(predicted_labels)
        ],
        dtype=np.float32,
    )


def _network(dimensions: int, architecture: str):
    import torch

    if architecture == "linear":
        return torch.nn.Linear(dimensions, 1)
    if architecture == "mlp16":
        return torch.nn.Sequential(
            torch.nn.Linear(dimensions, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1)
        )
    raise ValueError("Unknown fixed scoring architecture")


def fit_head(features: np.ndarray, targets: np.ndarray, settings: dict) -> dict:
    """Fit one small network using only official train features and labels.

    Args:
        features: Candidate features from train images, one category only.
        targets: Binary AP50 quality targets from the same train images.
        settings: Fixed architecture, seed, optimizer and training configuration.

    Returns:
        Model and optimizer state, train normalization, loss history and timing.
    """
    import torch

    torch.set_num_threads(settings["threads"])
    torch.manual_seed(settings["seed"])
    if features.shape != (len(targets), len(FEATURE_NAMES)) or len(targets) == 0:
        raise ValueError("Invalid training feature matrix")
    mean = features.mean(0)
    scale = features.std(0)
    scale[scale < 1e-6] = 1
    x = torch.from_numpy((features - mean) / scale)
    y = torch.from_numpy(targets).reshape(-1, 1)
    network = _network(x.shape[1], settings["architecture"])
    optimizer = torch.optim.AdamW(
        network.parameters(),
        lr=settings["learning_rate"][settings["architecture"]],
        weight_decay=settings["weight_decay"],
    )
    generator = torch.Generator().manual_seed(settings["seed"])
    losses = []
    started = time.perf_counter()
    for _ in range(settings["epochs"]):
        order = torch.randperm(len(x), generator=generator)
        total = 0.0
        for begin in range(0, len(x), settings["batch_size"]):
            ids = order[begin : begin + settings["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                network(x[ids]), y[ids]
            )
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(ids)
        losses.append(total / len(x))
    return dict(
        model=network.state_dict(),
        optimizer=optimizer.state_dict(),
        torch_rng_state=torch.get_rng_state(),
        generator_state=generator.get_state(),
        mean=torch.from_numpy(mean),
        scale=torch.from_numpy(scale),
        settings=settings,
        losses=losses,
        seconds=time.perf_counter() - started,
        training_instances=len(x),
        positive_instances=int(targets.sum()),
    )


def head_probabilities(features: np.ndarray, checkpoint: dict) -> np.ndarray:
    """Evaluate a frozen head with its train-only normalization.

    Args:
        features: Pixel-only inference features in the frozen order.
        checkpoint: Verified fitted network and preprocessing state.

    Returns:
        Candidate quality probabilities with no annotation access.
    """
    import torch

    model = _network(len(FEATURE_NAMES), checkpoint["settings"]["architecture"])
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    x = (torch.from_numpy(features) - checkpoint["mean"]) / checkpoint["scale"]
    with torch.inference_mode():
        return torch.sigmoid(model(x)).reshape(-1).numpy()


def rescore(prediction: dict, features: np.ndarray, heads: dict, blend: float) -> dict:
    """Change retained upper/lower scores only; preserve dress and all geometry.

    Args:
        prediction: Original H1 arrays.
        features: Corresponding pixel-only features.
        heads: Category string to verified checkpoint mapping.
        blend: Fixed fraction of learned probability in the new score.

    Returns:
        A copied prediction dictionary with original scores retained separately.
    """
    scores = prediction["scores"].copy()
    for category, head in heads.items():
        if category not in ("1", "2"):
            raise ValueError("Dress scoring must stay unchanged")
        selected = prediction["labels"] == int(category)
        if np.any(selected):
            scores[selected] = (1 - blend) * scores[
                selected
            ] + blend * head_probabilities(features[selected], head)
    return dict(
        prediction, scores=scores, original_detection_scores=prediction["scores"].copy()
    )


class FocusedPredictor:
    """Experimental pixel-only score adaptation on top of unchanged H1 masks."""

    def __init__(self, selection: dict, heads: dict, blend: float) -> None:
        """Load the retained pretrained chain and independently fitted score heads.

        Args:
            selection: Verified current HQ-only selection.
            heads: Independent upper/lower checkpoints.
            blend: Frozen learned-score mixing fraction.
        """
        self.predictor = SelectedPredictor(selection)
        self.heads, self.blend = heads, blend

    def predict(self, image_path: str) -> tuple:
        """Infer masks and adapt scores without any target argument.

        Args:
            image_path: Source image pixels only.

        Returns:
            Standard predictions with changed selected scores and runtime receipts.
        """
        start = time.perf_counter()
        prediction, timing = self.predictor.predict(image_path)
        output = rescore(
            prediction, extract_features(image_path, prediction), self.heads, self.blend
        )
        return output, dict(
            timing,
            total_seconds=time.perf_counter() - start,
            focused_categories=sorted(self.heads),
        )
