"""Train a binary head on the upper/lower predictions it will see at runtime."""

import time

import numpy as np

from multimodal_ecommerce.ap50_head import FEATURE_NAMES, head_probabilities
from multimodal_ecommerce.dress_repair import classification_targets


def binary_targets(original_labels, gt_labels, overlaps):
    matched = classification_targets(gt_labels, overlaps)
    eligible = np.isin(original_labels, [1, 2]) & (matched >= 1)
    return np.where(eligible, (matched == 3).astype(np.int64), -1)


def network():
    import torch

    return torch.nn.Sequential(torch.nn.Linear(len(FEATURE_NAMES), 16),
                               torch.nn.ReLU(), torch.nn.Linear(16, 2))


def fit_binary(features, targets, config, seed):
    import torch

    start = time.perf_counter()
    torch.manual_seed(seed)
    keep = targets >= 0
    x, y = np.asarray(features[keep], dtype=np.float32), targets[keep]
    counts = np.bincount(y, minlength=2)
    if counts.min() < config["minimum_per_class"]:
        return None, dict(supported=False, class_counts=counts.tolist())
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-6] = 1.
    features_t, labels_t = torch.from_numpy((x - mean) / scale), torch.from_numpy(y)
    weight = torch.from_numpy((len(y) / (2 * counts)).astype(np.float32))
    model = network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    rng = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(config["epochs"]):
        epoch_loss = 0.
        for ids in torch.randperm(len(y), generator=rng).split(config["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(
                model(features_t[ids]), labels_t[ids], weight=weight)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach()) * len(ids)
        losses.append(epoch_loss / len(y))
    checkpoint = dict(state=model.state_dict(), mean=torch.from_numpy(mean),
                      scale=torch.from_numpy(scale), seed=seed,
                      feature_names=list(FEATURE_NAMES))
    return checkpoint, dict(supported=True, class_counts=counts.tolist(), losses=losses,
                            seconds=time.perf_counter()-start)


def probability(features, checkpoint):
    import torch

    if checkpoint["feature_names"] != list(FEATURE_NAMES):
        raise ValueError("Feature schema mismatch")
    model = network()
    model.load_state_dict(checkpoint["state"], strict=True)
    model.eval()
    x = (torch.from_numpy(features) - checkpoint["mean"]) / checkpoint["scale"]
    with torch.inference_mode():
        return model(x).softmax(dim=1)[:, 1].numpy()


def correction_mask(labels, probabilities, threshold):
    if probabilities.shape != labels.shape or not np.isfinite(probabilities).all():
        raise ValueError("Invalid binary confidence")
    # Compare at the native probability precision so equality is inclusive.
    return np.isin(labels, [1, 2]) & (probabilities >= np.asarray(threshold, probabilities.dtype))


def apply_binary(scored, features, probs, threshold, dress_head):
    changed = correction_mask(scored["labels"], probs, threshold)
    labels, scores = scored["labels"].copy(), scored["scores"].copy()
    if changed.any():
        labels[changed] = 3
        scores[changed] = (0.5 * scored["original_detection_scores"][changed]
                           + 0.5 * head_probabilities(features[changed], dress_head))
    return dict(scored, labels=labels, scores=scores), changed
