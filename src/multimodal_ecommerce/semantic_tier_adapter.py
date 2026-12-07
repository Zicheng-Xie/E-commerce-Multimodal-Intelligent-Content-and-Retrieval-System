"""Balanced Tip-Adapter memories for frozen dress-region semantic features."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np

SETTINGS = dict(
    epochs=20,
    batch_size=64,
    learning_rate=0.001,
    weight_decay=0.0001,
    hard_negative_weight=2.0,
    consistency_weight=0.1,
    cache_per_class=128,
)


def _normalize(features):
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Semantic features must be a finite matrix")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError("Semantic features must have nonzero norm")
    return values / norms


def _array_digest(array):
    values = np.ascontiguousarray(array)
    header = json.dumps(dict(shape=values.shape, dtype=str(values.dtype))).encode()
    return hashlib.sha256(header + values.tobytes()).hexdigest()


def _training_data(features, labels, groups, image_ids):
    x = _normalize(features)
    y = np.asarray(labels)
    group_values = np.asarray(groups, dtype=str)
    image_values = np.asarray(image_ids, dtype=str)
    if (
        y.shape != (len(x),)
        or group_values.shape != y.shape
        or image_values.shape != y.shape
        or not np.isin(y, [0, 1]).all()
        or set(y.tolist()) != {0, 1}
    ):
        raise ValueError(
            "Training rows require both binary classes and aligned identities"
        )
    if np.any(group_values == "") or np.any(image_values == ""):
        raise ValueError("Training identity cannot be empty")
    return x, y.astype(np.int64), group_values, image_values


@dataclass
class TipCacheAdapter:
    """Frozen encoder memory with logits ordered as dress, other.

    Attributes:
        keys: Unit-normalized cache embeddings.
        labels: Cache labels, where 1 denotes dress and 0 denotes other clothing.
        cache_groups: Product-group identities of the stored examples.
        cache_image_ids: Image identities of the stored examples.
        metadata: Frozen fitting settings and training-source identities.
    """

    keys: np.ndarray
    labels: np.ndarray
    cache_groups: np.ndarray
    cache_image_ids: np.ndarray
    metadata: dict[str, Any]

    def predict_logits(
        self,
        features: np.ndarray,
        base_logits: np.ndarray,
        alpha: float = 1.0,
        beta: float = 1.0,
    ) -> np.ndarray:
        """Combine semantic logits with cache affinities.

        Args:
            features: Query embeddings from the same frozen feature interface.
            base_logits: Semantic logits in dress, other column order.
            alpha: Nonnegative strength of the memory contribution.
            beta: Positive exponential affinity sharpness.

        Returns:
            Two-column combined logits in dress, other order.
        """
        query = _normalize(features)
        base = np.asarray(base_logits, dtype=np.float32)
        if query.shape[1] != self.keys.shape[1] or base.shape != (len(query), 2):
            raise ValueError("Query features and semantic logits do not align")
        if (
            not np.isfinite(base).all()
            or not np.isfinite([alpha, beta]).all()
            or alpha < 0
            or beta <= 0
        ):
            raise ValueError("Semantic logits and cache parameters must be finite")
        similarity = np.clip(query @ self.keys.T, -1.0, 1.0)
        affinity = np.exp(-float(beta) * (1.0 - similarity))
        values = np.column_stack((self.labels == 1, self.labels == 0)).astype(
            np.float32
        )
        return base + float(alpha) * (affinity @ values)

    def save(self, path: str | Path) -> None:
        """Atomically save weights and identities without Python object serialization.

        Args:
            path: Destination NPZ checkpoint.
        """
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=destination.parent, suffix=".npz", delete=False
            ) as stream:
                temporary = Path(stream.name)
                np.savez_compressed(
                    stream,
                    keys=self.keys,
                    labels=self.labels,
                    groups=self.cache_groups,
                    image_ids=self.cache_image_ids,
                    metadata=np.asarray(json.dumps(self.metadata, sort_keys=True)),
                )
            temporary.replace(destination)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()

    @classmethod
    def load(cls, path: str | Path) -> "TipCacheAdapter":
        """Load and validate a cache checkpoint.

        Args:
            path: NPZ checkpoint previously written by this class.

        Returns:
            A validated semantic memory.
        """
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != {"keys", "labels", "groups", "image_ids", "metadata"}:
                raise ValueError("Semantic cache checkpoint fields changed")
            keys, labels = data["keys"].copy(), data["labels"].copy()
            groups, image_ids = data["groups"].copy(), data["image_ids"].copy()
            metadata = json.loads(str(data["metadata"].item()))
        normalized, labels, groups, image_ids = _training_data(
            keys, labels, groups, image_ids
        )
        if (
            not np.allclose(keys, normalized, atol=1e-5, rtol=0)
            or metadata.get("schema_version") != 1
            or metadata.get("logit_columns") != ["dress", "other"]
            or len(set(zip(labels.tolist(), groups.tolist()))) != len(labels)
            or int(np.count_nonzero(labels == 1)) != int(np.count_nonzero(labels == 0))
        ):
            raise ValueError("Semantic cache weights or product identities are invalid")
        return cls(keys, labels, groups, image_ids, metadata)


def build_cache(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    image_ids: np.ndarray,
    *,
    seed: int = 42,
) -> TipCacheAdapter:
    """Select a balanced, product-deduplicated training-free memory.

    Args:
        features: Frozen region features for training examples.
        labels: Binary labels with dress encoded as 1.
        groups: Product-group identity for each example.
        image_ids: Training-image identity for each example.
        seed: Deterministic ordering seed.

    Returns:
        Memory containing at most 128 groups for each binary class.
    """
    x, y, group_values, image_values = _training_data(
        features, labels, groups, image_ids
    )
    selected = {}
    for label in (0, 1):
        indices = np.flatnonzero(y == label).tolist()

        def order(index):
            payload = f"semantic-cache:{seed}:{label}:{group_values[index]}:{image_values[index]}"
            return hashlib.sha256(payload.encode()).digest(), index

        chosen, used = [], set()
        for index in sorted(indices, key=order):
            if group_values[index] not in used:
                chosen.append(index)
                used.add(group_values[index])
        selected[label] = chosen
    per_class = min(SETTINGS["cache_per_class"], *(len(v) for v in selected.values()))
    indices = np.asarray(
        selected[1][:per_class] + selected[0][:per_class], dtype=np.int64
    )
    metadata = dict(
        schema_version=1,
        kind="tip_adapter",
        seed=int(seed),
        logit_columns=["dress", "other"],
        settings=dict(SETTINGS),
        cache_indices=indices.tolist(),
        training_rows=len(x),
        feature_sha256=_array_digest(x),
        labels_sha256=_array_digest(y),
        source_identity_sha256=hashlib.sha256(
            json.dumps(
                list(zip(group_values.tolist(), image_values.tolist())),
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode()
        ).hexdigest(),
    )
    return TipCacheAdapter(
        x[indices].copy(),
        y[indices].copy(),
        group_values[indices].copy(),
        image_values[indices].copy(),
        metadata,
    )


def fit(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    image_ids: np.ndarray,
    hard_negative: np.ndarray,
    *,
    base_logits: np.ndarray,
    paired_gt_features: np.ndarray | None = None,
    paired_gt_logits: np.ndarray | None = None,
    seed: int = 42,
    train: bool = True,
) -> tuple[TipCacheAdapter, dict[str, Any]]:
    """Fit only memory keys against fixed semantic evidence and GT labels.

    Args:
        features: Frozen training-region query features.
        labels: Binary GT labels, with dress encoded as 1.
        groups: Product groups used for cache deduplication.
        image_ids: Image identities retained in the checkpoint.
        hard_negative: Whether a clear negative was wrongly admitted by the old rule.
        base_logits: Fixed dress, other semantic logits for each training query.
        paired_gt_features: Optional paired GT-mask features, NaN rows for unpaired queries.
        paired_gt_logits: Corresponding GT-mask semantic logits, with matching NaN rows.
        seed: Repeatable initialization and mini-batch ordering seed.
        train: Whether to train keys, or return the training-free memory.

    Returns:
        Fitted cache and a training receipt. Encoder features and logits are copied.
    """
    started = time.perf_counter()
    x, y, _, _ = _training_data(features, labels, groups, image_ids)
    base = np.asarray(base_logits, dtype=np.float32)
    hard = np.asarray(hard_negative)
    if (
        base.shape != (len(x), 2)
        or not np.isfinite(base).all()
        or hard.shape != y.shape
    ):
        raise ValueError(
            "Training semantic logits and hard-negative flags do not align"
        )
    hard = hard.astype(bool) & (y == 0)
    cache = build_cache(x, y, groups, image_ids, seed=seed)
    receipt = dict(
        training_rows=len(x),
        positives=int(y.sum()),
        negatives=int((y == 0).sum()),
        hard_negatives=int(hard.sum()),
        seed=int(seed),
        updates=0,
        paired_rows=0,
        cache_per_class=len(cache.labels) // 2,
        losses=[],
    )
    paired, pair_logits, pair_valid = None, None, np.zeros(len(x), dtype=bool)
    if (paired_gt_features is None) != (paired_gt_logits is None):
        raise ValueError(
            "GT-mask features and their own semantic logits are required together"
        )
    if paired_gt_features is not None:
        paired = np.asarray(paired_gt_features, dtype=np.float32)
        pair_logits = np.asarray(paired_gt_logits, dtype=np.float32)
        if paired.shape != x.shape or pair_logits.shape != base.shape:
            raise ValueError("Paired GT-mask evidence does not align")
        pair_valid = np.isfinite(paired).all(axis=1) & np.isfinite(pair_logits).all(
            axis=1
        )
        pair_valid &= np.linalg.norm(np.nan_to_num(paired), axis=1) > 0
        normalized = np.zeros_like(paired)
        normalized[pair_valid] = _normalize(paired[pair_valid])
        paired = normalized
        pair_logits = np.nan_to_num(pair_logits)
        receipt["paired_rows"] = int(pair_valid.sum())
    if train:
        _train_keys(
            cache, x, y, base, hard, paired, pair_logits, pair_valid, seed, receipt
        )
    cache.metadata.update(
        kind="tip_adapter_f" if train else "tip_adapter",
        updates=receipt["updates"],
        losses=receipt["losses"],
        hard_negatives=receipt["hard_negatives"],
        paired_rows=receipt["paired_rows"],
        base_logits_sha256=_array_digest(base),
    )
    receipt["seconds"] = time.perf_counter() - started
    receipt["checkpoint_key_sha256"] = _array_digest(cache.keys)
    return cache, receipt


def _train_keys(
    cache, x, labels, base, hard, paired, pair_logits, pair_valid, seed, receipt
):
    import torch
    import torch.nn.functional as functional

    # Only the compact memory keys participate in autograd.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        keys = torch.nn.Parameter(torch.from_numpy(cache.keys.copy()))
        values = torch.from_numpy(
            np.column_stack((cache.labels == 1, cache.labels == 0)).astype(np.float32)
        )
        query, text = torch.from_numpy(x.copy()), torch.from_numpy(base.copy())
        targets = torch.from_numpy(1 - labels)
        weights = torch.from_numpy(
            np.where(hard, SETTINGS["hard_negative_weight"], 1.0).astype(np.float32)
        )
        valid = torch.from_numpy(pair_valid)
        gt_query = torch.from_numpy(paired.copy()) if paired is not None else None
        gt_text = (
            torch.from_numpy(pair_logits.copy()) if pair_logits is not None else None
        )
        optimizer = torch.optim.AdamW(
            [keys], lr=SETTINGS["learning_rate"], weight_decay=SETTINGS["weight_decay"]
        )
        generator = np.random.default_rng(seed)
        for _ in range(SETTINGS["epochs"]):
            total, examples = 0.0, 0
            order = generator.permutation(len(query))
            for start in range(0, len(query), SETTINGS["batch_size"]):
                indices = torch.from_numpy(
                    order[start : start + SETTINGS["batch_size"]]
                )
                normalized = functional.normalize(keys, dim=1)
                affinity = torch.exp(
                    -(1.0 - (query[indices] @ normalized.T).clamp(-1.0, 1.0))
                )
                logits = text[indices] + affinity @ values
                losses = functional.cross_entropy(
                    logits, targets[indices], reduction="none"
                )
                loss = (losses * weights[indices]).mean()
                paired_indices = indices[valid[indices]]
                if len(paired_indices):
                    gt_affinity = torch.exp(
                        -(
                            1.0
                            - (gt_query[paired_indices] @ normalized.T).clamp(-1.0, 1.0)
                        )
                    )
                    gt_logits = gt_text[paired_indices] + gt_affinity @ values
                    pred_affinity = torch.exp(
                        -(1.0 - (query[paired_indices] @ normalized.T).clamp(-1.0, 1.0))
                    )
                    pred_logits = text[paired_indices] + pred_affinity @ values
                    consistency = functional.mse_loss(
                        pred_logits.softmax(dim=1), gt_logits.softmax(dim=1)
                    )
                    loss = loss + SETTINGS["consistency_weight"] * consistency
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                receipt["updates"] += 1
                total += float(loss.detach()) * len(indices)
                examples += len(indices)
            receipt["losses"].append(total / examples)
        cache.keys = functional.normalize(keys.detach(), dim=1).cpu().numpy().copy()
