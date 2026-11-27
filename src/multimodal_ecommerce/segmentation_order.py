"""Versioned per-epoch permutations, independent of model RNG state."""

import hashlib
import json

FROZEN = "frozen_manifest"
SHUFFLE = "epoch_hash_shuffle_v1"


def epoch_order(rows, policy, seed, epoch):
    if policy not in (FROZEN, SHUFFLE):
        raise ValueError("Unknown order policy")
    if epoch < 1:
        raise ValueError("Order epoch must be positive")
    ids = [row.get("image_id", str(i)) for i, row in enumerate(rows)]
    if policy == SHUFFLE and (
        any("image_id" not in row for row in rows) or len(set(ids)) != len(ids)
    ):
        raise ValueError("Shuffle requires unique image IDs")
    indices = list(range(len(rows)))
    if policy == SHUFFLE:
        indices.sort(
            key=lambda i: (
                hashlib.sha256(
                    f"module3-order-v1:{seed}:{epoch}:{ids[i]}".encode()
                ).hexdigest(),
                ids[i],
            )
        )
    ordered_ids = [ids[i] for i in indices]
    digest = hashlib.sha256(
        json.dumps(ordered_ids, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    return (
        indices,
        dict(policy=policy, epoch=epoch, sha256=digest, images=len(rows)),
        ordered_ids,
    )


def validate_order_state(state, config, rows):
    policy = config.get("order_policy", FROZEN)
    context = state.get("order_context")
    if context is None:
        if policy != FROZEN:
            raise ValueError("Shuffle checkpoint is missing order identity")
        return
    if context["policy"] != policy:
        raise ValueError("Checkpoint order policy mismatch")
    if rows is None:
        raise ValueError("Order validation requires the training list")
    _, expected, _ = epoch_order(rows, policy, config.get("seed", 42), context["epoch"])
    if context != expected or not 0 <= state["next_index"] <= len(rows):
        raise ValueError("Checkpoint epoch order hash or cursor mismatch")
    if state.get("pending_validation"):
        valid_epoch = state["epoch"]
    elif state["next_index"] > 0:
        valid_epoch = state["epoch"] + 1
    else:
        valid_epoch = None
    if (valid_epoch is not None and context["epoch"] != valid_epoch) or context[
        "epoch"
    ] not in [state["epoch"], state["epoch"] + 1]:
        raise ValueError("Order epoch does not match training phase")
