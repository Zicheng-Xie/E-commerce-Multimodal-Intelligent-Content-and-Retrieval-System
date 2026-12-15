"""Lossless HQ cache compaction, bounded reads and a 25 GB write reserve."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

RESERVE_BYTES = 25_000_000_000
MARGIN_BYTES = 1_048_576


class StorageReserveError(RuntimeError):
    pass


def bytes_hash(value):
    return hashlib.sha256(value).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def estimate_bytes(value):
    """Conservative uncompressed allocation, including shared tensor storages."""
    if isinstance(value, np.ndarray):
        return value.nbytes
    if hasattr(value, "untyped_storage"):
        return value.untyped_storage().nbytes()
    if isinstance(value, dict):
        return sum(estimate_bytes(k) + estimate_bytes(v) for k, v in value.items())
    if isinstance(value, (tuple, list)):
        return sum(estimate_bytes(v) for v in value)
    if isinstance(value, (str, bytes)):
        return len(value.encode("utf-8") if isinstance(value, str) else value)
    return 64


class StorageGuard:
    """Check every owned atomic allocation; never remove unrelated files."""

    def __init__(self, root, reserve_bytes=RESERVE_BYTES):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.reserve = int(reserve_bytes)
        if self.reserve < RESERVE_BYTES:
            raise ValueError("The user reserve cannot be lowered below 25 GB")
        self.minimum_observed_free = None

    def free(self):
        n = shutil.disk_usage(self.root).free
        self.minimum_observed_free = (
            n
            if self.minimum_observed_free is None
            else min(n, self.minimum_observed_free)
        )
        return n

    def check(self, additional_bytes=0):
        free = self.free()
        if free - self.reserve < int(additional_bytes) + MARGIN_BYTES:
            raise StorageReserveError(
                f"Preserve 25 GB: free={free}, requested={additional_bytes}, safety={MARGIN_BYTES}"
            )
        return free

    @contextmanager
    def locked(self):
        with (self.root / "storage.lock").open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield

    def _save(self, path, estimate, writer):
        path = Path(path).resolve()
        if not path.is_relative_to(self.root.parent):
            raise ValueError("Storage guard only writes this experiment")
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.locked():
            self.check(estimate)
            fd, name = tempfile.mkstemp(
                prefix=path.name + ".", suffix=".tmp", dir=path.parent
            )
            os.close(fd)
            temp = Path(name)
            try:
                writer(temp)
                self.check()
                os.replace(temp, path)
                self.check()
            finally:
                temp.unlink(missing_ok=True)

    def atomic_torch(self, path, value):
        import torch

        self._save(
            path, estimate_bytes(value) + MARGIN_BYTES, lambda p: torch.save(value, p)
        )

    def atomic_json(self, path, value):
        payload = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode(
            "utf-8"
        )
        self._save(path, len(payload) + 8192, lambda p: p.write_bytes(payload))

    def atomic_npz(self, path, **arrays):
        def save(p):
            with p.open("wb") as f:
                np.savez_compressed(f, **arrays)

        self._save(
            path,
            sum(np.asarray(v).nbytes for v in arrays.values()) + MARGIN_BYTES,
            save,
        )


def tensor_hash(tensor):
    import torch

    t = tensor.detach().cpu().contiguous()
    return bytes_hash(t.view(torch.uint8).numpy().tobytes())


def compact_cache(cache):
    """The pinned HQ decoder reads intermediate[0], never the remaining layers."""
    import torch

    if not isinstance(cache, dict) or not cache.get("intermediate"):
        raise ValueError("Missing HQ intermediate tensor")
    for t in (cache["features"], *cache["intermediate"]):
        if t.dtype != torch.float32 or not torch.isfinite(t).all():
            raise ValueError("Only finite original FP32 caches may migrate")
    return dict(
        cache,
        features=cache["features"]
        .detach()
        .cpu()
        .clone(memory_format=torch.preserve_format),
        intermediate=(
            cache["intermediate"][0]
            .detach()
            .cpu()
            .clone(memory_format=torch.preserve_format),
        ),
    )


def cache_metadata(cache):
    return {k: v for k, v in cache.items() if k not in ("features", "intermediate")}


def migrate_file(path, guard, audit_dir, expected_identity):
    """Prepare a verified replacement before releasing a redundant old cache."""
    import torch

    path = Path(path)
    if (
        path.is_symlink()
        or path.resolve().parent != (guard.root.parent / "lora_embeddings").resolve()
    ):
        raise ValueError("Migration only owns ordinary C embedding files")
    audit = Path(audit_dir) / (path.stem + ".json")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("identity") != expected_identity:
        raise ValueError("Original cache identity changed")
    before = file_hash(path)
    if audit.exists():
        entry = json.loads(audit.read_text())
        if before == entry["new_sha256"]:
            if len(saved["cache"]["intermediate"]) != 1:
                raise ValueError("Invalid migrated cache")
            entry["state"] = "committed"
            guard.atomic_json(audit, entry)
            return entry
        if before != entry["old_sha256"]:
            raise ValueError("Cache differs from migration journal")
    compact = compact_cache(saved["cache"])
    checks = dict(
        features=tensor_hash(compact["features"]),
        first_intermediate=tensor_hash(compact["intermediate"][0]),
    )
    value = dict(saved, cache=compact, storage_format="hq_first_intermediate_fp32_v1")
    temp = path.with_suffix(".compact.pt")
    if len(saved["cache"]["intermediate"]) == 1:
        entry = dict(
            state="committed",
            old_sha256=before,
            new_sha256=before,
            old_bytes=path.stat().st_size,
            new_bytes=path.stat().st_size,
            identity=expected_identity,
            retained=checks,
            metadata=cache_metadata(compact),
            path=str(path),
        )
        guard.atomic_json(audit, entry)
        return entry
    guard.atomic_torch(temp, value)
    verified = torch.load(temp, map_location="cpu", weights_only=False)
    if (
        not torch.equal(saved["cache"]["features"], verified["cache"]["features"])
        or not torch.equal(
            saved["cache"]["intermediate"][0], verified["cache"]["intermediate"][0]
        )
        or cache_metadata(saved["cache"]) != cache_metadata(verified["cache"])
        or verified["identity"] != expected_identity
    ):
        temp.unlink()
        raise ValueError("Lossless cache verification failed")
    entry = dict(
        state="prepared",
        old_sha256=before,
        new_sha256=file_hash(temp),
        old_bytes=path.stat().st_size,
        new_bytes=temp.stat().st_size,
        identity=expected_identity,
        retained=checks,
        metadata=cache_metadata(compact),
        path=str(path),
    )
    guard.atomic_json(audit, entry)
    with guard.locked():
        guard.check()
        os.replace(temp, path)
        guard.check()
    entry["state"] = "committed"
    guard.atomic_json(audit, entry)
    return entry


class TensorLRU:
    def __init__(self, capacity=2):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Cache capacity must be a positive integer")
        self.capacity = capacity
        self.values = OrderedDict()
        self.maximum_resident = 0

    def load(self, path, checksum):
        import torch

        key = str(path)
        if key in self.values:
            value, stored = self.values.pop(key)
            if stored != checksum:
                raise ValueError("LRU checksum changed")
            self.values[key] = (value, stored)
            return value
        if file_hash(path) != checksum:
            raise ValueError("Streaming cache bytes changed")
        while len(self.values) >= self.capacity:
            self.values.popitem(last=False)
        value = torch.load(path, map_location="cpu", weights_only=False)["cache"]
        if len(value["intermediate"]) != 1:
            raise ValueError("Only compact caches may stream")
        self.values[key] = (value, checksum)
        self.maximum_resident = max(self.maximum_resident, len(self.values))
        return value


class LazyEncoder(Mapping):
    def __init__(self, path, checksum, metadata, lru):
        self.path, self.checksum, self.metadata, self.lru = (
            path,
            checksum,
            metadata,
            lru,
        )

    def __getitem__(self, key):
        if key in self.metadata:
            return self.metadata[key]
        if key in ("features", "intermediate"):
            return self.lru.load(self.path, self.checksum)[key]
        raise KeyError(key)

    def __iter__(self):
        return iter((*self.metadata, "features", "intermediate"))

    def __len__(self):
        return len(self.metadata) + 2


class LazySample(Mapping):
    def __init__(self, metadata, target_loader):
        self.metadata, self.target_loader = metadata, target_loader

    def __getitem__(self, key):
        return self.target_loader() if key == "target" else self.metadata[key]

    def __iter__(self):
        return iter((*self.metadata, "target"))

    def __len__(self):
        return len(self.metadata) + 1
