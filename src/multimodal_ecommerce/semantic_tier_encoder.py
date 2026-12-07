"""Pinned FG-CLIP2 text, image and ROI evidence for clothing review."""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types
from typing import Any

import numpy as np
from PIL import Image

from multimodal_ecommerce.dress_visual_verifier import FGCLIP2_FILES, proposal_views
from multimodal_ecommerce.segmentation import sha256_file

CHECKPOINT = Path(
    ".cache/open_source_models/fg-clip2-base/430fbc8a912c86fd4de601381b6245a0edab22f0"
)
REVISION = "430fbc8a912c86fd4de601381b6245a0edab22f0"
PINNED_FILES = {
    **FGCLIP2_FILES,
    "configuration_fgclip2.py": "a554895ce535aacb123cbca527376b8bf97186201f80130d4925b44895674187",
    "modeling_fgclip2.py": "190fd0710336a885b74a1a2b3a7054824cd095d28348833ff45f5c0a3458c2d1",
    "tokenizer.json": "58a1696e79c9d97937389ed116f552a15c84811d7b8023918b86f4bc5775b1b0",
    "tokenizer_config.json": "607049b4766b302a66e31906a6b4729e01f623597c82262fb52e552f0d4f7fb4",
    "special_tokens_map.json": "baec30ea10906f16adb8c18af7a34023002c1746542612b8b41c9f09e1351351",
}
GROUPS = ("top", "bottom", "dress", "separates", "long_upper", "layered")
DESCRIPTIONS = {
    "top": (
        ("a short-sleeved top", "短袖上衣"),
        ("a long-sleeved top", "长袖上衣"),
        ("a short-sleeved jacket", "短袖外套"),
        ("a long-sleeved jacket", "长袖外套"),
        ("a vest", "背心"),
        ("a camisole top", "吊带上衣"),
    ),
    "bottom": (
        ("shorts", "短裤"),
        ("trousers", "长裤"),
        ("a separate skirt", "半身裙"),
    ),
    "dress": (
        ("a short-sleeved one-piece dress", "短袖连衣裙"),
        ("a long-sleeved one-piece dress", "长袖连衣裙"),
        ("a sleeveless one-piece dress", "无袖连衣裙"),
        ("a camisole one-piece dress", "吊带连衣裙"),
    ),
    "separates": (
        ("a separate top and skirt worn together", "独立的上衣与半身裙搭配"),
        ("a long top worn over trousers", "长上衣搭配长裤"),
    ),
    "long_upper": (("a long coat", "长外套"), ("a long shirt", "长款衬衫")),
    "layered": (
        ("several separate garments worn in layers", "多件独立衣物叠穿"),
        ("a jacket worn over a separate top", "外套与独立上衣叠穿"),
    ),
}
WALK_TYPES = ("short", "box", "long")


def prompt_bank() -> dict[str, dict[str, list[str]]]:
    """Build the fixed bilingual descriptions in a stable group order.

    Returns:
        Short, box and long description lists for every semantic group.
    """
    bank = {walk: {} for walk in WALK_TYPES}
    for group in GROUPS:
        for walk in WALK_TYPES:
            texts = []
            for english, chinese in DESCRIPTIONS[group]:
                if walk == "short":
                    texts.extend((f"a photo of {english}", f"一张{chinese}的照片"))
                elif walk == "box":
                    texts.extend(
                        (
                            f"the marked clothing region shows {english}",
                            f"标记的服饰区域是{chinese}",
                        )
                    )
                else:
                    texts.extend(
                        (
                            f"The image shows {english}. Identify the visible clothing by its whole structure.",
                            f"图中展示{chinese}。根据可见衣物的整体结构识别服饰。",
                        )
                    )
            bank[walk][group] = texts
    return bank


def _unit(values):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Semantic embeddings must be finite matrices")
    lengths = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(lengths <= 0):
        raise ValueError("Semantic embeddings contain a zero vector")
    return values / lengths


def _load_local_module(root):
    package = "_module3_semantic_fgclip2_native"
    if package + ".modeling_fgclip2" not in sys.modules:
        module = types.ModuleType(package)
        module.__path__ = [str(root)]
        sys.modules[package] = module
        for filename in ("configuration_fgclip2", "modeling_fgclip2"):
            name = package + "." + filename
            spec = importlib.util.spec_from_file_location(
                name, root / (filename + ".py")
            )
            loaded = importlib.util.module_from_spec(spec)
            sys.modules[name] = loaded
            # Compile the pinned source directly: a SourceFileLoader would write
            # __pycache__ beside these immutable model dependencies.  Loading both
            # siblings in order preserves the model's relative config import.
            source = root / (filename + ".py")
            exec(compile(source.read_bytes(), str(source), "exec"), loaded.__dict__)
    return sys.modules[package + ".modeling_fgclip2"]


class SemanticEncoder:
    """Encode clothing against matching native text and ROI representations."""

    def __init__(
        self,
        checkpoint: Path | str = CHECKPOINT,
        batch_size: int = 16,
        threads: int = 2,
        cache_parity_limit: int = 20,
    ):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoTokenizer, Siglip2ImageProcessorFast

        if batch_size < 1 or threads < 1 or cache_parity_limit < 1:
            raise ValueError("Encoder batch, threads and parity limit must be positive")
        root = Path(checkpoint)
        files = {name: sha256_file(root / name) for name in PINNED_FILES}
        if files != PINNED_FILES:
            raise ValueError(
                "FG-CLIP2 local code, tokenizer or weights differ from pinned files"
            )
        # Both local source files were inspected before this fixed-hash import.
        native = _load_local_module(root)
        config = native.Fgclip2Config.from_dict(
            json.loads((root / "config.json").read_text())
        )
        torch.set_num_threads(threads)
        model = native.Fgclip2Model(config)
        state = load_file(str(root / "model.safetensors"), device="cpu")
        model.load_state_dict(state, strict=True, assign=True)
        del state
        self.model = model.requires_grad_(False).eval()
        self.processor = Siglip2ImageProcessorFast.from_pretrained(
            root, local_files_only=True
        )
        self.tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
        self.batch_size = batch_size
        self.size = config.vision_config.patch_size * int(
            config.vision_config.num_patches**0.5
        )
        self.dimension = config.vision_config.hidden_size
        self.cache_parity_limit = cache_parity_limit
        self._parity_checked = 0
        self._cache_compatible = True
        self._bank = None
        self.identity = dict(
            repository="qihoo360/fg-clip2-base",
            revision=REVISION,
            files=files,
            device="cpu",
            threads=threads,
            global_views="whole_mask_and_context_15_percent",
            region_view="native_dense_roi_align_full_image_256_patches_mask_union_box",
            roi_box_rule="original_xyxy_union_complete_mask_bounds",
            channels=["short_foreground", "box_roi", "long_context"],
            groups=list(GROUPS),
            text_bank=prompt_bank(),
            source_sha256=sha256_file(Path(__file__)),
        )

    def text_bank(self) -> dict[str, Any]:
        """Return unit semantic prototypes for native short, box and long heads.

        Returns:
            Six prototypes per native text type, fixed descriptions and identity.
        """
        import torch

        if self._bank is None:
            result = dict(groups=list(GROUPS), texts=prompt_bank())
            for walk in WALK_TYPES:
                flattened = [
                    t for group in GROUPS for t in result["texts"][walk][group]
                ]
                maximum = 196 if walk == "long" else 64
                raw = self.tokenizer(flattened, padding=False, truncation=False)[
                    "input_ids"
                ]
                if any(len(tokens) > maximum for tokens in raw):
                    raise ValueError("Fixed semantic text bank would be truncated")
                vectors = []
                with torch.inference_mode():
                    for offset in range(0, len(flattened), self.batch_size):
                        batch = self.tokenizer(
                            flattened[offset : offset + self.batch_size],
                            padding="max_length",
                            max_length=maximum,
                            truncation=False,
                            return_tensors="pt",
                        )
                        values = self.model.get_text_features(**batch, walk_type=walk)
                        vectors.append(values.float().cpu().numpy())
                vectors = _unit(np.concatenate(vectors))
                prototypes, offset = [], 0
                for group in GROUPS:
                    size = len(result["texts"][walk][group])
                    prototypes.append(vectors[offset : offset + size].mean(axis=0))
                    offset += size
                result[walk] = _unit(np.asarray(prototypes))
            encoded = json.dumps(
                result["texts"], ensure_ascii=False, sort_keys=True
            ).encode()
            result["text_sha256"] = hashlib.sha256(encoded).hexdigest()
            self._bank = result
        return self._bank

    def _global_features(self, image, masks, boxes):
        import torch

        views = [
            view
            for mask, box in zip(masks, boxes, strict=True)
            for view in proposal_views(image, mask, box, size=self.size)
        ]
        results = []
        with torch.inference_mode():
            for offset in range(0, len(views), self.batch_size):
                inputs = self.processor(
                    images=views[offset : offset + self.batch_size],
                    do_resize=False,
                    return_tensors="pt",
                )
                value = self.model.get_image_features(**inputs)
                results.append(value.float().cpu().numpy())
        return _unit(np.concatenate(results)).reshape(len(boxes), 2 * self.dimension)

    def _region_features(self, image, boxes):
        import torch

        with torch.inference_mode():
            inputs = self.processor(images=[image], return_tensors="pt")
            result = self.model.get_image_region_features(
                **inputs,
                image_sizes=[(image.height, image.width)],
                region_infos=[np.asarray(boxes).tolist()],
            )
        if not isinstance(result, list) or len(result) != 1:
            raise ValueError("Native FG-CLIP2 ROI output is missing")
        values = result[0].float().cpu().numpy()
        if values.shape != (len(boxes), self.dimension):
            raise ValueError(
                "Native FG-CLIP2 ROI output differs from candidate geometry"
            )
        return _unit(values)

    def encode(
        self,
        image_path: str | Path,
        masks: np.ndarray,
        boxes: np.ndarray,
        cached_fg: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Extract aligned foreground, ROI and context semantics from fixed masks.

        Args:
            image_path: Original image, with no GT or dataset metadata.
            masks: Complete original-image candidate masks.
            boxes: Original XYXY boxes belonging to those masks.
            cached_fg: Optional old foreground/context embeddings, pending parity checks.

        Returns:
            Unit 2304-dimensional features, six class scores, dress margin and cache audit.
        """
        masks, boxes = np.asarray(masks), np.asarray(boxes)
        if masks.ndim != 3 or boxes.shape != (len(masks), 4):
            raise ValueError("Semantic candidate mask and box counts differ")
        if not np.isfinite(boxes).all():
            raise ValueError("Semantic candidate boxes must be finite")
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        if masks.shape[1:] != (image.height, image.width) or masks.dtype != np.bool_:
            raise ValueError("Semantic masks must be original-image boolean masks")
        count = len(boxes)
        if not count:
            return dict(
                features=np.empty((0, 3 * self.dimension), np.float32),
                scores=np.empty((0, len(GROUPS)), np.float32),
                margin=np.empty(0, np.float32),
                roi_boxes=np.empty((0, 4), np.float32),
                cached_fg_reused=False,
                cache_parity=dict(
                    checked=0, compatible=self._cache_compatible, absolute_error=None
                ),
            )
        if any(not mask.any() for mask in masks):
            raise ValueError("Semantic candidates contain an empty mask")
        if (
            np.any(boxes[:, 0] < 0)
            or np.any(boxes[:, 1] < 0)
            or np.any(boxes[:, 2] > image.width)
            or np.any(boxes[:, 3] > image.height)
            or np.any(boxes[:, 2] <= boxes[:, 0])
            or np.any(boxes[:, 3] <= boxes[:, 1])
        ):
            raise ValueError(
                "Semantic boxes must be positive and inside the original image"
            )
        cached = None
        if cached_fg is not None:
            cached = np.asarray(cached_fg, dtype=np.float32)
            if cached.shape != (count, 2 * self.dimension):
                raise ValueError(
                    "Old FG-CLIP2 features do not align with current candidates"
                )
            _unit(cached.reshape(-1, self.dimension))
            if not np.allclose(
                np.linalg.norm(cached.reshape(-1, self.dimension), axis=1), 1, atol=1e-5
            ):
                raise ValueError("Old FG-CLIP2 features are not normalized")
        absolute_error = None
        checked = 0
        global_features = None
        if (
            cached is None
            or not self._cache_compatible
            or self._parity_checked < self.cache_parity_limit
        ):
            global_features = self._global_features(image, masks, boxes)
            if cached is not None and self._cache_compatible:
                checked = min(count, self.cache_parity_limit - self._parity_checked)
                absolute_error = float(
                    np.max(np.abs(global_features[:checked] - cached[:checked]))
                )
                self._parity_checked += checked
                if absolute_error > 1e-5:
                    self._cache_compatible = False
        reused = (
            cached is not None
            and self._cache_compatible
            and self._parity_checked >= self.cache_parity_limit
        )
        if reused:
            global_features = cached
        roi_boxes = boxes.astype(np.float32, copy=True)
        for index, mask in enumerate(masks):
            rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(
                mask.any(axis=0)
            )
            mask_box = (columns[0], rows[0], columns[-1] + 1, rows[-1] + 1)
            roi_boxes[index, :2] = np.minimum(roi_boxes[index, :2], mask_box[:2])
            roi_boxes[index, 2:] = np.maximum(roi_boxes[index, 2:], mask_box[2:])
        region = self._region_features(image, roi_boxes)
        foreground, context = np.split(global_features, 2, axis=1)
        channels = (_unit(foreground), region, _unit(context))
        features = np.concatenate(channels, axis=1) / np.sqrt(3)
        bank = self.text_bank()
        scores = (
            sum(
                values @ bank[walk].T
                for values, walk in zip(channels, WALK_TYPES, strict=True)
            )
            / 3
        )
        dress = GROUPS.index("dress")
        negatives = [i for i in range(len(GROUPS)) if i != dress]
        margin = scores[:, dress] - scores[:, negatives].max(axis=1)
        return dict(
            features=features.astype(np.float32),
            scores=scores.astype(np.float32),
            margin=margin.astype(np.float32),
            roi_boxes=roi_boxes,
            cached_fg_reused=reused,
            cache_parity=dict(
                checked=checked,
                cumulative_checked=self._parity_checked,
                compatible=self._cache_compatible,
                absolute_error=absolute_error,
            ),
        )

    def close(self) -> None:
        """Release the native model and cached text tensors."""
        self.model = None
        self.processor = None
        self.tokenizer = None
        self._bank = None
        gc.collect()
