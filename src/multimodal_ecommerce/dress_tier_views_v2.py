"""Create conditional crop views with the existing frozen visual towers."""

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from multimodal_ecommerce.dress_visual_verifier import FrozenCropEncoder, proposal_views

VIEW_SPECS = {
    "v0": dict(padding=0.15, horizontal_flip=False),
    "v1": dict(padding=0.15, horizontal_flip=True),
    "v2": dict(padding=0.30, horizontal_flip=False),
}


class FrozenMultiviewEncoder(FrozenCropEncoder):
    """Add explicit conditional crop transforms without changing legacy inference."""

    @classmethod
    def from_encoder(cls, encoder: FrozenCropEncoder) -> "FrozenMultiviewEncoder":
        """Wrap an already loaded frozen encoder without duplicating its weights.

        Args:
            encoder: The existing native frozen crop encoder.

        Returns:
            A view-capable wrapper sharing model and processor, with independent
            metadata. The original encoder receives no hooks or changes.
        """
        if not isinstance(encoder, FrozenCropEncoder):
            raise TypeError("Expected an existing frozen crop encoder")
        result = cls.__new__(cls)
        result.__dict__.update(encoder.__dict__)
        result.identity = copy.deepcopy(encoder.identity)
        return result

    def view_identity(self, view: str) -> dict[str, Any]:
        """Identify a view together with its frozen encoder and implementation.

        Args:
            view: One of the fixed V0, horizontal-flip V1 or wider-context V2 names.

        Returns:
            The model identity, deterministic view specification and their digest.
        """
        if view not in VIEW_SPECS:
            raise ValueError("Unknown conditional crop view " + str(view))
        value = dict(
            schema_version=1,
            encoder=self.identity,
            view=view,
            transform=VIEW_SPECS[view],
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        return dict(value, identity_sha256=hashlib.sha256(encoded).hexdigest())

    def encode_view(
        self,
        image: Image.Image | np.ndarray,
        masks: np.ndarray,
        boxes: np.ndarray,
        view: str = "v0",
    ) -> np.ndarray:
        """Encode one original or transformed foreground/context pair per mask.

        Args:
            image: Original RGB pixels, without annotation or split information.
            masks: Complete original-resolution candidate masks.
            boxes: Original XYXY detection boxes associated with the candidates.
            view: Fixed crop variant, defaulting to the exact legacy V0 path.

        Returns:
            Normalized foreground and context embeddings, concatenated per mask.
        """
        if view not in VIEW_SPECS:
            raise ValueError("Unknown conditional crop view " + str(view))
        if view == "v0":
            return self.encode(image, masks, boxes)
        masks, boxes = np.asarray(masks), np.asarray(boxes)
        if masks.ndim != 3 or boxes.shape != (len(masks), 4):
            raise ValueError("Expected N original-size masks and N XYXY boxes")
        if not len(boxes):
            return np.empty((0, 2 * self.projection_dim), dtype=np.float32)
        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.asarray(image))
        image = image.convert("RGB")
        settings = VIEW_SPECS[view]
        views = []
        for mask, box in zip(masks, boxes, strict=True):
            pair = proposal_views(
                image, mask, box, size=self.size, padding=settings["padding"]
            )
            if settings["horizontal_flip"]:
                pair = tuple(ImageOps.mirror(crop) for crop in pair)
            views.extend(pair)
        return self._encode_prepared(views, len(boxes))

    def _encode_prepared(self, views, count):
        import torch
        import torch.nn.functional as functional

        encoded = []
        with torch.inference_mode():
            for offset in range(0, len(views), self.batch_size):
                batch = views[offset : offset + self.batch_size]
                if self.backend == "fgclip2_native":
                    inputs = self.processor(
                        images=batch, do_resize=False, return_tensors="pt"
                    ).to(self.device)
                    vectors = self.model(
                        pixel_values=inputs.pixel_values,
                        pixel_attention_mask=inputs.pixel_attention_mask,
                        spatial_shapes=inputs.spatial_shapes,
                    ).pooler_output
                else:
                    pixels = self.processor(
                        images=batch,
                        do_resize=False,
                        do_center_crop=False,
                        return_tensors="pt",
                    ).pixel_values
                    vectors = self.model(
                        pixel_values=pixels.to(self.device)
                    ).image_embeds
                encoded.append(
                    functional.normalize(vectors.float(), dim=-1).cpu().numpy()
                )
        features = np.concatenate(encoded, axis=0).reshape(
            count, 2 * self.projection_dim
        )
        norms = np.linalg.norm(features.reshape(-1, self.projection_dim), axis=1)
        if not np.isfinite(features).all() or not np.allclose(
            norms, 1.0, atol=1e-5, rtol=0
        ):
            raise ValueError("Invalid conditional-view visual embedding")
        return features
