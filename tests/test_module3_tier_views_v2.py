"""Check view geometry and legacy feature equivalence without loading weights."""

from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageOps
import pytest
import torch

from multimodal_ecommerce.dress_tier_views_v2 import FrozenMultiviewEncoder
from multimodal_ecommerce.dress_visual_verifier import FrozenCropEncoder, proposal_views


class _Inputs(SimpleNamespace):
    def to(self, _device):
        return self


def _encoder(backend="laion_openclip"):
    encoder = object.__new__(FrozenMultiviewEncoder)
    encoder.size = 16
    encoder.projection_dim = 3
    encoder.batch_size = 3
    encoder.device = "cpu"
    encoder.backend = backend
    encoder.identity = dict(repository="fixture", files={"model": "frozen"})
    encoder.seen = []

    def processor(*, images, **_kwargs):
        encoder.seen.extend(np.asarray(image).copy() for image in images)
        pixels = torch.stack(
            [
                torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float()
                for image in images
            ]
        )
        return _Inputs(
            pixel_values=pixels, pixel_attention_mask=None, spatial_shapes=None
        )

    def model(*, pixel_values, **_kwargs):
        vectors = pixel_values[:, :, 0, 0] + 1
        return SimpleNamespace(image_embeds=vectors, pooler_output=vectors)

    encoder.processor = processor
    encoder.model = model
    return encoder


def _example():
    pixels = np.arange(32 * 24 * 3, dtype=np.uint16).reshape(32, 24, 3) % 256
    image = Image.fromarray(pixels.astype(np.uint8))
    masks = np.zeros((2, 32, 24), dtype=bool)
    masks[0, 4:29, 5:18] = True
    masks[1, 20:31, 14:23] = True
    # The first tight upperwear box must still include the full lower mask crop.
    return image, masks, np.array([[5, 4, 18, 12], [14, 20, 23, 31]], np.float32)


@pytest.mark.parametrize("backend", ["laion_openclip", "fgclip2_native"])
def test_v0_features_match_the_legacy_encoder_exactly(backend):
    encoder = _encoder(backend)
    inputs = _example()
    reference = FrozenCropEncoder.encode(encoder, *inputs)
    actual = encoder.encode_view(*inputs)
    np.testing.assert_array_equal(actual, reference)
    assert actual.shape == (2, 6)
    np.testing.assert_allclose(
        np.linalg.norm(actual.reshape(-1, 3), axis=1), 1, atol=1e-5
    )


@pytest.mark.parametrize("backend", ["laion_openclip", "fgclip2_native"])
def test_horizontal_flip_applies_to_both_padded_crop_views(backend):
    encoder = _encoder(backend)
    image, masks, boxes = _example()
    encoder.encode_view(image, masks, boxes, "v1")
    expected = [
        np.asarray(ImageOps.mirror(crop))
        for mask, box in zip(masks, boxes)
        for crop in proposal_views(image, mask, box, size=16)
    ]
    assert len(encoder.seen) == 4
    for actual, reference in zip(encoder.seen, expected, strict=True):
        np.testing.assert_array_equal(actual, reference)


def test_wider_context_keeps_complete_foreground_and_clips_at_image_edge():
    encoder = _encoder()
    image, masks, boxes = _example()
    encoder.encode_view(image, masks, boxes, "v2")
    expected = [
        np.asarray(crop)
        for mask, box in zip(masks, boxes)
        for crop in proposal_views(image, mask, box, size=16, padding=0.30)
    ]
    original = [
        np.asarray(crop)
        for mask, box in zip(masks, boxes)
        for crop in proposal_views(image, mask, box, size=16)
    ]
    for actual, reference in zip(encoder.seen, expected, strict=True):
        np.testing.assert_array_equal(actual, reference)
    np.testing.assert_array_equal(encoder.seen[0], original[0])
    assert not np.array_equal(encoder.seen[1], original[1])


def test_view_identity_binds_transform_encoder_and_source():
    encoder = _encoder()
    identities = [encoder.view_identity(view) for view in ["v0", "v1", "v2"]]
    assert len({value["identity_sha256"] for value in identities}) == 3
    assert identities[0]["transform"]["padding"] == 0.15
    assert identities[1]["transform"]["horizontal_flip"] is True
    assert identities[2]["transform"]["padding"] == 0.30
    assert all(value["source_sha256"] for value in identities)
    old = encoder.view_identity("v0")["identity_sha256"]
    encoder.identity = dict(repository="other weights")
    assert encoder.view_identity("v0")["identity_sha256"] != old


def test_wrapper_reuses_loaded_weights_without_mutating_encoder_metadata():
    original = _encoder()
    wrapper = FrozenMultiviewEncoder.from_encoder(original)
    assert wrapper.model is original.model
    assert wrapper.processor is original.processor
    assert wrapper is not original
    np.testing.assert_array_equal(
        wrapper.encode_view(*_example()), original.encode(*_example())
    )
    wrapper.identity["files"]["model"] = "other receipt"
    assert original.identity["files"]["model"] == "frozen"
    with pytest.raises(TypeError, match="frozen crop"):
        FrozenMultiviewEncoder.from_encoder(SimpleNamespace())


def test_empty_candidates_and_unknown_view_are_explicit():
    encoder = _encoder()
    image, masks, boxes = _example()
    assert encoder.encode_view(image, masks[:0], boxes[:0], "v2").shape == (0, 6)
    assert encoder.seen == []
    with pytest.raises(ValueError, match="Unknown"):
        encoder.encode_view(image, masks, boxes, "random")
    with pytest.raises(ValueError, match="Unknown"):
        encoder.view_identity("random")
