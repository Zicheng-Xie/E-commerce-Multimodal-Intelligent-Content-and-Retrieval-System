"""Check native semantic alignment without loading the local model weights."""

from types import SimpleNamespace
import inspect
import sys

import numpy as np
from PIL import Image
import pytest
import torch

from multimodal_ecommerce.semantic_tier_encoder import (
    GROUPS,
    SemanticEncoder,
    _load_local_module,
    _unit,
    prompt_bank,
)


def test_local_native_import_never_writes_inside_checkpoint(tmp_path, monkeypatch):
    package = "_module3_semantic_fgclip2_native"
    names = [package, package + ".configuration_fgclip2", package + ".modeling_fgclip2"]
    originals = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    (tmp_path / "configuration_fgclip2.py").write_text("VALUE = 23\n")
    (tmp_path / "modeling_fgclip2.py").write_text(
        "from .configuration_fgclip2 import VALUE\nRESULT = VALUE + 1\n"
    )

    def checkpoint_snapshot():
        return {
            str(p.relative_to(tmp_path)): p.read_bytes() if p.is_file() else None
            for p in tmp_path.rglob("*")
        }

    before = checkpoint_snapshot()
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    try:
        native = _load_local_module(tmp_path)
        assert native.RESULT == 24
        assert _load_local_module(tmp_path) is native
        assert checkpoint_snapshot() == before
        assert sys.dont_write_bytecode is False
    finally:
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(originals)


def _encoder():
    encoder = SemanticEncoder.__new__(SemanticEncoder)
    encoder.dimension = 3
    encoder.batch_size = 16
    encoder.size = 16
    encoder.cache_parity_limit = 2
    encoder._parity_checked = 0
    encoder._cache_compatible = True
    encoder._bank = {
        walk: _unit(np.arange(18, dtype=np.float32).reshape(6, 3) + 1)
        for walk in ("short", "box", "long")
    }
    return encoder


def _inputs(tmp_path):
    image = tmp_path / "image.png"
    Image.new("RGB", (20, 32), (40, 100, 200)).save(image)
    masks = np.zeros((1, 32, 20), dtype=bool)
    masks[0, 5:29, 4:16] = True
    boxes = np.array([[4, 5, 16, 12]], np.float32)
    return image, masks, boxes


def _features(encoder):
    pair = np.r_[_unit([[1, 2, 3]])[0], _unit([[2, 3, 4]])[0]][None, :]
    encoder._global_features = lambda image, masks, boxes: np.repeat(
        pair, len(boxes), axis=0
    )
    encoder._region_features = lambda image, boxes: np.repeat(
        _unit([[3, 4, 5]]), len(boxes), axis=0
    )
    return pair


def test_fixed_bank_contains_all_thirteen_categories_and_bilingual_negatives():
    bank = prompt_bank()
    assert list(bank) == ["short", "box", "long"]
    assert tuple(bank["short"]) == GROUPS
    assert len(bank["short"]["top"]) == 12
    assert len(bank["short"]["bottom"]) == 6
    assert len(bank["short"]["dress"]) == 8
    assert any("separate top and skirt" in t for t in bank["box"]["separates"])
    assert any("叠穿" in t for t in bank["long"]["layered"])
    assert bank == prompt_bank()


def test_semantic_channels_match_short_box_long_and_unit_concatenation(tmp_path):
    encoder = _encoder()
    _features(encoder)
    result = encoder.encode(*_inputs(tmp_path))
    assert result["features"].shape == (1, 9)
    np.testing.assert_allclose(np.linalg.norm(result["features"], axis=1), 1)
    assert result["scores"].shape == (1, 6)
    expected = result["scores"][:, 2] - result["scores"][:, [0, 1, 3, 4, 5]].max(axis=1)
    np.testing.assert_array_equal(result["margin"], expected)
    assert not result["cached_fg_reused"]


def test_native_roi_keeps_the_whole_mask_when_detection_box_is_tight(tmp_path):
    encoder = _encoder()
    _features(encoder)
    observed = []

    def regions(image, boxes):
        observed.append(boxes.copy())
        return _unit([[3, 4, 5]])

    encoder._region_features = regions
    image, masks, boxes = _inputs(tmp_path)
    original = boxes.copy()
    encoder.encode(image, masks, boxes)
    np.testing.assert_array_equal(observed[0], [[4, 5, 16, 29]])
    np.testing.assert_array_equal(boxes, original)


def test_cache_reuse_waits_for_twenty_region_parity_policy_and_then_skips_global(
    tmp_path,
):
    encoder = _encoder()
    pair = _features(encoder)
    first = encoder.encode(*_inputs(tmp_path), cached_fg=pair)
    assert first["cache_parity"]["cumulative_checked"] == 1
    assert not first["cached_fg_reused"]
    second = encoder.encode(*_inputs(tmp_path), cached_fg=pair)
    assert second["cache_parity"]["cumulative_checked"] == 2
    assert second["cached_fg_reused"]
    encoder._global_features = lambda *_: pytest.fail(
        "Verified old global features were recomputed"
    )
    third = encoder.encode(*_inputs(tmp_path), cached_fg=pair)
    assert third["cached_fg_reused"]
    np.testing.assert_array_equal(third["features"], second["features"])


def test_incompatible_old_features_are_recorded_and_recomputed(tmp_path):
    encoder = _encoder()
    pair = _features(encoder)
    wrong = pair.copy().reshape(2, 3)[:, ::-1].copy().reshape(1, 6)
    result = encoder.encode(*_inputs(tmp_path), cached_fg=wrong)
    assert result["cache_parity"]["absolute_error"] > 1e-5
    assert not result["cache_parity"]["compatible"]
    assert not result["cached_fg_reused"]
    repeated = encoder.encode(*_inputs(tmp_path), cached_fg=wrong)
    assert not repeated["cached_fg_reused"]
    np.testing.assert_array_equal(repeated["features"], result["features"])


def test_missing_native_roi_is_an_error_without_global_fallback():
    encoder = _encoder()
    encoder.processor = lambda **_: {}
    encoder.model = SimpleNamespace(get_image_region_features=lambda **_: [])
    with pytest.raises(ValueError, match="ROI output is missing"):
        encoder._region_features(Image.new("RGB", (8, 8)), np.array([[1, 1, 7, 7]]))


def test_native_roi_receives_original_image_size_and_absolute_boxes():
    encoder = _encoder()
    encoder.processor = lambda **_: {}
    seen = {}

    def get_regions(**kwargs):
        seen.update(kwargs)
        return [torch.tensor([[3.0, 4.0, 0.0]])]

    encoder.model = SimpleNamespace(get_image_region_features=get_regions)
    result = encoder._region_features(
        Image.new("RGB", (20, 32)), np.array([[2, 3, 18, 29]])
    )
    assert seen["image_sizes"] == [(32, 20)]
    assert seen["region_infos"] == [[[2, 3, 18, 29]]]
    np.testing.assert_allclose(result, [[0.6, 0.8, 0]])


@pytest.mark.parametrize("which", ["empty", "bounds", "cache_shape", "cache_nan"])
def test_invalid_candidate_or_cache_is_rejected(tmp_path, which):
    encoder = _encoder()
    pair = _features(encoder)
    image, masks, boxes = _inputs(tmp_path)
    if which == "empty":
        masks[:] = False
    elif which == "bounds":
        boxes[0, 2] = 21
    elif which == "cache_shape":
        pair = pair[:, :-1]
    else:
        pair[0, 0] = np.nan
    with pytest.raises(ValueError):
        encoder.encode(image, masks, boxes, cached_fg=pair)


def test_empty_candidates_do_not_call_models(tmp_path):
    encoder = _encoder()
    image, masks, boxes = _inputs(tmp_path)
    result = encoder.encode(image, masks[:0], boxes[:0])
    assert result["features"].shape == (0, 9)
    assert result["scores"].shape == (0, 6)


def test_prediction_interface_excludes_gt_and_split_fields():
    assert list(inspect.signature(SemanticEncoder.encode).parameters) == [
        "self",
        "image_path",
        "masks",
        "boxes",
        "cached_fg",
    ]


def test_text_prototypes_average_within_group_then_normalize():
    encoder = _encoder()
    encoder._bank = None

    def tokenizer(texts, **kwargs):
        sequences = [[index + 1] for index, _ in enumerate(texts)]
        return (
            {"input_ids": torch.tensor(sequences)}
            if "return_tensors" in kwargs
            else {"input_ids": sequences}
        )

    def text_features(input_ids, walk_type):
        return torch.cat((input_ids.float(), torch.ones(len(input_ids), 2)), dim=1)

    encoder.tokenizer = tokenizer
    encoder.model = SimpleNamespace(get_text_features=text_features)
    bank = encoder.text_bank()
    for walk in ["short", "box", "long"]:
        assert bank[walk].shape == (6, 3)
        np.testing.assert_allclose(np.linalg.norm(bank[walk], axis=1), 1, atol=1e-6)
    assert bank["groups"] == list(GROUPS)
    assert len(bank["text_sha256"]) == 64
    assert encoder.text_bank() is bank


def test_text_bank_refuses_truncation():
    encoder = _encoder()
    encoder._bank = None
    encoder.tokenizer = lambda texts, **_: {"input_ids": [[1] * 65 for _ in texts]}
    with pytest.raises(ValueError, match="truncated"):
        encoder.text_bank()
