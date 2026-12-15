"""Fresh inference cannot precede two passing regressions or switch candidates."""

import numpy as np
from PIL import Image
import pytest

from module3_lower_selective_fresh import image_fingerprint, ready
from multimodal_ecommerce.dress_inference import atomic_json


def records(root, passed=True):
    atomic_json(root / "frozen_candidate.json", dict(variant="B2", threshold=0.7))
    atomic_json(
        root / "regression.json",
        {
            role: dict(
                verdict={"passed": passed}, identity=dict(variant="B2", threshold=0.7)
            )
            for role in ("formal", "confirmation")
        },
    )


def test_fresh_is_blocked_when_known_regression_fails(tmp_path):
    records(tmp_path, False)
    with pytest.raises(ValueError, match="Both known regressions"):
        ready(tmp_path)


def test_fresh_uses_the_same_frozen_variant(tmp_path):
    records(tmp_path)
    ready(tmp_path)
    atomic_json(tmp_path / "frozen_candidate.json", dict(variant="B1", threshold=None))
    with pytest.raises(ValueError, match="candidate differs"):
        ready(tmp_path)


def test_image_fingerprint_is_deterministic_and_pixel_based(tmp_path):
    pixels = np.tile(np.arange(9, dtype=np.uint8) * 20, (8, 1))
    path = tmp_path / "gradient.png"
    Image.fromarray(pixels).save(path)
    first = image_fingerprint(path)
    assert first == image_fingerprint(path)
    Image.fromarray(pixels[:, ::-1]).save(path)
    assert image_fingerprint(path) != first
