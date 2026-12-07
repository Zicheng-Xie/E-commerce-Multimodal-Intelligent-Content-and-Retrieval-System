from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import multimodal_ecommerce.dress_precision as precision


class FirstFeature:
    def predict_proba(self, x):
        return x[:, 0]


def item(image_id):
    # Original dual-verifier dress, a newly admitted actual upper, and a
    # low-scoring missed dress. The last candidate has unclear ground truth.
    return SimpleNamespace(
        image_id=image_id, labels=np.array([1, 1, 2, 2]), ids=np.arange(4),
        mask_ious=np.eye(4), gt_labels=np.array([3, 1, 3, 2]),
        class_targets=np.array([3, 1, 3, -1]),
        old_links=(0,), old_scores=(.6,), dedup=np.eye(4, dtype=bool),
        supplement_scores=np.array([.6, .8, .9, .4]),
        x=np.array([[.1], [.95], [.45], [.50]], dtype=np.float32),
        relation=np.zeros((4, 8), dtype=np.float32), hard=np.array([False, True, False, False]),
    )


def test_mining_uses_real_admission_and_caps_each_class_per_pair_id():
    earlier, later = item("train/002"), item("train/003")
    later.x[1] = .98
    later.x[2] = .5
    mined = precision.mine_examples([earlier, later], {earlier.image_id: 10, later.image_id: 10}, FirstFeature())
    assert [(z["image_id"], z["native_index"]) for z in mined["negative"]] == [(later.image_id, 1)]
    assert [(z["image_id"], z["native_index"]) for z in mined["positive"]] == [(earlier.image_id, 2)]
    with pytest.raises(ValueError, match="official train"):
        precision.mine_examples([item("validation/001")], {}, FirstFeature())


def test_relations_compare_a_whole_mask_to_two_neighbours_without_gt():
    masks = np.zeros((4, 6, 8), dtype=bool)
    masks[0, :, :3] = True
    masks[1, :3, :3] = True
    masks[2, 3:, :3] = True
    masks[3, :, 6:] = True
    features = np.zeros((4, 2598), dtype=np.float32)
    features[:, 36] = 1
    features[:, 1060] = 1
    rows = precision.extra_relations({"masks": masks, "labels": np.array([1, 1, 2, 1])},
                                    {"x": features, "ids": np.arange(4)})
    assert rows.shape == (4, precision.EXTRA_DIM)
    assert rows[0, [0, precision.PEER_DIM]].tolist() == [0., 0.]
    assert rows[3, [0, precision.PEER_DIM]].tolist() == [1., 1.]
    assert rows[0, -4:].tolist() == [1., 0., 1., 1.]
    assert rows[0, 5:7].tolist() == [1., 1.]
    assert rows[0, 4] < 0 < rows[0, precision.PEER_DIM + 4]


def test_equal_and_weighted_arms_use_same_data_and_relation_arm_inherits_loss(tmp_path, monkeypatch):
    known, new = item("train/010"), item("train/020")
    mined = precision.mine_examples([new], {new.image_id: 10}, FirstFeature())
    fits = []

    def fit(x, y, penalty, visual_weight):
        fits.append((x.copy(), y.copy(), penalty.copy()))
        return SimpleNamespace(save=lambda path: Path(path).write_bytes(b"sealed weights"))

    monkeypatch.setattr(precision, "MIN_HARD_GROUPS", 1)
    monkeypatch.setattr(precision, "_fit_linear", fit)
    result = precision.fit_models([known], [new], mined, tmp_path)
    assert result["B"]["twice_weighted_negatives"] == 0
    assert result["C"]["twice_weighted_negatives"] == 1
    np.testing.assert_array_equal(fits[0][0], fits[1][0])
    np.testing.assert_array_equal(fits[0][1], fits[1][1])
    assert fits[1][2].tolist() == [False, False, False, True, False]
    extras = {sample.image_id: np.zeros((4, precision.EXTRA_DIM), dtype=np.float32)
              for sample in (known, new)}
    result = precision.fit_models([known], [new], mined, tmp_path, choices=("D",),
                                  extras=extras, relation_parent="C")
    assert result["D"]["feature_count"] == fits[1][0].shape[1] + precision.EXTRA_DIM
    np.testing.assert_array_equal(fits[1][2], fits[2][2])
