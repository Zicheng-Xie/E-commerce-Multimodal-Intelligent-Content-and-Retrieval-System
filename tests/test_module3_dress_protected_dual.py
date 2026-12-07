import numpy as np

from multimodal_ecommerce.dress_protected_dual_study import combine_dual


class FrozenVote:
    def __init__(self, votes):
        self.votes = votes

    def accept(self, features):
        assert len(features) == len(self.votes)
        return np.asarray(self.votes, dtype=bool)


def test_dual_agreement_keeps_only_shared_local_addition(monkeypatch):
    monkeypatch.setattr("multimodal_ecommerce.dress_protected_study.head_probabilities",
                        lambda x, head: np.full(len(x), .5, np.float32))
    mask = np.zeros((3, 6, 9), bool)
    mask[0, :3, :3] = True
    mask[1, 3:, 3:6] = True
    mask[2, 3:, 6:] = True
    pred = dict(
        boxes=np.array([[0, 0, 3, 3], [3, 3, 6, 6], [6, 3, 9, 6]], dtype=np.float32),
        masks=mask, labels=np.array([1, 2, 2]),
        scores=np.array([.6, .5, .4], dtype=np.float32))
    merged = combine_dual(
        pred, pred, np.zeros((3, 36), np.float32), np.arange(3),
        np.zeros((3, 1024), np.float32), np.zeros((3, 1536), np.float32),
        FrozenVote([1, 1, 0]), FrozenVote([0, 1, 1]), None,
        dict(max_supplements=2, dress_dedup_iou=.5))
    assert merged["labels"].tolist() == [1, 2, 2, 3]
    assert merged["linked_baseline_indices"].tolist() == [-1, -1, -1, 1]
    assert np.array_equal(merged["masks"][:3], pred["masks"])
    assert np.array_equal(merged["masks"][-1], pred["masks"][1])
