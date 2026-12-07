import numpy as np

from multimodal_ecommerce.dress_guard_model import GEOMETRY_FEATURES, whole_features
from multimodal_ecommerce.dress_guard_study import append_prompt, compact_guard, filter_local
from multimodal_ecommerce.dress_protected_output import append_dress_supplements, assert_protected_output


def _pred(labels, masks):
    count = len(labels)
    return dict(labels=np.asarray(labels, dtype=np.int64), masks=np.asarray(masks, dtype=bool),
                boxes=np.tile(np.asarray([0, 0, 8, 8], np.float32), (count, 1)),
                scores=np.full(count, .75, np.float32))


def test_guard_removes_contained_fragment_but_preserves_distinct_whole():
    whole = np.zeros((8, 8), bool)
    whole[:, :4] = True
    fragment = np.zeros_like(whole)
    fragment[:2, :3] = True
    separate = np.fliplr(whole)
    baseline = _pred([3, 1, 2], [whole, fragment, separate])
    dual = append_dress_supplements(baseline, _pred([3, 3], [fragment, separate]),
                                    linked_baseline_indices=[1, 2], dress_mask_iou_threshold=.5)
    output = filter_local(baseline, dual, baseline, [1, 2], None)
    assert_protected_output(baseline, output)
    assert np.array_equal(output["masks"][:3], baseline["masks"])
    assert output["linked_baseline_indices"].tolist() == [-1, -1, -1, 2]


def test_prompt_does_not_replace_local_or_change_sources():
    first = np.zeros((8, 8), bool)
    first[:, :2] = True
    second = np.roll(first, 2, axis=1)
    third = np.roll(first, 4, axis=1)
    baseline = _pred([1], [first])
    local = append_dress_supplements(baseline, _pred([3], [first]), source="local",
                                     linked_baseline_indices=[0])
    cfg = dict(max_supplements=2, dress_dedup_iou=.5)
    output = append_prompt(baseline, local, _pred([3, 3], [second, third]), None, None, "one-piece dress", cfg)
    assert output["source"].tolist() == ["v4", "local", "one-piece dress"]
    assert output["region_indices"][:2].tolist() == [0, 0]
    assert_protected_output(baseline, output)


def test_guard_tracks_dress_mask_ap_separately_from_original_baseline():
    whole = np.ones((8, 8), bool)
    partial = whole.copy()
    partial[:4] = False
    baseline = _pred([3], [partial])
    adapted = _pred([3], [whole])
    ground_truth = (np.array([3]), np.stack([whole]), adapted["boxes"])
    item, records = compact_guard("validation/001", baseline, adapted, ground_truth)
    assert item["mask_ious"] == [[1.0]]
    assert records == []


def test_geometry_stays_finite_on_very_short_dress_mask():
    mask = np.zeros((8, 8), bool)
    mask[0, :2] = True
    baseline = _pred([1], [mask])
    visual = np.zeros((1, 1024), np.float32)
    features = whole_features(baseline, [0], baseline, visual)
    assert features.shape == (1, len(GEOMETRY_FEATURES) + 1024)
    assert np.isfinite(features).all()
