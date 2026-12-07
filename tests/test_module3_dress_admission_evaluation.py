import numpy as np
import pytest

from multimodal_ecommerce.dress_admission_evaluation import admission_row, evaluate_admission


def _mask(column):
    mask = np.zeros((8, 8), bool)
    mask[:, column:column + 2] = True
    return mask


def _pred(labels, masks, scores, links=None):
    count = len(labels)
    p = dict(labels=np.asarray(labels, np.int64), masks=np.stack(masks),
             boxes=np.tile(np.array([0, 0, 8, 8], np.float32), (count, 1)),
             scores=np.asarray(scores, np.float32))
    if links is not None:
        p.update(is_supplement=np.asarray(links) >= 0,
                 linked_baseline_indices=np.asarray(links, np.int64),
                 source=np.asarray(["v4" if i < 0 else "local" for i in links], dtype="U8"))
    return p


def _case(image_id, recovered_later=False, extra=None):
    top, bottom, dress = (_mask(x) for x in (0, 2, 4))
    native = _pred([1, 2, 1], [top, bottom, dress], [.9, .8, .7])
    if recovered_later:
        baseline = _pred([1, 2, 1], [top, bottom, dress], [.9, .8, .7], [-1, -1, -1])
    else:
        baseline = _pred([1, 2, 1, 3], [top, bottom, dress, dress], [.9, .8, .7, .6],
                         [-1, -1, -1, 2])
    if extra is None:
        candidate = baseline
    else:
        link = {"dress": 2, "top": 0}[extra]
        candidate = _pred([*baseline["labels"], 3], [*baseline["masks"], native["masks"][link]],
                          [*baseline["scores"], .3], [*baseline["linked_baseline_indices"], link])
    gt = (np.array([1, 2, 3]), np.stack([top, bottom, dress]), native["boxes"])
    return image_id, native, baseline, candidate, gt


def test_gate_protects_metrics_and_uses_total_precision_at_boundary():
    rows = [
        admission_row(*_case("a")),
        admission_row(*_case("b")),
        admission_row(*_case("c", extra="top")),
        admission_row(*_case("d", recovered_later=True, extra="dress")),
    ]
    results = evaluate_admission(reversed(rows))
    assert results["baseline"]["recovery"]["recovered"] == 3
    assert results["candidate"]["recovery"]["incremental_precision"] == .8
    assert results["additional"]["recovery"]["incremental_precision"] == .5
    assert results["additional"]["recovery"]["recovered"] == 1
    assert results["gate"]["passed"]
    assert not evaluate_admission(rows, min_precision=.81)["gate"]["passed"]


def test_duplicate_of_frozen_supplement_is_not_new_recovery():
    row = admission_row(*_case("a", extra="dress"))
    assert row["additional"][0]["baseline_covered"]
    assert row["additional"][0]["outcome"] == "redundant"
    results = evaluate_admission([row])
    assert results["candidate"]["recovery"]["recovered"] == 1
    assert not results["gate"]["checks"]["more_true_recoveries"]


def test_unchanged_ap_does_not_excuse_modifying_a_frozen_score():
    image, native, baseline, candidate, gt = _case("a", extra="top")
    candidate["scores"][3] = .61
    with pytest.raises(ValueError, match="Frozen Stage 1 prediction changed: scores"):
        admission_row(image, native, baseline, candidate, gt)


def test_added_provenance_may_widen_string_dtype_but_not_change_old_values():
    image, native, baseline, candidate, gt = _case("a", extra="top")
    candidate["source"] = np.r_[candidate["source"][:-1], ["weighted_clip_admission"]]
    assert len(admission_row(image, native, baseline, candidate, gt)["additional"]) == 1
    candidate["source"][3] = "something_else"
    with pytest.raises(ValueError, match="Frozen Stage 1 prediction changed: source"):
        admission_row(image, native, baseline, candidate, gt)
