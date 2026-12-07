import numpy as np
import pytest

from multimodal_ecommerce.dress_prompt_supplement import append_prompt_supplements
from multimodal_ecommerce.dress_protected_output import FIELDS, append_dress_supplements


def _prediction(labels, scores, rectangles):
    dimensions = (35, 50)
    masks = np.zeros((len(labels), *dimensions), dtype=bool)
    boxes = []
    for mask, (x1, y1, x2, y2) in zip(masks, rectangles, strict=True):
        mask[y1:y2, x1:x2] = True
        boxes.append((x1, y1, x2, y2))
    return dict(
        labels=np.asarray(labels, dtype=np.int64),
        scores=np.asarray(scores, dtype=np.float32),
        boxes=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        masks=masks,
    )


def _prompts(scores, rectangles, alias_scores=None):
    result = _prediction([3] * len(scores), scores, rectangles)
    if alias_scores is None:
        alias_scores = [(score, 0.20, 0.15) for score in scores]
    return dict(
        result,
        phrases=np.full(len(scores), "long one-piece dress"),
        alias_scores=np.array(alias_scores, dtype=np.float32).reshape((-1, 3)),
    )


def _current(native, indices=()):
    ids = np.array(indices, dtype=np.int64)
    retained = {key: native[key][ids] for key in FIELDS}
    retained.update(labels=np.full(len(ids), 3), scores=np.full(len(ids), 0.873))
    return append_dress_supplements(
        native, retained, source="dual_clip_agreement", linked_baseline_indices=ids
    )


def test_prompt_merge_retains_every_frozen_row_and_reserves_existing_quota():
    native = _prediction(
        [1, 2, 3], [0.8, 0.6, 0.9], [(2, 2, 7, 10), (12, 3, 18, 30), (22, 3, 32, 30)]
    )
    current = _current(native, [1])
    prediction = _prompts(
        [0.70, 0.91, 0.95, 0.69, 0.28],
        [
            (1, 16, 9, 32),
            (12, 3, 18, 30),
            (24, 5, 28, 25),
            (37, 6, 46, 29),
            (10, 1, 20, 27),
        ],
    )
    result, trace = append_prompt_supplements(current, prediction, min_confidence=0.35)
    assert [record["reason"] for record in trace] == [
        "prompt_admitted",
        "dress_containment",
        "dress_containment",
        "quota",
        "below_confidence",
    ]
    assert trace[1]["duplicate_of"] == 3
    assert trace[2]["duplicate_of"] == 2
    assert trace[0]["output_index"] == 4
    for key, prior in current.items():
        prefix = result[key][: len(prior)]
        np.testing.assert_array_equal(prefix, prior)
        if key != "source":
            assert prefix.tobytes() == prior.tobytes()
    assert result["source"][-1] == prediction["phrases"][0]
    assert result["scores"][-1] == prediction["scores"][0]
    assert result["linked_baseline_indices"][-1] == -1
    assert result["region_indices"][-1] > current["region_indices"].max()


def test_prompt_novelty_vetoes_one_existing_fragment_without_requiring_two_parts():
    native = _prediction([1, 2], [0.8, 0.7], [(1, 1, 10, 9), (1, 9, 10, 17)])
    current = _current(native)
    prediction = _prompts([0.85, 0.65], [(1, 1, 10, 9), (1, 1, 10, 17)])
    result, trace = append_prompt_supplements(current, prediction, novel_only=True)
    assert [entry["reason"] for entry in trace] == [
        "native_mask_iou_gate",
        "prompt_admitted",
    ]
    assert trace[0]["duplicate_of"] == 0
    assert result["source_indices"][-1] == 1
    assert result["linked_baseline_indices"][-1] == -1
    _, reference = append_prompt_supplements(current, prediction)
    assert all(entry["accepted"] for entry in reference)

    empty_native = _current(_prediction([], [], []))
    result, _ = append_prompt_supplements(empty_native, prediction, novel_only=True)
    assert len(result["labels"]) == 2


def test_prompt_votes_and_score_ties_use_frozen_capture_order():
    current = _current(_prediction([], [], []))
    prediction = _prompts(
        [0.45, 0.45, 0.95],
        [(2, 2, 8, 20), (12, 3, 19, 18), (22, 2, 31, 34)],
        [[0.45, 0.25, 0.05], [0.45, 0.25, 0.10], [0.95, 0.20, 0.20]],
    )
    result, trace = append_prompt_supplements(
        current, prediction, min_confidence=0.45, min_phrase_votes=2
    )
    assert [entry["reason"] for entry in trace] == [
        "prompt_admitted",
        "prompt_admitted",
        "insufficient_phrase_votes",
    ]
    assert result["source_indices"].tolist() == [0, 1]
    assert result["scores"].tolist() == prediction["scores"][:2].tolist()
    unchanged, trace = append_prompt_supplements(current, _prompts([], []))
    assert unchanged is current
    assert trace == []
    with pytest.raises(ValueError, match="three aligned"):
        append_prompt_supplements(
            current, dict(prediction, alias_scores=np.zeros((3, 4)))
        )
