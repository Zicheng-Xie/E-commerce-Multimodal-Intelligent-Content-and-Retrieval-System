"""Native image-only semantics, resumable calls and balanced teacher selection."""

from pathlib import Path

import numpy as np
from PIL import Image
import pytest

import module3_semantic_teacher_v3 as pilot
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.semantic_tier_teacher import (
    MEMORY_LIMIT_BYTES,
    OPTIONS,
    Teacher,
    TeacherError,
    combine_answers,
    parse_response,
    region_images,
)

MODEL = "qwen3.5:9b-q8_0"


def answer(kind="one_piece_dress", complete="yes"):
    return dict(
        garment_type=kind,
        waist_connection="continuous",
        region_complete=complete,
        evidence_cn="目标腰部与裙身的衣料连续。",
    )


def response(value=None):
    import json

    return dict(
        model=MODEL,
        done=True,
        done_reason="stop",
        prompt_eval_count=100,
        eval_count=75,
        message=dict(content=json.dumps(value or answer())),
    )


class FakeClient:
    def __init__(self, responses=None, size=1024):
        self.responses = list(responses or [response(), response()])
        self.calls = []
        self.closed = False
        self.size = size

    def _request(self, endpoint, payload=None):
        self.calls.append((endpoint, payload))
        if endpoint == "/api/tags":
            return dict(models=[dict(name=MODEL, digest="frozen-model")])
        if endpoint == "/api/show":
            return dict(capabilities=["vision"], details={"quantization_level": "Q8_0"})
        if endpoint == "/api/ps":
            return dict(models=[dict(name=MODEL, size=self.size, size_vram=0)])
        if endpoint == "/api/generate":
            return dict(done=True)
        assert endpoint == "/api/chat"
        return self.responses.pop(0)

    def close(self):
        self.closed = True


def inputs(tmp_path):
    image = tmp_path / "image.png"
    Image.new("RGB", (100, 120), "white").save(image)
    mask = np.zeros((120, 100), dtype=bool)
    mask[15:110, 20:75] = True
    return image, mask, np.array([22, 20, 70, 55], dtype=np.float32)


def test_mask_bounds_extend_context_beyond_tight_box_without_gt(tmp_path):
    image, mask, box = inputs(tmp_path)
    pictures, provenance = region_images(image, mask, box)
    assert len(pictures) == 2 and all(data.startswith(b"\x89PNG") for data in pictures)
    assert provenance["crop"][3] >= 110
    assert provenance["crop"][0] <= 20
    assert provenance["mask_shape"] == [120, 100]
    assert "gt" not in provenance


@pytest.mark.parametrize(
    "left,right,label",
    [
        ("one_piece_dress", "one_piece_dress", "dress"),
        ("upper_garment", "upper_garment", "non_dress"),
        ("lower_garment", "lower_garment", "non_dress"),
        ("separates_outfit", "separates_outfit", "non_dress"),
        ("upper_garment", "lower_garment", "uncertain"),
        ("uncertain", "uncertain", "uncertain"),
    ],
)
def test_two_orders_require_exact_semantic_agreement(left, right, label):
    assert combine_answers([answer(left), answer(right)]) == label


def test_partial_dress_keeps_semantic_identity():
    assert (
        combine_answers([answer(complete="no"), answer(complete="uncertain")])
        == "dress"
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("model", "other-model"),
        ("done", False),
        ("done_reason", "length"),
        ("prompt_eval_count", OPTIONS["num_ctx"]),
        ("eval_count", OPTIONS["num_predict"]),
    ],
)
def test_native_completion_and_context_failures_are_engineering_errors(field, value):
    raw = response()
    raw[field] = value
    with pytest.raises(TeacherError):
        parse_response(raw, MODEL)


def test_duplicate_json_fields_rejected():
    raw = response()
    raw["message"][
        "content"
    ] = '{"garment_type":"upper_garment","garment_type":"one_piece_dress"}'
    with pytest.raises(TeacherError, match="unique-key"):
        parse_response(raw, MODEL)


def test_teacher_resumes_completed_prompts_and_binds_payload(tmp_path):
    image, mask, box = inputs(tmp_path)
    client = FakeClient()
    teacher = Teacher(MODEL, tmp_path / "cache", client=client)
    result = teacher.judge(image, mask, box)
    assert result["label"] == "dress" and result["inference_gt_used"] is False
    assert len([p for endpoint, p in client.calls if endpoint == "/api/chat"]) == 2
    for endpoint, payload in client.calls:
        if endpoint == "/api/chat":
            assert len(payload["messages"][0]["images"]) == 2
            assert payload["think"] is False and payload["options"] == OPTIONS
    again = teacher.judge(image, mask, box)
    assert again == result
    assert again["label"] == result["label"]
    assert len([p for endpoint, p in client.calls if endpoint == "/api/chat"]) == 2
    path = Path(result["prompts"][0]["receipt_path"])
    value = read(path)
    value["raw"]["message"]["content"] = "{}"
    atomic_json(path, value)
    with pytest.raises(TeacherError, match="payload changed"):
        teacher.judge(image, mask, box)
    teacher.close()
    assert client.calls[-1] == ("/api/generate", {"model": MODEL, "keep_alive": 0})
    assert client.closed


def test_completed_first_prompt_survives_second_prompt_failure(tmp_path):
    image, mask, box = inputs(tmp_path)
    broken = response()
    broken["done_reason"] = "length"
    first = FakeClient([response(), broken])
    teacher = Teacher(MODEL, tmp_path / "cache", client=first)
    with pytest.raises(TeacherError):
        teacher.judge(image, mask, box)
    teacher.close()
    second = FakeClient([response()])
    retry = Teacher(MODEL, tmp_path / "cache", client=second)
    assert retry.judge(image, mask, box)["label"] == "dress"
    assert len([p for endpoint, p in second.calls if endpoint == "/api/chat"]) == 1
    retry.close()


def test_memory_budget_does_not_unload_unrelated_models(tmp_path):
    image, mask, box = inputs(tmp_path)
    client = FakeClient(size=MEMORY_LIMIT_BYTES + 1)
    teacher = Teacher(MODEL, tmp_path / "cache", client=client)
    with pytest.raises(TeacherError, match="33.6"):
        teacher.judge(image, mask, box)
    teacher.close()
    assert [
        p["model"] for endpoint, p in client.calls if endpoint == "/api/generate"
    ] == [MODEL]


def test_uncertainty_stays_in_full_accuracy_denominator():
    memory = dict(
        model_resident_bytes=100, ollama_process_rss_bytes=None, resident_observed=True
    )
    rows = [
        dict(
            gt_label=3,
            result=dict(label="dress", seconds=1, prompts=[dict(memory=memory)]),
        ),
        dict(
            gt_label=3,
            result=dict(label="uncertain", seconds=1, prompts=[dict(memory=memory)]),
        ),
        dict(
            gt_label=1,
            result=dict(label="non_dress", seconds=1, prompts=[dict(memory=memory)]),
        ),
        dict(
            gt_label=2,
            result=dict(label="dress", seconds=1, prompts=[dict(memory=memory)]),
        ),
    ]
    value = pilot.statistics(rows, MODEL)
    assert value["balanced_accuracy"] == 0.5
    assert value["counts"]["uncertain"] == 1 and value["counts"]["explicit_wrong"] == 1


def test_pilot_rejects_test_source_before_api(tmp_path):
    path = tmp_path / "pilot.jsonl"
    path.write_text('{"image_id":"test/000001"}\n')
    with pytest.raises(ValueError, match="training regions"):
        pilot.validate_jobs(path)
