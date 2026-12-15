"""Prompt geometry, real decode accounting, and trainable adapter isolation."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from multimodal_ecommerce.dress_joint_refinement import (
    attach_lora,
    construct_prompts,
    decode_train,
    refine,
    segmentation_loss,
    train_lora,
    load_lora,
)


class Transform:
    @staticmethod
    def get_preprocess_shape(h, w, side):
        return int(h * side / max(h, w) + 0.5), int(w * side / max(h, w) + 0.5)

    def apply_boxes_torch(self, boxes, original_size):
        h, w = original_size
        nh, nw = self.get_preprocess_shape(h, w, 1024)
        return boxes * boxes.new_tensor([nw / w, nh / h, nw / w, nh / h])

    def apply_coords_torch(self, coords, original_size):
        h, w = original_size
        nh, nw = self.get_preprocess_shape(h, w, 1024)
        return coords * coords.new_tensor([nw / w, nh / h])


class PromptPredictor:
    def __init__(self):
        self.model = SimpleNamespace(image_encoder=SimpleNamespace(img_size=1024))
        self.transform = Transform()
        self.is_image_set = False
        self.encoded = 0
        self.calls = []

    def set_image(self, image):
        self.is_image_set = True
        self.original_size = image.shape[:2]
        self.input_size = self.transform.get_preprocess_shape(*self.original_size, 1024)
        self.encoded += 1

    def predict(self, **kwargs):
        assert kwargs["hq_token_only"] is True
        assert kwargs["multimask_output"] is False
        assert kwargs["return_logits"] is False
        self.calls.append(kwargs)
        h, w = self.original_size
        result = np.zeros((1, h, w), bool)
        result[0, 1 : h - 1, 1 : w - 1] = True
        return result, np.array([0.7], np.float32), np.ones((1, 256, 256), np.float32)


def test_prompt_points_unexpanded_box_and_padded_logits_are_in_correct_frames():
    predictor = PromptPredictor()
    mask = np.zeros((100, 200), bool)
    mask[20:80, 40:160] = True
    box = np.array([30, 10, 170, 90], np.float32)
    prompts = construct_prompts(mask, box, predictor)
    np.testing.assert_array_equal(prompts["originalbox"], box)
    assert prompts["point_labels"].tolist() == [1, 0]
    for (x, y), label in zip(prompts["point_coords"], prompts["point_labels"]):
        assert bool(mask[int(y), int(x)]) == bool(label)
    assert prompts["mask_input"].shape == (1, 256, 256)
    assert np.isfinite(prompts["mask_input"]).all()
    assert prompts["mask_input"][0, 64, 128] > 0
    # Portrait content uses only the first half of the padded square height.
    np.testing.assert_array_equal(prompts["mask_input"][0, 129:], -30)
    assert prompts["provenance"]["resized_size"] == [512, 1024]
    assert prompts["provenance"]["gt_used"] is False


def test_points_and_gaussian_recipe_are_deterministic_and_empty_abstains():
    p = PromptPredictor()
    m = np.zeros((6, 8), bool)
    m[1:5, 2:6] = True
    a, b = construct_prompts(m, [0, 0, 8, 6], p), construct_prompts(m, [0, 0, 8, 6], p)
    for field in ("point_coords", "point_labels", "mask_input"):
        np.testing.assert_array_equal(a[field], b[field])
    empty = construct_prompts(np.zeros_like(m), [0, 0, 8, 6], p)
    assert empty["point_coords"].shape == (0, 2)
    assert empty["provenance"]["empty"]
    np.testing.assert_array_equal(empty["mask_input"], -30)


def test_refinement_reuses_one_encoder_and_counts_actual_hq_decodes():
    p = PromptPredictor()
    image = np.zeros((6, 8, 3), np.uint8)
    masks = np.zeros((2, 6, 8), bool)
    masks[0, 2:4, 2:6] = True
    output = refine(p, image, masks, np.array([[0, 0, 8, 6]] * 2))
    assert p.encoded == output["receipt"]["image_encoder_calls"] == 1
    assert len(p.calls) == output["receipt"]["mask_decoder_calls"] == 2
    assert set(output) == {"G0", "R1", "R2", "receipt"}
    np.testing.assert_array_equal(output["G0"]["masks"], masks)
    assert output["R1"]["masks"].shape == (2, 6, 8)
    assert not output["R2"]["masks"][1].any()
    np.testing.assert_array_equal(output["R1"]["logits"][0], 1)
    np.testing.assert_allclose(output["R1"]["quality"][0], 0.7)
    assert "not_hq_iou" in output["R1"]["quality_kind"]


def test_empty_batch_and_empty_masks_do_not_encode_or_decode():
    p = PromptPredictor()
    im = np.zeros((6, 8, 3), np.uint8)
    for masks in (np.zeros((0, 6, 8), bool), np.zeros((2, 6, 8), bool)):
        output = refine(p, im, masks, np.zeros((len(masks), 4)) + [0, 0, 8, 6])
        assert output["receipt"]["image_encoder_calls"] == 0
        assert output["receipt"]["mask_decoder_calls"] == 0
    assert p.encoded == 0


def test_borrowed_image_embedding_requires_matching_original_geometry():
    p = PromptPredictor()
    im = np.zeros((6, 8, 3), np.uint8)
    masks = np.ones((1, 6, 8), bool)
    with pytest.raises(ValueError, match="encoded image"):
        refine(p, im, masks, [[0, 0, 8, 6]], set_image=False)
    p.set_image(im)
    result = refine(p, im, masks, [[0, 0, 8, 6]], set_image=False)
    assert result["receipt"]["image_encoder_calls"] == 0
    assert result["receipt"]["mask_decoder_calls"] == 2


@pytest.mark.parametrize("box", [[0, 0, 9, 6], [4, 0, 2, 6], [0, 0, np.nan, 6]])
def test_invalid_boxes_do_not_silently_expand_or_clip(box):
    with pytest.raises(ValueError, match="detector box"):
        construct_prompts(np.ones((6, 8), bool), box, PromptPredictor())


class PromptEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.constant = nn.Parameter(torch.ones(4))

    def forward(self, points, boxes, masks):
        return (
            self.constant[None, None].expand(len(boxes), 1, 4),
            self.constant[None, :, None, None],
        )

    def get_dense_pe(self):
        return self.constant[None, :, None, None]


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(4, 4)
        self.v_proj = nn.Linear(4, 4)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.attention = Attention()

    def forward(
        self,
        image_embeddings,
        image_pe,
        sparse_prompt_embeddings,
        dense_prompt_embeddings,
        multimask_output,
        hq_token_only,
        interm_embeddings,
    ):
        assert multimask_output is False and hq_token_only is True
        x = image_embeddings.mean((2, 3)) + sparse_prompt_embeddings[:, 0]
        a = self.transformer.attention
        value = (a.q_proj(x) + a.v_proj(x)).mean(1)
        return value[:, None, None, None].expand(-1, 1, 2, 2), value[:, None]


class FakeSAM(nn.Module):
    def __init__(self):
        super().__init__()
        self.mask_decoder = Decoder()
        self.prompt_encoder = PromptEncoder()
        self.image_encoder = nn.Linear(4, 4)

    def postprocess_masks(self, logits, input_size, original_size):
        return F.interpolate(
            logits, size=original_size, mode="bilinear", align_corners=False
        )


def training_predictor(model=None):
    torch.manual_seed(777)
    return SimpleNamespace(model=model or FakeSAM(), transform=Transform())


def samples():
    values = []
    for i in range(3):
        target = np.zeros((4, 6), np.float32)
        target[1:3, i : i + 3] = 1
        values.append(
            dict(
                split="train",
                sample_id=str(i),
                encoder_cache=dict(
                    features=torch.ones((1, 4, 2, 2)) * (i + 1),
                    intermediate=(torch.zeros(1),),
                    input_size=(683, 1024),
                    original_size=(4, 6),
                    image_sha256=str(i),
                ),
                boxes=np.array([[0, 0, 6, 4]], np.float32),
                target=target,
            )
        )
    return values


def test_zero_initialized_rank8_preserves_output_and_isolates_gradients():
    p = training_predictor()
    s = samples()[0]
    before = decode_train(p, s["encoder_cache"], s["boxes"]).detach()
    original = {k: v.detach().clone() for k, v in p.model.named_parameters()}
    paths = attach_lora(p.model)
    after = decode_train(p, s["encoder_cache"], s["boxes"])
    assert len(paths) == 2
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    segmentation_loss(after, s["target"]).backward()
    trainable = {n: v for n, v in p.model.named_parameters() if v.requires_grad}
    assert all(n.endswith(("down.weight", "up.weight")) for n in trainable)
    assert all(
        v.grad is not None and torch.isfinite(v.grad).all() for v in trainable.values()
    )
    assert any(v.grad.count_nonzero() for v in trainable.values())
    assert all(v.grad is None for v in p.model.parameters() if not v.requires_grad)
    with pytest.raises(ValueError, match="already attached"):
        attach_lora(p.model)
    assert all(
        torch.equal(v, original[n.replace(".base.", ".")])
        for n, v in p.model.named_parameters()
        if not v.requires_grad
    )


def test_checkpoint_resume_matches_continuous_training_and_rejects_changed_data(
    tmp_path,
):
    base = training_predictor().model
    cfg = dict(epochs=2, micro_batch=1, grad_accum=1, max_updates=99)
    identity = {"protocol": "frozen"}
    p = training_predictor(deepcopy(base))
    whole = train_lora(p, samples(), tmp_path / "whole", cfg, identity)

    class StopAfterOne:
        def __init__(self):
            self.used = 0

        def remaining_seconds(self):
            return 1e6 if self.used == 0 else 0

        def consume(self, seconds, stage):
            self.used += 1

    first = training_predictor(deepcopy(base))
    stopped = train_lora(
        first, samples(), tmp_path / "resume", cfg, identity, budget=StopAfterOne()
    )
    assert stopped["status"] == "budget_exhausted" and stopped["updates"] == 1
    resumed = training_predictor(deepcopy(base))
    completed = train_lora(
        resumed, samples(), tmp_path / "resume", cfg, identity, resume=True
    )
    assert completed["updates"] == whole["updates"] == 6
    assert completed["epochs_completed"] == 2
    loaded = training_predictor(deepcopy(base))
    receipt = load_lora(loaded.model, tmp_path / "resume")
    assert receipt["frozen_backbone_verified"] and receipt["rank"] == 8
    for name, value in loaded.model.named_parameters():
        torch.testing.assert_close(
            value, dict(resumed.model.named_parameters())[name], rtol=0, atol=0
        )
    for name, value in resumed.model.named_parameters():
        torch.testing.assert_close(
            value, dict(p.model.named_parameters())[name], rtol=0, atol=0
        )
    changed = samples()
    changed[0]["target"][:] = 1
    with pytest.raises(ValueError, match="protocol/config/data/weights changed"):
        train_lora(
            training_predictor(deepcopy(base)),
            changed,
            tmp_path / "resume",
            cfg,
            identity,
            resume=True,
        )


def test_training_rejects_non_train_and_preserves_backbone(tmp_path):
    p = training_predictor()
    original = {n: v.detach().clone() for n, v in p.model.named_parameters()}
    values = samples()
    bad = dict(values[0], split="validation")
    with pytest.raises(ValueError, match="official train"):
        train_lora(p, [bad], tmp_path / "bad", identity={"protocol": "x"})
    result = train_lora(p, values, tmp_path / "good", dict(epochs=1), {"protocol": "x"})
    assert result["backbone_unchanged"] is True and result["status"] == "complete"
    for name, value in p.model.named_parameters():
        if not value.requires_grad:
            torch.testing.assert_close(
                value, original[name.replace(".base.", ".")], rtol=0, atol=0
            )


def test_loading_adapter_refuses_a_different_frozen_native_backbone(tmp_path):
    predictor = training_predictor()
    result = train_lora(
        predictor,
        samples(),
        tmp_path / "saved",
        dict(epochs=1),
        {"protocol": "original"},
    )
    other = training_predictor()
    with torch.no_grad():
        other.model.image_encoder.weight.add_(0.01)
    with pytest.raises(ValueError, match="different frozen HQ backbone"):
        load_lora(other.model, result["last_checkpoint"])


@pytest.mark.parametrize("config", [dict(epochs=1), dict(epochs=5, max_updates=1)])
def test_completed_resume_preserves_checkpoint_receipt_and_has_no_update(
    tmp_path, monkeypatch, config
):
    import hashlib

    output = tmp_path / "complete"
    base = training_predictor().model
    original = training_predictor(deepcopy(base))
    result = train_lora(original, samples(), output, config, {"protocol": "stable"})
    files = [output / "last.pt", output / "training.json"]
    before = {
        p: (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
        for p in files
    }

    def forbidden_update(*args, **kwargs):
        raise AssertionError("A completed resume must not update any parameter")

    monkeypatch.setattr(torch.optim.AdamW, "step", forbidden_update)
    resumed = training_predictor(deepcopy(base))
    replay = train_lora(
        resumed, samples(), output, config, {"protocol": "stable"}, resume=True
    )
    assert replay == result
    assert before == {
        p: (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
        for p in files
    }
    for name, value in resumed.model.named_parameters():
        torch.testing.assert_close(
            value, dict(original.model.named_parameters())[name], rtol=0, atol=0
        )
