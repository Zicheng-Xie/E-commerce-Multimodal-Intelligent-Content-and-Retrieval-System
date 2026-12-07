import numpy as np
import pytest

from multimodal_ecommerce.dress_conditional_lora_evaluation import (
    conditional_lora_row,
    evaluate_conditional_lora,
)


def _case(group):
    height = width = 12
    dress = np.zeros((height, width), bool)
    dress[:, :6] = True
    short = dress.copy()
    short[5:] = False
    upper = np.zeros_like(dress)
    upper[:6, 8:] = True
    extra = np.zeros_like(dress)
    extra[7:, 8:] = True
    prior, adapted = (short, dress) if group == "edge" else (dress, short)
    native = dict(
        labels=np.array([1, 3, 3]), masks=np.stack([upper, prior, extra]),
        boxes=np.tile(np.asarray([0, 0, width, height], np.float32), (3, 1)),
        scores=np.asarray([.8, .5, .9], np.float32),
    )
    full = dict(native, masks=np.stack([upper, adapted, extra]))
    gt = (np.array([1, 3]), np.stack([upper, dress]), native["boxes"][:2])
    case = dict(group=group, instance=1, target=1, lower_start=4, tolerance_px=0)
    return case, native, full, gt


def test_conditioned_audit_uses_full_image_ap75_and_reports_roi_ap75_separately():
    edge, native, full, gt = _case("edge")
    hard = conditional_lora_row("a", edge, native, full, full, gt,
                                selected_indices=[1], timings={"full": .2})
    ordinary, native, full, gt = _case("ordinary")
    control = conditional_lora_row("b", ordinary, native, full, native, gt,
                                   selected_indices=[], timings={"full": .4})
    result = evaluate_conditional_lora([control, hard])
    assert not result["full_gate"]["passed"]
    assert result["conditional_gate"]["passed"]
    assert result["groups"]["edge"]["conditional"]["pilot_roi_ap75"] == 1
    assert result["groups"]["edge"]["conditional"]["image_dress_ap75"] == .5
    assert result["groups"]["edge"]["trigger"]["full_potential_improved_and_triggered"] == 1
    assert result["groups"]["ordinary"]["trigger"]["triggered_rois"] == 0
    assert result["oracle"]["gt_assisted"]
    assert result["oracle"]["edge_gain_pp"] == result["conditional_gate"]["delta_pp"]["edge"]["hem_boundary_f1"]
    assert result["latency"]["full"]["mean_seconds"] == pytest.approx(.3)
    assert result["latency"]["conditional"]["measured_images"] == 0


def test_untriggered_or_protected_masks_cannot_change():
    case, native, full, gt = _case("ordinary")
    with pytest.raises(ValueError, match="protected or untriggered"):
        conditional_lora_row("a", case, native, full, full, gt, selected_indices=[])
    with pytest.raises(ValueError, match="only refine dress masks"):
        conditional_lora_row("a", case, native, full, native, gt, selected_indices=[0])


def test_oracle_check_requires_conditioned_pixels_from_the_measured_pair():
    case, native, full, gt = _case("edge")
    fabricated = dict(full, masks=full["masks"].copy())
    fabricated["masks"][1, 1, 1] = False
    with pytest.raises(ValueError, match="same full-LoRA mask"):
        conditional_lora_row("a", case, native, full, fabricated, gt, selected_indices=[1])
