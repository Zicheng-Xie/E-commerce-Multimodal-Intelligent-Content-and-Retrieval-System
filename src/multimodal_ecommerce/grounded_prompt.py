"""Bounded prompt-only study; the historical predictor remains unchanged."""

from pathlib import Path
import hashlib
import numpy as np

from multimodal_ecommerce.grounded_segmentation import (
    GroundedPredictor, clean_detections,
)


def prompt_spec(aliases):
    if not aliases:
        raise ValueError("Empty prompt")
    seen, spans, parts, cursor = set(), [], [], 0
    for phrase, category in aliases:
        if (not isinstance(phrase, str) or not phrase.strip()
                or phrase != phrase.strip().lower() or "." in phrase
                or phrase in seen or type(category) is not int or category not in (1, 2, 3)):
            raise ValueError("Invalid phrase or top-level mapping")
        seen.add(phrase)
        spans.append((cursor, cursor + len(phrase)))
        parts.append(phrase)
        cursor += len(phrase) + 2
    return ". ".join(parts) + ".", spans


def phrase_slots(tokenizer, aliases, max_tokens):
    prompt, spans = prompt_spec(aliases)
    encoded = tokenizer(prompt, return_offsets_mapping=True, truncation=False)
    if len(encoded["input_ids"]) > max_tokens:
        raise ValueError("Prompt exceeds model text limit; truncation forbidden")
    slots = []
    for begin, end in spans:
        ids = [i for i, (a, b) in enumerate(encoded["offset_mapping"])
               if b > a and a >= begin and b <= end and a < end and b > begin]
        covered = {j for i in ids for j in range(*encoded["offset_mapping"][i])}
        if not ids or any(j not in covered for j in range(begin, end) if not prompt[j].isspace()):
            raise ValueError("Missing or incomplete phrase token span")
        slots.append(ids)
    return prompt, slots, encoded["input_ids"]


def phrase_scores(logits, slots, aliases):
    import torch

    if len(slots) != len(aliases) or not slots or any(not x for x in slots):
        raise ValueError("Invalid phrase slots")
    if max(max(x) for x in slots) >= logits.shape[-1]:
        raise ValueError("Model truncated phrase tokens")
    probs = logits.sigmoid()
    all_scores = torch.stack([probs[:, ids].max(-1).values for ids in slots], dim=-1)
    scores, index = all_scores.max(-1)
    labels = torch.tensor([c for _, c in aliases], device=logits.device)[index]
    return scores, labels, index, all_scores


class PromptGroundedPredictor(GroundedPredictor):
    """Only text and span lookup differ; inherited predict accepts image_path only."""

    def __init__(self, config, aliases):
        prompt_spec(aliases)
        super().__init__(config)
        self.aliases = tuple((s, int(c)) for s, c in aliases)
        self.prompt, self.prompt_slots, self.prompt_ids = phrase_slots(
            self.processor.tokenizer, self.aliases, self.dino.config.max_text_len
        )

    def detect(self, image):
        import time
        import torch

        begin = time.perf_counter()
        inputs = self.processor(images=image, text=self.prompt, return_tensors="pt")
        if inputs["input_ids"][0].tolist() != self.prompt_ids:
            raise ValueError("Processor changed or truncated the frozen prompt")
        with torch.inference_mode():
            out = self.dino(**inputs)
        scores, labels, alias, all_scores = phrase_scores(
            out.logits[0], self.prompt_slots, self.aliases
        )
        b = out.pred_boxes[0]
        center, half = b[:, :2], b[:, 2:] / 2
        b = torch.cat([center-half, center+half], -1) * b.new_tensor(
            [image.width, image.height, image.width, image.height])
        boxes, confidence, classes, keep = clean_detections(
            b.detach().numpy(), scores.detach().numpy(), labels.detach().numpy(),
            image.width, image.height, self.config["box_threshold"],
            self.config["nms_threshold"], self.config["max_detections"],
        )
        return dict(boxes=boxes, scores=confidence.astype(np.float32), labels=classes,
                    alias_indices=alias.detach().numpy()[keep],
                    alias_scores=all_scores.detach().numpy()[keep],
                    detection_seconds=time.perf_counter()-begin)


def select_confirmation(rows, excluded, count=1000, namespace="module3-grounded-prompt-v1:"):
    import heapq

    chosen = heapq.nsmallest(count, (
        (hashlib.sha256((namespace+r["image_id"]).encode()).hexdigest(), r["image_id"], r)
        for r in rows if r["split"] == "validation" and r.get("eligible", True)
        and r["image_id"] not in excluded
    ))
    result = [r for _, _, r in chosen]
    if len(result) != count or len({r["image_id"] for r in result}) != count:
        raise ValueError("Insufficient or duplicate confirmation images")
    if {1 if o["category_id"] <= 6 else 2 if o["category_id"] <= 9 else 3
            for r in result for o in r["objects"]} != {1, 2, 3}:
        raise ValueError("Confirmation sample lacks a top class; do not replace images")
    return result


def candidate_gate(baseline, candidate, rules):
    values = [candidate["mask_map"], candidate["mask_ap50"],
              baseline["mask_map"], baseline["mask_ap50"]]
    reasons = []
    if not np.isfinite(values).all():
        raise ValueError("Invalid selection metrics")
    ap_gain = candidate["mask_map"] - baseline["mask_map"]
    ap50_gain = candidate["mask_ap50"] - baseline["mask_ap50"]
    # Compare against the baseline plus the fixed margin (avoids subtractive
    # roundoff at exact decimal boundaries; no rounding or selection tolerance).
    if candidate["mask_map"] < baseline["mask_map"] + rules["minimum_ap_gain"]:
        reasons.append("insufficient_ap_gain")
    if candidate["mask_ap50"] < baseline["mask_ap50"] + rules["minimum_ap50_gain"]:
        reasons.append("ap50_declined")
    changes = {}
    for category in ("1", "2", "3"):
        changes[category] = {}
        for metric in ("ap", "ap50"):
            b, c = baseline["per_class"][category][metric], candidate["per_class"][category][metric]
            if not np.isfinite([b, c]).all():
                raise ValueError("Invalid class metrics")
            changes[category][metric] = c-b
            if c < b-rules["maximum_class_drop"]:
                reasons.append(f"class_{category}_{metric}_drop")
    return dict(passed=not reasons, reasons=reasons, ap_gain=ap_gain,
                ap50_gain=ap50_gain, class_changes=changes)


def select_winner(baseline, candidates, rules):
    gates = {k: candidate_gate(baseline, v, rules) for k, v in candidates.items()}
    passed = [k for k in candidates if gates[k]["passed"]]
    winner = min(passed, key=lambda k: (-candidates[k]["mask_map"],
                 -candidates[k]["mask_ap50"], k)) if passed else None
    return dict(winner=winner, gates=gates)


def assert_parity(observed, reference):
    for name in ("labels", "alias_indices", "masks", "leaf_category_ids"):
        if not np.array_equal(observed[name], reference[name]):
            raise ValueError("B0 parity failed: " + name)
    errors = {}
    for name in ("boxes", "scores", "alias_scores", "sam_quality"):
        a, b = observed[name], reference[name]
        if a.shape != b.shape or not np.allclose(a, b, rtol=0, atol=1e-6):
            raise ValueError("B0 parity failed: " + name)
        errors[name] = float(np.max(np.abs(a-b))) if a.size else 0.0
    return errors
