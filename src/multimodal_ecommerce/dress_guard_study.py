"""Protected dress corrections across the frozen development and regression sets."""

from collections import Counter
from pathlib import Path
import time

import numpy as np
from PIL import Image

from multimodal_ecommerce.dress_class_study import heads
from multimodal_ecommerce.dress_guard_model import CONTAINMENT, containment, train_guard, whole_features
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_protected_dual_runtime import _DualInference
from multimodal_ecommerce.dress_protected_dual_study import (
    DualStudy, WINNER, _load_view, combine_dual, load_dual_heads,
)
from multimodal_ecommerce.dress_protected_output import append_dress_supplements, assert_protected_output
from multimodal_ecommerce.dress_protected_study import (
    CANONICAL, candidates_from_prediction, compact_with_delta, encode_indices,
    local_candidate_indices, summarize_records,
)
from multimodal_ecommerce.dress_visual_verifier import Verifier
from multimodal_ecommerce.grounded_segmentation import digest, gt_arrays, mapped_row, verify_input
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file


PROMPTS = ("dress", "one-piece dress", "long one-piece dress")


class GuardStudy(DualStudy):
    def __init__(self, output, config_file):
        params = read(config_file)
        self.reference = DualStudy(params["dual_root"], params["dual_config"])
        super().__init__(self.reference.root, self.reference.config_path)
        self.root, self.config_path, self.params = Path(output), Path(config_file), params

    def freeze(self):
        identity = self.reference.freeze()
        folder = Path(__file__).parent
        sources = [
            self.config_path, Path("scripts/module3_dress_guard.py"),
            *(folder / f"{name}.py" for name in (
                "dress_guard_model", "dress_guard_study", "dress_guard_decision", "dress_guard_fresh",
                "dress_guard_prompt", "dress_guard_edges",
            )),
        ]
        protocol = {
            "identity_parent": identity,
            "inputs": {str(path): sha256_file(path) for path in sources if path.is_file()},
            "manifests": {name: sha256_file(path) for name, path in self.manifests.items()},
            "gate": "protected_exact_and_all_dress_at_least_paired_dual",
            "inference_uses_gt": False,
        }
        path = self.root / "protocol.json"
        if path.exists() and read(path) != protocol:
            raise ValueError("Guard protocol changed after development selection")
        if not path.exists():
            self.root.mkdir(parents=True, exist_ok=True)
            atomic_json(path, protocol)
        return digest(protocol)


def filter_local(base, dual, raw, ids, visual, verifier=None):
    n = len(base["labels"])
    universe = dual["masks"][:n][base["labels"] == 3]
    selected = [j for j in range(n, len(dual["labels"]))
                if containment(dual["masks"][j], universe) < CONTAINMENT]
    if verifier is not None and selected:
        indices = dual["linked_baseline_indices"][selected]
        lookup = {i: j for j, i in enumerate(ids)}
        features = whole_features(raw, indices, base, visual[[lookup[i] for i in indices]])
        selected = np.asarray(selected)[verifier.accept(features)].tolist()
    keep = np.r_[np.arange(n, dtype=int), np.asarray(selected, dtype=int)]
    return {key: value[keep] for key, value in dual.items()}


def append_prompt(base, local, predicted, visual, model, prompt, cfg):
    available = cfg["max_supplements"] - (len(local["labels"]) - len(base["labels"]))
    if available <= 0 or predicted is None or not len(predicted["labels"]):
        return local
    ids = np.arange(len(predicted["labels"]))
    if model is not None:
        features = whole_features(predicted, ids, base, visual, links=[-1] * len(ids))
        ids = ids[model.accept(features)]
    existing = local["masks"][local["labels"] == 3]
    keep = [int(j) for j in ids if containment(predicted["masks"][j], existing) < CONTAINMENT]
    if not keep:
        return local
    additions = candidates_from_prediction(predicted, keep)
    extra = append_dress_supplements(local, additions, source=prompt,
                                    max_supplements=available,
                                    dress_mask_iou_threshold=cfg["dress_dedup_iou"])
    # Preserve link and source metadata of v4 and the accepted local candidates.
    n = len(local["labels"])
    for key in extra.keys() - set(CANONICAL):
        if key in local:
            extra[key] = np.concatenate((local[key], extra[key][n:]))
    return extra


def compact_guard(image_id, base, output, gt):
    """Use new dress geometry for AP and unchanged v4 geometry for recovery attribution."""
    n = len(base["labels"])
    compact, _ = compact_with_delta(image_id, base, output, gt, only_append=False)
    ranking_view = dict(output, masks=np.concatenate((base["masks"], output["masks"][n:])))
    _, additions = compact_with_delta(image_id, base, ranking_view, gt)
    return compact, additions


def _load_development(study):
    protocol = read(study.reference.root / "protocol.json")
    models = load_dual_heads(study.reference)
    refs = [Path(study.config[k]) for k in ("fusion_study", "fg_study")]
    model_ids = [m["protocol"] for m in protocol["models"]]
    fixed, dress = heads(study.upstream)
    for row in study.rows["development"]:
        verify_input(row)
        raw, geometry = study.prior_raw("development", "v4", row)
        base = study.score(raw, geometry, fixed, dress)
        ids = local_candidate_indices(raw)
        visual, fg = None, None
        if len(ids):
            fused, fg = [_load_view(root, identity, row, ids) for root, identity in zip(refs, model_ids)]
            if not np.array_equal(fused[:, :36], geometry[ids]):
                raise ValueError("Cached features do not match the raw candidate")
            visual = fused[:, 36:]
        dual = combine_dual(base, raw, geometry, ids, visual, fg, *models, dress, study.config)
        yield row, base, dual, raw, ids, visual


def _judge(study, arms, additions, recipes):
    from multimodal_ecommerce.dress_guard_decision import guard_gate, ranked_candidates

    metrics = {name: evaluate_curves(rows, "mask_ious") for name, rows in arms.items()}
    old = read(study.reference.root / "evaluation/development/metrics.json")
    for actual, recorded in (("v4", "v4"), ("dual", WINNER)):
        if metrics[actual]["per_class"] != old[recorded]["per_class"]:
            raise ValueError("Frozen development reference metrics changed: " + actual)
    summaries = {name: summarize_records(additions[name]) for name in arms}
    gates = {
        name: guard_gate(metrics["v4"], metrics["dual"], metrics[name], summaries[name], arrays_exact=True)
        for name in recipes
    }
    return metrics, summaries, gates, ranked_candidates(gates)


def _recipe(*, contain=True, whole=False, prompt=None, edge=False):
    return dict(contain=contain, whole=whole, prompt=prompt, edge=edge)


def _eligible_prompt(predictions, receipt, phrase):
    if phrase not in predictions:
        return None
    ids = receipt["arms"][phrase]["eligible_indices"]
    return candidates_from_prediction(predictions[phrase], ids)


def _new_target_keys(records):
    return {(r["image_id"], r["target"]) for r in records
            if r["outcome"] == "recovered_new_mask"}


def develop(study, *, local_only=False):
    """Evaluate the reserved 500-image development set and seal one eligible recipe."""
    from multimodal_ecommerce.dress_guard_decision import ranked_candidates

    model, training = train_guard(study, study.root)
    calibrated = model.threshold is not None
    recipes = {"containment": _recipe()}
    if calibrated:
        recipes["whole"] = _recipe(whole=True)
    arms = {name: [] for name in ("v4", "dual", *recipes)}
    additions = {name: [] for name in arms}
    audit = Counter()
    for row, base, dual, raw, ids, visual in _load_development(study):
        gt = gt_arrays(mapped_row(row))
        variants = dict(v4=base, dual=dual,
                        containment=filter_local(base, dual, raw, ids, visual))
        if calibrated:
            variants["whole"] = filter_local(base, dual, raw, ids, visual, model)
        edits = {}
        for name, result in variants.items():
            compact, records = compact_guard(row["image_id"], base, result, gt)
            arms[name].append(compact)
            additions[name].extend(records)
            edits[name] = records
        retained = {r["linked_baseline_instance"] for r in edits["containment"]}
        audit.update(r["outcome"] for r in edits["dual"] if r["linked_baseline_instance"] not in retained)
    metrics, summaries, gates, ranked = _judge(study, arms, additions, recipes)
    local_name = ranked[0] if ranked else "containment"
    local_recipe = recipes[local_name].copy()
    output = study.root / ("local_development" if local_only else "evaluation/development")
    output.mkdir(parents=True, exist_ok=True)

    if not local_only:
        from multimodal_ecommerce.dress_guard_prompt import load_prompt_record
        from multimodal_ecommerce.dress_visual_verifier import FrozenCropEncoder

        edge_root = Path(study.params["edge_root"])
        edge = read(edge_root / "result.json")
        prompt_root = Path(study.params["prompt_root"])
        prompt_protocol = read(prompt_root / "protocol.json")
        execution = read(prompt_root / "execution.json")
        if (execution["images"] != len(study.rows["development"])
                or execution["identity"] != prompt_protocol["identity"]
                or prompt_protocol["upstream_identity"] != study.upstream_id):
            raise ValueError("The isolated prompt run is incomplete or uses different images")
        prompt_names = {phrase: f"prompt_{phrase.replace('-', '_').replace(' ', '_')}" for phrase in PROMPTS}
        recipes.update({name: dict(local_recipe, prompt=phrase) for phrase, name in prompt_names.items()})
        if edge["status"] == "pilot_passed":
            recipes.update(dual_edge=_recipe(contain=False, edge=True),
                           local_edge=dict(local_recipe, edge=True))
            recipes.update({f"{name}_edge": dict(recipes[name], edge=True) for name in prompt_names.values()})
        further = [name for name in recipes if name not in arms]
        arms.update({name: [] for name in further})
        additions.update({name: [] for name in further})
        raw_prompt_records = {phrase: [] for phrase in PROMPTS}
        encoder = None
        if calibrated:
            encoder = FrozenCropEncoder(study.config["visual_checkpoint"])
        refiner, predictor = None, None
        if edge["status"] == "pilot_passed":
            from multimodal_ecommerce.dress_class_inference import DressPromptPredictor
            from multimodal_ecommerce.dress_guard_edges import load_refiner

            predictor = DressPromptPredictor(study.base_config, "dress").engine.sam_predictor
            refiner = load_refiner(edge_root, predictor)
        prompt_calls, lora_calls = Counter(), Counter()
        for number, (row, base, dual, raw, ids, visual) in enumerate(_load_development(study), 1):
            gt = gt_arrays(mapped_row(row))
            local = filter_local(base, dual, raw, ids, visual, model if local_recipe["whole"] else None)
            predictions, receipt = load_prompt_record(prompt_root, row, prompt_protocol["identity"])
            prompt_calls.update(receipt["calls"])
            variants = {}
            for phrase, name in prompt_names.items():
                pred = _eligible_prompt(predictions, receipt, phrase)
                zero_shot = append_prompt(base, local, pred, None, None, phrase, study.config)
                _, zs_records = compact_guard(row["image_id"], base, zero_shot, gt)
                raw_prompt_records[phrase].extend(zs_records[len(local["labels"])-len(base["labels"]):])
                embeddings = None
                if encoder is not None and pred is not None and len(pred["labels"]):
                    with Image.open(row["image_path"]) as im:
                        embeddings = encode_indices(encoder, im, pred, np.arange(len(pred["labels"])))
                variants[name] = (append_prompt(base, local, pred, embeddings, model, phrase, study.config)
                                  if calibrated else zero_shot)
            if refiner is not None:
                from multimodal_ecommerce.dress_guard_edges import encode_image

                originals = [dual, local, *variants.values()]
                cache = encode_image(predictor, row) if any(np.any(v["labels"] == 3) for v in originals) else None
                lora_calls["encoder_images"] += int(cache is not None)

                def refine(value):
                    if cache is None or not np.any(value["labels"] == 3):
                        return value
                    lora_calls["refined_dresses"] += int(np.count_nonzero(value["labels"] == 3))
                    return refiner(cache, value)

                variants["dual_edge"] = refine(dual)
                variants["local_edge"] = (variants["dual_edge"] if len(local["labels"]) == len(dual["labels"])
                                          else refine(local))
                for name in prompt_names.values():
                    value = variants[name]
                    variants[f"{name}_edge"] = (variants["local_edge"] if len(value["labels"]) == len(local["labels"])
                                                else refine(value))
            for name, result in variants.items():
                compact, records = compact_guard(row["image_id"], base, result, gt)
                arms[name].append(compact)
                additions[name].extend(records)
            if number % 50 == 0:
                print("DEVELOPMENT_GUARD_BRANCHES", number, 500, flush=True)
        metrics, summaries, gates, _ = _judge(study, arms, additions, recipes)
        previous = _new_target_keys(additions[local_name])
        for phrase, name in prompt_names.items():
            count = len(_new_target_keys(additions[name]) - previous)
            gates[name]["checks"]["distinct_whole_prompt"] = count >= 1
            gates[name]["passed"] &= count >= 1
            gates[name]["distinct_whole_prompt_recovered"] = count
            if (edge_name := f"{name}_edge") in gates:
                gates[edge_name]["checks"]["prompt_passed_without_lora"] = gates[name]["passed"]
                gates[edge_name]["passed"] &= gates[name]["passed"]
        ranked = ranked_candidates(gates)
        atomic_json(output / "branches.json", dict(
            prompt_calls=dict(prompt_calls), prompt_without_whole={p: summarize_records(r) for p, r in raw_prompt_records.items()},
            whole_calibrated=calibrated, edge_status=edge["status"], local_control=local_name,
            lora_calls=dict(lora_calls)))
    contents = dict(metrics=metrics, summary=summaries, gates=gates, additions=additions,
                    containment_removed=dict(audit))
    evidence = {}
    for filename, value in contents.items():
        path = output / f"{filename}.json"
        atomic_json(path, value)
        evidence[str(path)] = sha256_file(path)
    if local_only:
        return dict(local=ranked, whole_calibration=training["operating_point"])
    for name in ("branches.json",):
        path = output / name
        evidence[str(path)] = sha256_file(path)
    for name in ("training.json", "whole_verifier.npz"):
        path = study.root / name
        evidence[str(path)] = sha256_file(path)
    for path in (edge_root / "result.json", prompt_root / "protocol.json", prompt_root / "execution.json"):
        evidence[str(path)] = sha256_file(path)
    winner = ranked[0] if ranked else None
    if winner and recipes[winner]["edge"]:
        dependency = Path(study.params["edge_root"])
        for target in (dependency / "decoder_lora_rank4.pt",):
            evidence[str(target)] = sha256_file(target)
    decision = dict(identity=study.freeze(), winner=winner, selected=recipes.get(winner),
                    evidence=evidence, ranked_variants=ranked, confirmation_used=False, test_used=False)
    atomic_json(study.root / "decision.json", decision)
    return decision


def fresh_prompt(inference, image_path, base, local):
    phrase = inference.recipe["prompt"]
    predictions, receipt = inference.probe.predict(image_path, base, phrases=(phrase,))
    proposed = _eligible_prompt(predictions, receipt, phrase)
    embeddings = None
    if inference.whole is not None and proposed is not None and len(proposed["labels"]):
        with Image.open(image_path) as image:
            embeddings = encode_indices(inference.encoders["openclip"], image, proposed,
                                        np.arange(len(proposed["labels"])))
    return append_prompt(base, local, proposed, embeddings, inference.whole, phrase, inference.guard.config), receipt


class GuardFreshInference(_DualInference):
    """Fresh image-only rerun sharing v4 and dual model calls across the final pair."""

    def __init__(self, study, selection):
        self.recipe = selection["selected"]
        super().__init__(study.reference, {"visual_batch_size": 16, "variant": {"kind": "local"}})
        self.guard = study
        self.collect = self.combine
        self.combine = self._capture
        self.whole = None
        if self.recipe["whole"] or self.recipe["prompt"]:
            verifier = Verifier.load(study.root / "whole_verifier.npz")
            if verifier.threshold is not None:
                self.whole = verifier
            elif self.recipe["whole"]:
                raise ValueError("The chosen verifier is not calibrated")
        self.probe = None
        if self.recipe["prompt"]:
            from multimodal_ecommerce.dress_guard_prompt import IsolatedDressProbe

            self.probe = IsolatedDressProbe(study.base_config, predictor=self.predictor, calls=self.calls)
        self.refine = None
        if self.recipe["edge"]:
            from multimodal_ecommerce.dress_guard_edges import load_refiner

            self.refine = load_refiner(Path(study.params["edge_root"]), self.predictor.engine.sam_predictor)

    def _capture(self, base, raw, geometry, ids, openclip, fg, *args):
        self.inputs = (raw, ids, openclip)
        return self.collect(base, raw, geometry, ids, openclip, fg, *args)

    def __call__(self, image_path):
        start = time.perf_counter()
        base, dual, record = super().__call__(image_path)
        raw, ids, visual = self.inputs
        self.inputs = None
        current = (filter_local(base, dual, raw, ids, visual, self.whole if self.recipe["whole"] else None)
                   if self.recipe["contain"] else dual)
        conditional = None
        if self.probe is not None:
            current, conditional = fresh_prompt(self, image_path, base, current)
        lora_calls = 0
        if self.refine is not None and np.any(current["labels"] == 3):
            predictor = self.predictor.engine.sam_predictor
            from multimodal_ecommerce.dress_guard_edges import encode_image

            cache = encode_image(predictor, {"image_path": str(image_path)})
            current = self.refine(cache, current)
            lora_calls = int(np.count_nonzero(current["labels"] == 3))
        assert_protected_output(base, current)
        record.update(conditional_calls=conditional, lora_calls=lora_calls,
                      wall_seconds=time.perf_counter() - start)
        return base, dual, current, record
