"""Run the calibrated dress-verifier study without updating the adopted release."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from module3_dress_hard_capture import Forward, features, paths, receipt
from module3_dress_hard_data import ROOT as PARENT_STUDY
from module3_dress_hard_verifier import errors, study_protocol
from module3_dress_precision_capture import capture, protocol, summary_path
from module3_dress_precision_data import ROOT, rows
from module3_grounded import bbox_overlaps
from module3_grounded_prompt import exclusive
from multimodal_ecommerce.dress_hard_verifier import choose, example
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_precision import extra_relations, fit_models, mine_examples, score
from multimodal_ecommerce.dress_precision_eval import bootstrap, evaluate, select_threshold
from multimodal_ecommerce.dress_visual_verifier import Verifier
from multimodal_ecommerce.grounded_scoring_report import _draw
from multimodal_ecommerce.grounded_segmentation import digest, gt_arrays, load_prediction, mapped_row, save_prediction, verify_input
from multimodal_ecommerce.module3_conditional_release import load_conditional_release
from multimodal_ecommerce.module3_hard_release import load_hard_release
from multimodal_ecommerce.module3_hard_runtime import append_verified
from multimodal_ecommerce.segmentation import sha256_file

REPLAY_ROLES = dict(legacy="train", calibration="calibration", development="development",
                    formal="formal", reviewed="confirmation")
HISTORY = ("formal", "reviewed")
CONFIRMATION = ("image_confirmation", "group_confirmation")
ORDER = ("A", "B", "C", "D")
HARD_TARGET = 64
MINIMUM_HARD = 32


def study_identity(root):
    identity = protocol(root)
    tracked = [Path(__file__), Path(__file__).with_name("module3_dress_precision_capture.py"),
               Path("src/multimodal_ecommerce/dress_precision.py"),
               Path("src/multimodal_ecommerce/dress_precision_eval.py"),
               Path("src/multimodal_ecommerce/dress_hard_verifier.py")]
    value = dict(capture_identity=identity, min_mined_groups=MINIMUM_HARD, target_mined_groups=HARD_TARGET,
                 source_sha256={p.name: sha256_file(p) for p in tracked})
    path = root / "study_protocol.json"
    if path.exists():
        if read(path) != value:
            raise ValueError("Precision verifier study protocol changed")
    else:
        atomic_json(path, value)
    return identity


class Study:
    def __init__(self, root):
        self.root = root
        self.identity = study_identity(root)
        release = load_hard_release()
        _, parent, _ = load_conditional_release()
        self.parent_identity = study_protocol(PARENT_STUDY, parent)
        self.config = parent.config
        self.active = Verifier.load(release["checkpoint"])
        self.baseline_threshold = release["rule"]["policy"]["add"]

    def load(self, role, limit=None, *, with_extra=False):
        manifest = rows(self.root, role)
        if role in REPLAY_ROLES:
            source = PARENT_STUDY
            cohort = REPLAY_ROLES[role]
            identity = self.parent_identity
            summary = read(source / f"{cohort}.json")
            receipt_hash = summary["receipts_sha256"]
        else:
            source = self.root
            cohort = role
            identity = self.identity
            summary = read(summary_path(source, role, limit))
            receipt_hash = summary["receipt_sha256"]
            if role == "mining":
                manifest = manifest[:limit]
        if summary["images"] != len(manifest):
            raise ValueError("Capture summary differs from its frozen cohort")
        records = []
        collected = []
        more = {}
        for row in manifest:
            record = receipt(source, cohort, row, identity)
            if record is None:
                raise ValueError("Missing frozen capture " + row["image_id"])
            records.append(record)
            verify_input(row)
            pred_path, vec_path, _ = paths(source, cohort, row)
            pred = load_prediction(pred_path)
            gt = gt_arrays(mapped_row(row))
            with np.load(vec_path, allow_pickle=False) as vectors:
                item = example(row["image_id"], pred, vectors, gt, self.config, training=role == "legacy")
                if with_extra:
                    more[item.image_id] = extra_relations(pred, vectors)
            boxes = None if role in ("mining", "legacy") else bbox_overlaps(pred["boxes"][:len(item.labels)], gt[2])
            collected.append((item, boxes, row))
        if digest(records) != receipt_hash:
            raise ValueError("Capture receipt digest differs from its summary " + role)
        collected.sort(key=lambda entry: entry[0].image_id)
        items, boxes, ordered = zip(*collected, strict=True)
        return list(items), list(boxes), list(ordered), more

    def outputs(self, items, model, threshold, extra=None):
        values = self.estimates(items, model, extra)
        return [choose(item, value, threshold, None) for item, value in zip(items, values, strict=True)]

    def estimates(self, items, model, extra=None):
        return [score(model, item, extra.get(item.image_id) if extra else None) for item in items]

    def old_outputs(self, items, role):
        outputs = self.outputs(items, self.active, self.baseline_threshold)
        references = dict(formal=PARENT_STUDY / "followup_formal_evaluation.json",
                          reviewed=PARENT_STUDY / "followup_confirmation_evaluation.json",
                          development=PARENT_STUDY / "development_evaluation.json")
        if role in references:
            saved = read(references[role])
            if role == "development":
                saved = saved["arms"]["weighted_hard_append"]
            expected = {(r["image_id"], r["native_index"]): (r["action"], r["verifier_score"])
                        for r in saved["audit"]}
            actual = {(item.image_id, j): decision for item, (_, trace) in zip(items, outputs, strict=True)
                      for j, decision in trace.items()}
            if expected != actual:
                raise ValueError("Current baseline no longer exactly matches the frozen " + role + " results")
        return outputs

    def mine(self, workers):
        for limit in range(1024, 3073, 512):
            capture(self.root, "mining", limit, workers)
            items, _, manifest, _ = self.load("mining", limit)
            selected = mine_examples(items, {row["image_id"]: row["pair_id"] for row in manifest}, self.active)
            counts = {kind: len(selected[kind]) for kind in ("positive", "negative")}
            print("MINED", limit, counts, flush=True)
            atomic_json(self.root / f"mining_{limit}_selection.json", dict(
                images=limit, groups=counts, selected=selected,
                capture_sha256=sha256_file(summary_path(self.root, "mining", limit))))
            if min(counts.values()) >= HARD_TARGET or limit == 3072:
                return limit, items, selected, counts

    def compare_development(self, workers):
        decision = self.root / "decision.json"
        if decision.exists():
            return checked_decision(self.root)

        limit, mined_items, mined, counts = self.mine(workers)
        cal_items, _, _, _ = self.load("calibration")
        cal_old = self.old_outputs(cal_items, "calibration")
        dev, box_ious, _, _ = self.load("development")
        dev_old = self.old_outputs(dev, "development")
        old_probabilities = self.estimates(dev, self.active)
        all_arms = {}
        calibration_records = {}
        fitted = {}
        models = self.root / "models"
        models.mkdir(exist_ok=True)

        def compare(name, model, cal_extra=None, dev_extra=None):
            probabilities = self.estimates(cal_items, model, cal_extra)
            selected, grid = select_threshold(cal_items, cal_old, probabilities)
            probabilities = self.estimates(dev, model, dev_extra)
            candidate = [choose(item, value, selected["threshold"], None)
                         for item, value in zip(dev, probabilities, strict=True)]
            result = evaluate(dev, dev_old, candidate, baseline_probabilities=old_probabilities,
                              probabilities=probabilities)
            result["residual"] = errors(dev, box_ious, candidate)
            result.update(threshold=selected["threshold"], calibration_eligible=selected["eligible"])
            calibration_records[name] = dict(selected=selected, grid=grid)
            all_arms[name] = result
            print("DEVELOPMENT", name, result["delta_pp"], result["precision"], result["retention"],
                  result["checks"], "calibration eligible", selected["eligible"], flush=True)

        compare("A", self.active)
        if min(counts.values()) >= MINIMUM_HARD:
            legacy, _, _, _ = self.load("legacy")
            fitted.update(fit_models(legacy, mined_items, mined, models))
            for name in ("B", "C"):
                compare(name, Verifier.load(models / f"{name}.npz"))

        def rank(name):
            result = all_arms[name]
            delta = result["delta_pp"]
            return delta["ap"], delta["ap50"], delta["ap75"], -result["false"], -ORDER.index(name)

        def viable():
            return [name for name, result in all_arms.items() if result["passed"] and result["calibration_eligible"]]

        diagnosis = max(all_arms, key=rank)
        selected = all_arms[diagnosis]
        d_reason = "candidate_passed" if viable() else "no_dominant_unmatched_upper_lower"
        if min(counts.values()) < MINIMUM_HARD:
            d_reason = "insufficient_hard_groups"
        elif (not viable() and selected["hard_false"]
              and 2 * selected["unmatched_clear_upper_lower"] >= selected["hard_false"]):
            legacy, _, _, legacy_extra = self.load("legacy", with_extra=True)
            mined_items, _, _, mine_extra = self.load("mining", limit, with_extra=True)
            _, _, _, cal_extra = self.load("calibration", with_extra=True)
            _, _, _, dev_extra = self.load("development", with_extra=True)
            fitted.update(fit_models(legacy, mined_items, mined, models, choices=("D",),
                                      extras=dict(legacy_extra, **mine_extra), relation_parent=diagnosis))
            compare("D", Verifier.load(models / "D.npz"), cal_extra, dev_extra)
            d_reason = f"evaluated_on_{diagnosis}"

        winner = max(viable(), key=rank, default=None)
        diagnosis = max(all_arms, key=rank)
        atomic_json(self.root / "training.json", dict(images_mined=limit, groups=counts, arms=fitted, relation=d_reason))
        atomic_json(self.root / "calibration.json", calibration_records)
        atomic_json(self.root / "development.json", all_arms)
        checkpoints = {name: str(models / f"{name}.npz") for name in fitted}
        checkpoints["A"] = load_hard_release()["checkpoint"]
        evidence_files = ("study_protocol.json", "training.json", "calibration.json", "development.json",
                          f"mining_{limit}.json", f"mining_{limit}_selection.json")
        record = dict(winner=winner, diagnostic=diagnosis, eligible=viable(), checkpoints=checkpoints,
                      checkpoint_sha256={name: sha256_file(Path(path)) for name, path in checkpoints.items()},
                      thresholds={name: r["threshold"] for name, r in all_arms.items()},
                      evidence={name: sha256_file(self.root / name) for name in evidence_files})
        atomic_json(decision, record)
        print("WINNER", winner, "diagnostic", diagnosis, flush=True)
        return record

    def evaluate_frozen(self, role, decision):
        name = decision["winner"]
        if not name:
            raise ValueError("No qualified development candidate")
        items, boxes, manifest, extra = self.load(role, with_extra=name == "D")
        old = self.old_outputs(items, role)
        model = Verifier.load(Path(decision["checkpoints"][name]))
        probabilities = self.estimates(items, model, extra)
        new = [choose(item, value, decision["thresholds"][name], None)
               for item, value in zip(items, probabilities, strict=True)]
        result = evaluate(items, old, new, baseline_probabilities=self.estimates(items, self.active),
                          probabilities=probabilities)
        result["residual"] = errors(items, boxes, new)
        result.update(images=len(items), arm=name, threshold=decision["thresholds"][name],
                      decision_sha256=sha256_file(self.root / "decision.json"))
        if role == "group_confirmation":
            result["paired_group_intervals"] = bootstrap(items, old, new, [row["pair_id"] for row in manifest])
        atomic_json(self.root / f"{role}_evaluation.json", result)
        print("EVALUATION", role, result["delta_pp"], result["checks"], flush=True)
        return result


def checked_decision(root):
    record = read(root / "decision.json")
    if (any(sha256_file(root / name) != h for name, h in record["evidence"].items())
            or any(sha256_file(Path(p)) != record["checkpoint_sha256"][name] for name, p in record["checkpoints"].items())):
        raise ValueError("Frozen precision decision evidence changed")
    return record


def run(root, workers):
    with exclusive(root / "locks" / "study"):
        study = Study(root)
        decision = study.compare_development(workers)
        if decision["winner"]:
            results = [study.evaluate_frozen(role, decision) for role in HISTORY]
            gate = dict(passed=all(result["passed"] for result in results),
                        decision_sha256=sha256_file(root / "decision.json"),
                        evidence={f"{role}_evaluation.json": sha256_file(root / f"{role}_evaluation.json") for role in HISTORY})
            atomic_json(root / "historical_gate.json", gate)
            if gate["passed"]:
                for role in CONFIRMATION:
                    capture(root, role, workers=workers)
                    study.evaluate_frozen(role, decision)
        report(study, decision)


class WithRelations:
    def __init__(self, model, extra):
        self.model = model
        self.extra = extra

    def predict_proba(self, values):
        return self.model.predict_proba(np.concatenate((values, self.extra), axis=1))


def apply_arm(parent, vectors, model, threshold, dedup_iou, arm):
    estimator = WithRelations(model, extra_relations(parent, vectors)) if arm == "D" else model
    return append_verified(parent, vectors["ids"], vectors["x"], vectors["scores"], estimator,
                           threshold, dedup_iou)


def report(study, decision):
    from module3_dress_precision_report import write_report

    name = decision["winner"] or decision["diagnostic"]
    model = Verifier.load(Path(decision["checkpoints"][name]))
    threshold = decision["thresholds"][name]
    root = study.root
    result = read(root / "development.json")[name]
    role = "development"
    for completed in (*HISTORY, *CONFIRMATION):
        path = root / f"{completed}_evaluation.json"
        if path.is_file():
            role = completed
            result = read(path)

    case_folder = root / "cases"
    for group in ("removed_false", "found_dress", "lost_dress", "unmatched_dress"):
        case_folder.joinpath(group).mkdir(parents=True, exist_ok=True)
    by_id = {row["image_id"]: row for row in rows(root, role)}
    gallery = {}
    for entry in result["audit"]:
        action, before, after = entry["action"], entry["baseline_target"], entry["candidate_target"]
        group = None
        if action == "removed":
            group = "removed_false" if before is None else "lost_dress"
        elif action == "added" and after is not None:
            group = "found_dress"
        elif action in ("added", "retained") and after is None and entry["source"] == "hard":
            group = "unmatched_dress"
        previous = gallery.setdefault(group, []) if group else None
        if previous is None or len(previous) >= 3 or any(e["image_id"] == entry["image_id"] for e in previous):
            continue
        row = by_id[entry["image_id"]]
        source, cohort = (PARENT_STUDY, REPLAY_ROLES[role]) if role in REPLAY_ROLES else (root, role)
        pred_path, vec_path, _ = paths(source, cohort, row)
        parent = load_prediction(pred_path)
        with np.load(vec_path, allow_pickle=False) as vec:
            iou = study.config["dress_dedup_iou"]
            old, _ = apply_arm(parent, vec, study.active, study.baseline_threshold, iou, "A")
            new, _ = apply_arm(parent, vec, model, threshold, iou, name)
        file = case_folder / group / (row["image_id"].replace("/", "_") + ".png")
        _draw(row, [("Adopted baseline", old), (f"Candidate {name}", new)], file)
        previous.append(dict(entry, file=str(file.relative_to(root))))
    atomic_json(case_folder / "index.json", dict(role=role, arm=name, groups=gallery))
    write_report(root)


def predict(root, images, destination, arm):
    study = Study(root)
    decision = checked_decision(root)
    arm = arm or decision["winner"]
    if arm not in decision["thresholds"]:
        raise ValueError("Select a recorded arm to reproduce a diagnostic without a winner")
    model = Verifier.load(Path(decision["checkpoints"][arm]))
    forward = Forward()
    try:
        for image in images:
            started = sha256_file(image)
            item, embeddings, parent, record = forward.predict({"image_path": str(image)})
            x = features(item, embeddings)
            vectors = {"ids": item.indices, "scores": item.scores, "x": x}
            result, trace = apply_arm(parent, vectors, model, decision["thresholds"][arm],
                                      study.config["dress_dedup_iou"], arm)
            if sha256_file(image) != started:
                raise ValueError("Image changed during inference")
            path = destination / (started + ".npz")
            if path.exists() or path.with_suffix(".json").exists():
                raise ValueError("Refusing to overwrite a prediction " + str(path))
            path.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(image) as pixels:
                save_prediction(path, result, (pixels.height, pixels.width))
            atomic_json(path.with_suffix(".json"), dict(arm=arm, gt_at_inference=False, calls=record,
                image_sha256=started, prediction_sha256=sha256_file(path), decision_sha256=sha256_file(root/"decision.json"),
                trace=[dict(native_index=j, action=action, score=probability)
                       for j, (action, probability) in trace.items()]))
    finally:
        forward.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "predict", "report"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--arm", choices=ORDER)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--images", nargs="+", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    torch.set_num_threads(2)
    if args.command == "predict":
        if not args.images or not args.output:
            parser.error("predict requires --images and --output")
        predict(args.root, args.images, args.output, args.arm)
    elif args.command == "report":
        report(Study(args.root), checked_decision(args.root))
    else:
        run(args.root, args.workers)
