"""Train/calibrate one gain selector and evaluate fixed lower-only candidates."""

from pathlib import Path
import argparse
import time

import numpy as np

from module3_lower_selective import prepare, freeze
from module3_lower_selective_collect import collect, load_arrays, paths
from module3_upper_lower import scored_rows
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.lower_gain_selector import fit, predict
from multimodal_ecommerce.lower_selective_refinement import acceptance
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file

SOURCES = [
    Path(__file__),
    Path("scripts/module3_lower_selective_collect.py"),
    Path("src/multimodal_ecommerce/lower_gain_selector.py"),
]


def prepared():
    root, cfg, protocol, g = prepare()
    pilot = read(root / "pilot_report.json")
    # The per-candidate GT filter was a diagnostic, not an AP upper bound:
    # it cannot include beneficial tradeoffs whose aggregate boundary score is protected.
    delta = {
        k: pilot["development_curves"]["B1"]["per_class"]["2"][k]
        - pilot["development_curves"]["R0"]["per_class"]["2"][k]
        for k in ("ap", "ap50", "ap75")
    }
    if not (pilot["positives"]["train"] >= 5 and max(delta.values()) > 0):
        raise ValueError("No measured candidate opportunity for selector training")
    decision = dict(
        original_diagnostic_gate_passed=pilot["opportunity_gate"]["passed"],
        continue_training=True,
        original_diagnostic_preserved=True,
        reason="B1 has real AP/AP75 gains and train contains joint-positive candidates; the restrictive GT filter is not a global AP upper bound",
        measured_B1_delta=delta,
        release_acceptance_not_changed=True,
    )
    freeze(root / "continue_decision.json", decision, g)
    sources = SOURCES + [
        Path(cfg["native_refiner_config"]),
        Path("src/multimodal_ecommerce/upper_lower_refinement.py"),
        Path("src/multimodal_ecommerce/dress_joint_refinement.py"),
    ]
    execution = dict(
        protocol_id=digest(protocol),
        files={str(p): sha256_file(p) for p in sources},
        previous_pilot_id=protocol["previous_pilot_protocol_id"],
        C_execution_id=protocol["old_C_execution"],
        selector_policy=cfg["selector"],
        keep_all_U2_scores=True,
        calibration_eligibility="all_AP_and_geometry_non_decrease_one_AP_increase_at_least_five_changes_harm_fraction_at_most_0.1",
        complete_frozen_regression_even_if_seed_repeat_fails=True,
        automatic_adoption=False,
    )
    freeze(root / "execution.json", execution, g)
    return root, cfg, protocol, execution, g


def baseline(cfg, role):
    source = Path(cfg["baseline_study"])
    p = read(source / "protocol.json")
    return scored_rows(source, p["config"], p, role, "U2", 42, {"1": 0.75, "2": 0.5})


def evaluate(root, cfg, execution, g, role, variant, threshold=None, seed=42):
    import torch

    path_model = root / "models" / f"gain_{seed}.pt"
    identity = dict(
        execution_id=digest(execution),
        role=role,
        variant=variant,
        threshold=threshold,
        seed=seed,
        model_sha256=sha256_file(path_model) if variant == "B2" else None,
    )
    destination = (
        root / "evaluation" / f"{role}_{variant}_{seed}_{digest(identity)[:12]}.json"
    )
    if destination.exists():
        saved = read(destination)
        if saved["identity"] != identity:
            raise ValueError("Evaluation identity changed")
        return saved
    rows = baseline(cfg, role)
    original = evaluate_curves(rows, "mask_ious")
    model = (
        torch.load(path_model, map_location="cpu", weights_only=False)
        if variant == "B2"
        else None
    )
    geometry = {"R0": [], "candidate": []}
    counts = dict(modified=0, positive=0, harmful=0, images_modified=0)
    decisions = []
    for row in rows:
        path, marker = paths(root, role, row["image_id"])
        receipt = read(marker)
        if (
            receipt["identity"]["execution_id"] != digest(execution)
            or sha256_file(path) != receipt["sha256"]
        ):
            raise ValueError("Candidate cache changed")
        with np.load(path, allow_pickle=False) as z:
            ids = z["ids"]
            modified = z["changed"]
            probabilities = (
                predict(model, z["x"])
                if model is not None
                else np.ones(len(ids), np.float32)
            )
            chosen = (
                modified & (probabilities >= threshold)
                if threshold is not None
                else modified
            )
            if variant == "B0":
                chosen = np.zeros(len(ids), bool)
            before = z["R0"]
            after = np.where(chosen[:, None], z["B1"], before)
            bf0 = z["bf_R0"]
            bf1 = np.where(chosen[:, None], z["bf_B1"], bf0)
            for target in np.flatnonzero(z["gt_labels"] == 2):
                for name, matrix, bf in (
                    ("R0", before, bf0),
                    ("candidate", after, bf1),
                ):
                    if len(ids):
                        j = int(np.argmax(matrix[:, target]))
                        iou = float(matrix[j, target])
                        f1 = float(bf[j, target])
                    else:
                        iou = f1 = 0.0
                    geometry[name].append((iou, 2 * iou / (1 + iou), f1))
            matrix = np.asarray(row["mask_ious"], float)
            matrix[ids] = after
            row["mask_ious"] = matrix.tolist()
            counts["modified"] += int(chosen.sum())
            counts["images_modified"] += bool(chosen.any())
            counts["positive"] += int((chosen & z["y"]).sum())
            counts["harmful"] += int((chosen & z["harm"]).sum())
            decisions.append(
                dict(
                    image_id=row["image_id"],
                    indices=ids.tolist(),
                    accept=chosen.tolist(),
                    probabilities=probabilities.tolist(),
                    GT_used_for_acceptance=False,
                )
            )
    curves = evaluate_curves(rows, "mask_ious")
    geom = {
        k: dict(
            zip(
                ("best_mask_iou", "dice", "boundary_f1"),
                np.asarray(v, float).mean(0).tolist(),
                strict=True,
            )
        )
        for k, v in geometry.items()
    }
    verdict = acceptance(
        curves, original, geom["candidate"], geom["R0"], counts["modified"]
    )
    saved = dict(
        identity=identity,
        images=len(rows),
        curves=curves,
        baseline_curves=original,
        geometry=geom,
        counts=counts,
        harm_fraction=(
            counts["harmful"] / counts["modified"] if counts["modified"] else None
        ),
        verdict=verdict,
        upper_dress_all_fields_and_scores_protected=True,
        upstream_source="verified_frozen_U2_replay",
        new_foundation_calls_in_evaluation=0,
    )
    g.atomic_json(destination, saved)
    g.atomic_json(
        destination.with_name(destination.stem + "_decisions.json"),
        dict(identity=identity, decisions=decisions),
    )
    print(
        "SELECTIVE_METRICS", role, variant, threshold, seed, verdict, counts, flush=True
    )
    return saved


def calibrated_eligible(value, cfg):
    return (
        value["verdict"]["passed"]
        and value["counts"]["modified"] >= cfg["calibration_minimum_changes"]
        and value["harm_fraction"] is not None
        and value["harm_fraction"] <= cfg["calibration_maximum_harm_fraction"]
    )


def rank(value):
    d = value["verdict"]["bottom_delta"]
    return d["ap"], d["ap50"], d["ap75"], -value["counts"]["harmful"]


def run():
    root, cfg, protocol, execution, g = prepared()
    started = time.perf_counter()
    for role in ("train", "calibration"):
        collect(root, cfg, execution, role, g)
    train = load_arrays(root, "train", digest(execution))
    changed = train["changed"]
    for seed in cfg["selector"]["seeds"]:
        fit(
            train["x"][changed],
            train["y"][changed],
            train["harm"][changed],
            cfg["selector"],
            seed,
            root / "models" / f"gain_{seed}.pt",
            dict(execution_id=digest(execution)),
            g,
        )
    cal_b1 = evaluate(root, cfg, execution, g, "calibration", "B1")
    grid = {
        str(t): evaluate(root, cfg, execution, g, "calibration", "B2", t)
        for t in cfg["thresholds"]
    }
    eligible = [(float(t), v) for t, v in grid.items() if calibrated_eligible(v, cfg)]
    if eligible:
        threshold, cal_b2 = max(eligible, key=lambda pair: rank(pair[1]) + (pair[0],))
    else:
        active = [
            (float(t), v)
            for t, v in grid.items()
            if v["counts"]["modified"] >= cfg["calibration_minimum_changes"]
        ]
        threshold, cal_b2 = (
            max(active, key=lambda pair: rank(pair[1]) + (pair[0],))
            if active
            else max(
                ((float(t), v) for t, v in grid.items()),
                key=lambda pair: (pair[1]["counts"]["modified"], -pair[0]),
            )
        )
    freeze(
        root / "calibration_selection.json",
        dict(
            threshold=threshold,
            selected=cal_b2,
            grid=grid,
            B1=cal_b1,
            calibration_eligible=calibrated_eligible(cal_b2, cfg),
        ),
        g,
    )
    collect(root, cfg, execution, "development", g)
    dev_b1 = evaluate(root, cfg, execution, g, "development", "B1")
    dev_b2 = evaluate(root, cfg, execution, g, "development", "B2", threshold)
    choices = [("B1", None, cal_b1, dev_b1), ("B2", threshold, cal_b2, dev_b2)]
    accepted = [
        v
        for v in choices
        if calibrated_eligible(v[2], cfg) and v[3]["verdict"]["passed"]
    ]
    selected = max(accepted or choices, key=lambda v: rank(v[3]) + (v[0] == "B1",))
    freeze(
        root / "development_selection.json",
        dict(
            variant=selected[0],
            threshold=selected[1],
            eligible=bool(accepted),
            B1=dev_b1,
            B2=dev_b2,
            calibration_eligibility={
                "B1": calibrated_eligible(cal_b1, cfg),
                "B2": calibrated_eligible(cal_b2, cfg),
            },
        ),
        g,
    )
    repeat = {
        role: evaluate(root, cfg, execution, g, role, "B2", threshold, 7)
        for role in ("calibration", "development")
    }
    g.atomic_json(
        root / "seed_repeat.json",
        dict(
            results=repeat, passed=all(v["verdict"]["passed"] for v in repeat.values())
        ),
    )
    if not accepted:
        g.atomic_json(
            root / "progress.json",
            dict(
                stage="complete_not_adopted",
                reason="no_candidate_passed_calibration_and_development",
                mainline_changed=False,
                formal_started=False,
                confirmation_started=False,
                seconds=time.perf_counter() - started,
                free_bytes=g.free(),
            ),
        )
        return dict(eligible=False, development=selected[3])
    frozen = dict(
        variant=selected[0],
        threshold=selected[1],
        seed=42,
        execution_id=digest(execution),
        model_sha256=(
            sha256_file(root / "models/gain_42.pt") if selected[0] == "B2" else None
        ),
        automatic_adoption=False,
    )
    freeze(root / "frozen_candidate.json", frozen, g)
    regressions = {}
    for role in ("formal", "confirmation"):
        collect(root, cfg, execution, role, g)
        regressions[role] = evaluate(
            root, cfg, execution, g, role, selected[0], selected[1]
        )
    g.atomic_json(root / "regression.json", regressions)
    g.atomic_json(
        root / "progress.json",
        dict(
            stage="known_regression_complete",
            all_passed=all(v["verdict"]["passed"] for v in regressions.values()),
            next=(
                "fresh_1000_full_chain"
                if all(v["verdict"]["passed"] for v in regressions.values())
                else "report_without_adoption"
            ),
            mainline_changed=False,
            free_bytes=g.free(),
        ),
    )
    return regressions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "run"])
    args = parser.parse_args()
    prepared() if args.command == "prepare" else run()
