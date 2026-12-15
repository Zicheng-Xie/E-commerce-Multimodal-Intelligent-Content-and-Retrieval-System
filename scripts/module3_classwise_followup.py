"""Test the planned mask-aware lower scorer after the target-only scorer misses a gate."""

from pathlib import Path

from module3_classwise_study import ROOT, METRICS, Study, exclusive_run, improves
from module3_lower_selective import freeze
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.segmentation import sha256_file


def run(study):
    original = read(ROOT / "results.json")
    previous = original["selection"][1]
    if previous["eligible"] or "L-B" in previous["calibration_trials"]:
        return
    if previous.get("method") != "L-A":
        raise ValueError("This follow-up requires a recorded L-A choice")
    binding = dict(
        protocol_id=study.identity,
        source_sha256=sha256_file(Path(__file__)),
        initial_results_sha256=sha256_file(ROOT / "results.json"),
        scope="one preplanned new feature set; no recalibration of L-A",
    )
    freeze(ROOT / "lower_followup_protocol.json", binding, study.guard)
    cp = study.checkpoint(2, "L-B", 42)
    calibration = study.reference("calibration")
    trials = study.evaluate(
        "calibration", *calibration, 2, "L-B", cp, 42, study.protocol["alpha"]
    )
    selected = dict(
        binding=binding,
        calibration_trials=trials,
        method="L-B",
        category=2,
        eligible=False,
        checkpoint=str(cp),
        checkpoint_sha256=sha256_file(cp),
    )
    eligible = [r for r in trials if r["eligible"]]
    if eligible:
        winner = max(
            eligible,
            key=lambda r: (
                min(r["delta"].values()),
                *(r["delta"][k] for k in METRICS),
                -r["alpha"],
            ),
        )
        alpha = winner["alpha"]
        frozen = dict(selected, alpha=alpha, calibration=winner, seed=42)
        freeze(ROOT / "lower_followup_choice.json", frozen, study.guard)
        development = study.reference("development")
        dev = study.evaluate("development", *development, 2, "L-B", cp, 42, [alpha])[0]
        selected.update(frozen, development=dev)
        if dev["eligible"]:
            repeat = study.checkpoint(2, "L-B", 7)
            selected["seed7"] = {
                role: study.evaluate(role, *cohort, 2, "L-B", repeat, 7, [alpha])[0]
                for role, cohort in (
                    ("calibration", calibration),
                    ("development", development),
                )
            }
            selected["eligible"] = all(
                improves(r["delta"]) for r in selected["seed7"].values()
            )
    freeze(ROOT / "lower_followup_selection.json", selected, study.guard)
    study.stage("lower_feature_experiment_complete", eligible=selected["eligible"])


if __name__ == "__main__":
    with exclusive_run():
        study = Study()
        try:
            run(study)
        finally:
            study.close()
