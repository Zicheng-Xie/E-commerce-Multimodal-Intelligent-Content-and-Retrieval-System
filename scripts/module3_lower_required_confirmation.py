"""User-requested B1 confirmation, retaining all original failed-gate records."""

from pathlib import Path
import argparse
import fcntl
import time

from module3_lower_selective import freeze
from module3_lower_selective_collect import collect
from module3_lower_selective_pipeline import prepared, evaluate
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.segmentation import sha256_file

REQUEST = "启动后续5,000／1,000图及新增确认集"


def prepare_required():
    root, cfg, protocol, execution, g = prepared()
    directory = root / "required_confirmation"
    frozen = dict(
        variant="B1",
        threshold=None,
        seed=42,
        execution_id=digest(execution),
        model_sha256=None,
        automatic_adoption=False,
    )
    old = read(root / "development_selection.json")
    if old["variant"] != "B1":
        raise ValueError("B1 must be the recorded development diagnostic")
    decision = dict(
        user_request=REQUEST,
        scope="local_inference_only",
        variant="B1",
        seed=42,
        threshold=None,
        known_cohorts={"formal": 5000, "confirmation": 1000},
        new_confirmation_images=1000,
        run_even_if_metrics_fail=True,
        original_development_eligible=old["eligible"],
        original_failed_conditions_preserved=True,
        automatic_adoption=False,
        baseline_release_sha256=protocol["baseline_release_sha256"],
        frozen=frozen,
        execution_id=digest(execution),
        files={
            str(p): sha256_file(p)
            for p in (
                Path(__file__),
                root / "development_selection.json",
                root / "calibration_selection.json",
                root / "verification.json",
                Path("scripts/module3_lower_selective_fresh.py"),
                Path("scripts/module3_lower_selective_runtime.py"),
            )
        },
    )
    if not (directory / "previous_progress.json").exists():
        freeze(directory / "previous_progress.json", read(root / "progress.json"), g)
    freeze(directory / "decision.json", decision, g)
    freeze(root / "frozen_candidate.json", frozen, g)
    return root, cfg, protocol, execution, g


def authorized_ready(root):
    """Authorize execution only; never change any metric verdict to passed."""
    decision = read(root / "required_confirmation/decision.json")
    frozen = read(root / "frozen_candidate.json")
    if (
        decision["user_request"] != REQUEST
        or decision["variant"] != "B1"
        or decision["run_even_if_metrics_fail"] is not True
        or decision["automatic_adoption"] is not False
        or frozen != decision["frozen"]
    ):
        raise ValueError("Required-confirmation authorization changed")
    for name, checksum in decision["files"].items():
        if sha256_file(Path(name)) != checksum:
            raise ValueError("Authorized evidence changed")
    regressions = read(root / "regression.json")
    if set(regressions) != {"formal", "confirmation"}:
        raise ValueError("Complete both known cohorts before new confirmation")
    for role, n in decision["known_cohorts"].items():
        result = regressions[role]
        if (
            result["images"] != n
            or result["identity"]["variant"] != "B1"
            or result["identity"]["threshold"] is not None
            or result["identity"]["execution_id"] != decision["execution_id"]
        ):
            raise ValueError("Known regression identity differs from frozen B1")
    return decision


def preflight_availability(root, g):
    """Read-only upper bound before visual deduplication, not a frozen new cohort."""
    from module3_dress_admission_isolate import _exclusions
    from module3_lower_selective_fresh import OFFICIAL, group
    from multimodal_ecommerce.grounded_segmentation import iter_rows

    ids, checksums, _, _ = _exclusions(root)
    official = [
        r for r in iter_rows(OFFICIAL) if r["split"] == "validation" and r["eligible"]
    ]
    exposed_groups = {
        group(r)
        for r in official
        if r["image_id"] in ids or r["image_sha256"] in checksums
    }
    available = 0
    for r in official:
        if r["image_id"] not in ids and r["image_sha256"] not in checksums:
            pair = group(r)
            if pair is not None and pair not in exposed_groups:
                available += 1
    value = dict(
        candidate_images_before_visual_dedup=available,
        required=1000,
        sufficient_before_visual_dedup=available >= 1000,
        model_calls=0,
        not_a_final_manifest=True,
        exclusions_relaxed=False,
    )
    g.atomic_json(root / "required_confirmation/fresh_preflight.json", value)
    print("FRESH_PREFLIGHT", value, flush=True)
    return value


def run():
    root, cfg, protocol, execution, g = prepare_required()
    directory = root / "required_confirmation"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.perf_counter()
        try:
            if not (directory / "fresh_preflight.json").exists():
                preflight_availability(root, g)
            results = {}
            for role in ("formal", "confirmation"):
                g.atomic_json(
                    directory / "status.json",
                    dict(
                        stage="known_regression",
                        role=role,
                        variant="B1",
                        mainline_changed=False,
                        free_bytes=g.free(),
                    ),
                )
                collect(root, cfg, execution, role, g)
                results[role] = evaluate(root, cfg, execution, g, role, "B1")
            freeze(root / "regression.json", results, g)
            g.atomic_json(
                directory / "known_results.json",
                dict(
                    results=results,
                    all_metric_conditions_passed=all(
                        r["verdict"]["passed"] for r in results.values()
                    ),
                    user_requested_execution=True,
                    automatic_adoption=False,
                ),
            )
            import module3_lower_selective_fresh as fresh

            original = fresh.ready
            fresh.ready = authorized_ready
            g.atomic_json(
                directory / "status.json",
                dict(
                    stage="new_1000_preparation",
                    variant="B1",
                    known_metric_pass=all(
                        r["verdict"]["passed"] for r in results.values()
                    ),
                    continuing_by_user_request=True,
                    mainline_changed=False,
                    free_bytes=g.free(),
                ),
            )
            try:
                outcome = fresh.run()
            finally:
                fresh.ready = original
            g.atomic_json(
                directory / "status.json",
                dict(
                    stage="complete",
                    fresh_verdict=outcome,
                    mainline_changed=False,
                    seconds=time.perf_counter() - started,
                    free_bytes=g.free(),
                ),
            )
        except Exception as error:
            g.atomic_json(
                directory / "status.json",
                dict(
                    stage="interrupted",
                    error=repr(error),
                    mainline_changed=False,
                    recoverable=True,
                    free_bytes=g.free(),
                ),
            )
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "run"])
    args = parser.parse_args()
    prepare_required() if args.command == "prepare" else run()
