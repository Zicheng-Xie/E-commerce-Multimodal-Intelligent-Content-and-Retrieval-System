"""Resume the frozen 5,000 and 1,000 image regressions for lower prompt supplementation."""

import fcntl
from pathlib import Path

from module3_lower_prompt_capture import ROOT, run as capture
from module3_lower_prompt_evaluate import evaluate
from module3_lower_selective import freeze
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.joint_storage import StorageGuard
from multimodal_ecommerce.segmentation import sha256_file


def run():
    guard = StorageGuard(ROOT / "storage")
    with (ROOT / "regression.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        selected = read(ROOT / "selected.json")
        protocol = read(ROOT / "protocol.json")
        selection = ROOT / "evaluation_development.json"
        if (
            not selected["eligible"]
            or selected["protocol_id"] != digest(protocol)
            or sha256_file(selection) != selected["evaluation_sha256"]
        ):
            raise ValueError("Development candidate is not eligible")
        evidence = dict(
            protocol_id=digest(protocol),
            selected_sha256=sha256_file(ROOT / "selected.json"),
            sources={
                str(p): sha256_file(p)
                for p in (
                    Path(__file__),
                    Path("scripts/module3_lower_prompt_evaluate.py"),
                    Path("scripts/module3_lower_prompt_capture.py"),
                )
            },
            order=["formal", "confirmation"],
            batch_specific_thresholds=False,
        )
        freeze(ROOT / "regression_protocol.json", evidence, guard)
        results = {}
        for role in evidence["order"]:
            try:
                capture(role)
                guard.atomic_json(
                    ROOT / "progress.json",
                    dict(stage="evaluating", role=role, free_bytes=guard.free()),
                )
                result = evaluate(role)
                if (
                    len(result["results"]) != 1
                    or result["results"][0]["rule"] != selected["rule"]
                ):
                    raise ValueError("Regression used a different admission rule")
                results[role] = result["results"][0]
            except Exception as error:
                guard.atomic_json(
                    ROOT / "interruption.json",
                    dict(role=role, error=repr(error), recoverable=True),
                )
                raise
        verdict = dict(
            results=results,
            eligible=all(item["eligible"] for item in results.values()),
            selected=selected["rule"],
            both_known_cohorts_complete=True,
            protected_upper_dress_exact=all(
                r["exact_protected_curves"] for r in results.values()
            ),
            new_confirmation_used=False,
            official_test_used=False,
        )
        freeze(ROOT / "regression.json", verdict, guard)
        guard.atomic_json(
            ROOT / "progress.json",
            dict(
                stage="regression_complete",
                eligible=verdict["eligible"],
                free_bytes=guard.free(),
            ),
        )
        print("Frozen regression finished", verdict["eligible"], flush=True)


if __name__ == "__main__":
    run()
