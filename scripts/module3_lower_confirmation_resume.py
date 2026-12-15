"""Resume authorized B1 cohorts after an evaluation-only empty-array repair."""

from pathlib import Path
import time

import module3_lower_required_confirmation as required
from module3_lower_confirmation_evaluation import evaluate
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.segmentation import sha256_file


def run():
    root, cfg, protocol, execution, guard = required.prepare_required()
    directory = root / "required_confirmation"
    revision = dict(
        reason="Empty prediction overlap arrays require explicit prediction-by-GT axes",
        prediction_protocol_changed=False,
        model_outputs_changed=False,
        original_decision_sha256=sha256_file(directory / "decision.json"),
        files={
            str(p): sha256_file(p)
            for p in (
                Path(__file__),
                Path("scripts/module3_lower_confirmation_evaluation.py"),
            )
        },
        automatic_adoption=False,
    )
    required.freeze(directory / "evaluation_repair.json", revision, guard)
    required.evaluate = evaluate
    try:
        required.run()
    except ValueError as error:
        if (
            str(error)
            != "Insufficient fresh images under frozen product/duplicate isolation"
        ):
            raise
        guard.atomic_json(
            directory / "status.json",
            dict(
                stage="known_complete_fresh_awaiting_isolation_decision",
                error=str(error),
                fresh_availability=read(root / "fresh/availability.json"),
                mainline_changed=False,
                free_bytes=guard.free(),
                updated_unix=time.time(),
            ),
        )


if __name__ == "__main__":
    run()
