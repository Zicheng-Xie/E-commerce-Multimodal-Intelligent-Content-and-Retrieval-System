"""User-requested runs retain failed verdicts and require a fixed complete cohort."""

import pytest

from module3_lower_required_confirmation import REQUEST, authorized_ready
from multimodal_ecommerce.dress_inference import atomic_json, read


def fixture(root):
    frozen = dict(variant="B1", seed=42, threshold=None)
    atomic_json(root / "frozen_candidate.json", frozen)
    atomic_json(
        root / "required_confirmation/decision.json",
        dict(
            user_request=REQUEST,
            variant="B1",
            run_even_if_metrics_fail=True,
            automatic_adoption=False,
            frozen=frozen,
            files={},
            known_cohorts={"formal": 5000, "confirmation": 1000},
            execution_id="fixed",
        ),
    )
    atomic_json(
        root / "regression.json",
        {
            role: dict(
                images=n,
                identity=dict(variant="B1", threshold=None, execution_id="fixed"),
                verdict={"passed": False},
            )
            for role, n in (("formal", 5000), ("confirmation", 1000))
        },
    )


def test_explicit_execution_override_does_not_rewrite_failed_results(tmp_path):
    fixture(tmp_path)
    before = read(tmp_path / "regression.json")
    assert authorized_ready(tmp_path)["run_even_if_metrics_fail"]
    assert read(tmp_path / "regression.json") == before


def test_partial_or_different_candidate_is_still_rejected(tmp_path):
    fixture(tmp_path)
    results = read(tmp_path / "regression.json")
    results["formal"]["images"] = 4999
    atomic_json(tmp_path / "regression.json", results)
    with pytest.raises(ValueError, match="identity differs"):
        authorized_ready(tmp_path)
    fixture(tmp_path)
    atomic_json(tmp_path / "frozen_candidate.json", dict(variant="B2"))
    with pytest.raises(ValueError, match="authorization changed"):
        authorized_ready(tmp_path)
