"""Evaluate the nine protected mask AP metrics against frozen same-image runs."""

from math import isfinite
from collections.abc import Mapping


METRICS = ("ap", "ap50", "ap75")
PROTECTED_CLASSES = ("1", "2")
DRESS = "3"


def guard_gate(
    v4_metrics, dual_metrics, candidate_metrics, summary, *,
    arrays_exact, min_recoveries=5, min_precision=0.8, min_v4_ap_gain=0.005,
):
    """Return independently auditable checks and unrounded ranking values."""
    v4, dual, candidate = (
        arm["per_class"] for arm in (v4_metrics, dual_metrics, candidate_metrics)
    )
    for arm in (v4, dual, candidate):
        for category in (*PROTECTED_CLASSES, DRESS):
            if not all(isfinite(arm[category][m]) and 0 <= arm[category][m] <= 1 for m in METRICS):
                raise ValueError(f"Invalid mask AP values for class {category}")
    deltas_vs_v4 = {
        c: {m: candidate[c][m] - v4[c][m] for m in METRICS}
        for c in (*PROTECTED_CLASSES, DRESS)
    }
    deltas_vs_dual = {m: candidate[DRESS][m] - dual[DRESS][m] for m in METRICS}
    passed_dual = {f"dress_{m}_vs_dual": delta >= 0 for m, delta in deltas_vs_dual.items()}
    all_three = all(delta > 0 for delta in deltas_vs_dual.values())
    added, recovered = summary["added"], summary["recovered"]
    wrong_class = summary["counts"].get("recovered_wrong_class", 0)
    if not 0 <= wrong_class <= recovered <= added:
        raise ValueError("Inconsistent incremental recovery counts")
    precision = recovered / added if added else 0.0
    checks = dict(
        protected_arrays_exact=bool(arrays_exact),
        protected_class_curves_exact=all(
            candidate[c] == v4[c] == dual[c] for c in PROTECTED_CLASSES
        ),
        dress_ap_gain_vs_v4=candidate[DRESS]["ap"] >= v4[DRESS]["ap"] + min_v4_ap_gain,
        dress_ap50_gain_vs_v4=candidate[DRESS]["ap50"] >= v4[DRESS]["ap50"] + min_v4_ap_gain,
        dress_ap75_vs_v4=candidate[DRESS]["ap75"] >= v4[DRESS]["ap75"],
        new_candidate_precision=precision >= min_precision,
        recovery_count=recovered >= min_recoveries,
        whole_wrong_class_recovered=wrong_class >= 1,
        **passed_dual,
    )
    return dict(
        passed=all(checks.values()), checks=checks, deltas_vs_v4=deltas_vs_v4,
        deltas_vs_dual=deltas_vs_dual, all_three_improved=all_three,
        incremental_precision=precision,
        rank=[int(all_three), *(candidate[DRESS][m] for m in METRICS), precision],
    )


def ranked_candidates(gates: Mapping[str, dict]) -> list[str]:
    """Prefer three increases, then AP, AP50, AP75 and precision."""
    passing = [name for name, gate in gates.items() if gate["passed"]]
    return sorted(passing, key=lambda name: (*(-v for v in gates[name]["rank"]), name))
