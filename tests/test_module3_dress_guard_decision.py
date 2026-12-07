import copy
import math

from multimodal_ecommerce.dress_guard_decision import guard_gate, ranked_candidates


def metric(dress):
    protected = dict(ap=0.55, ap50=0.67, ap75=0.51, curves={"ranked": [1, 0]})
    return {"per_class": {
        "1": copy.deepcopy(protected),
        "2": copy.deepcopy(protected),
        "3": dict(zip(("ap", "ap50", "ap75"), dress)),
    }}


BASE = metric((0.41, 0.58, 0.45))
DUAL = metric((0.43, 0.61, 0.47))
FIXED = dict(added=10, recovered=8, counts={"recovered_wrong_class": 8})


def test_all_nine_metrics_and_provenance_are_independent_gates():
    candidate = metric((0.44, 0.62, math.nextafter(0.47, -math.inf)))
    gate = guard_gate(BASE, DUAL, candidate, FIXED, arrays_exact=True)
    assert gate["deltas_vs_dual"]["ap75"] < 0
    assert not gate["checks"]["dress_ap75_vs_dual"]
    assert not gate["passed"]
    assert not guard_gate(BASE, DUAL, DUAL, FIXED, arrays_exact=False)["passed"]

    candidate = copy.deepcopy(DUAL)
    candidate["per_class"]["2"]["curves"]["ranked"].reverse()
    gate = guard_gate(BASE, DUAL, candidate, FIXED, arrays_exact=True)
    assert list(gate["deltas_vs_v4"]["2"].values()) == [0, 0, 0]
    assert not gate["passed"]


def test_precision_minimum_count_and_wrong_class_recovery():
    assert guard_gate(BASE, DUAL, DUAL, FIXED, arrays_exact=True)["passed"]
    for summary in (
        dict(added=51, recovered=40, counts={"recovered_wrong_class": 40}),
        dict(added=4, recovered=4, counts={"recovered_wrong_class": 4}),
        dict(added=10, recovered=8, counts={"recovered_new_mask": 8}),
    ):
        assert not guard_gate(BASE, DUAL, DUAL, summary, arrays_exact=True)["passed"]


def test_rank_first_prefers_all_three_ascending_then_requested_metric_order():
    candidates = {
        "tied_ap": metric((0.43, 0.75, 0.51)),
        "strict": metric((0.45, 0.63, 0.49)),
        "tied_75": metric((0.48, 0.75, 0.47)),
        "strict_alt": metric((0.45, 0.63, 0.48)),
        "below": metric((0.49, 0.6, 0.51)),
    }
    gates = {
        name: guard_gate(BASE, DUAL, result, FIXED, arrays_exact=True)
        for name, result in candidates.items()
    }
    assert ranked_candidates(gates) == ["strict", "strict_alt", "tied_75", "tied_ap"]
