import numpy as np
import pytest
from multimodal_ecommerce.instance_confusion import InstanceConfusion


def test_wrong_class_consumes_target_once_and_duplicate_is_extra():
    c = InstanceConfusion(classes=2)
    events = c.update([1], [2, 1], [0.9, 0.8], [[1], [1]])
    r = c.compute()
    assert [v["reason"] for v in events] == ["wrong_class", "extra_prediction"]
    assert r["matrix"][1][2] == 1 and r["matrix"][0][1] == 1
    assert r["per_class"]["1"]["recall"] == 0
    assert r["per_class"]["2"]["precision"] == 0


def test_missed_empty_and_precision_recall():
    c = InstanceConfusion(classes=2)
    c.update([1, 2], [1], [0.8], [[1, 0]])
    r = c.compute()
    assert r["missed"] == 1 and r["matrix"][2][0] == 1
    assert r["per_class"]["1"]["precision"] == r["per_class"]["1"]["recall"] == 1
    assert r["per_class"]["2"]["precision"] is None
    c.update([], [], [], np.empty((0, 0)))
    with pytest.raises(ValueError):
        c.update([1], [1], [0.9], [[1, 1]])
