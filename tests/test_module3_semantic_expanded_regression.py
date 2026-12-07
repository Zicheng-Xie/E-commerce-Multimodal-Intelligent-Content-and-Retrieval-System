"""Audit-specific resume scoping and duplicate explanations."""

import pytest

from module3_semantic_expanded_regression import scoped_labels
from module3_semantic_expanded_regression_audit import classify
from module3_semantic_expanded_regression_watch import replace_block


def test_only_requested_teacher_labels_affect_replay():
    class Reviewer:
        def labels(self, role):
            return {("a", 0): "dress", ("unrelated", 4): "non_dress"}

    assert scoped_labels(Reviewer(), "formal", [{"image_id": "a", "native_index": 0}]) == {("a", 0): "dress"}
    with pytest.raises(RuntimeError, match="incomplete"):
        scoped_labels(Reviewer(), "formal", [{"image_id": "missing", "native_index": 0}])


def test_mask_duplicate_diagnostics_do_not_call_every_uncredited_row_non_dress():
    compact = dict(gt_labels=[3, 3], labels=[3, 1, 3, 3, 3, 3, 3],
                   mask_ious=[[.9, 0], [0, .1], [.8, 0], [0, .9], [0, .8], [0, 0], [.4, .3]])
    assert [r["diagnosis"] for r in classify(compact, 2)] == [
        "native_dress_already_covers_target", "new_target_by_mask_overlap",
        "duplicate_supplement_target", "no_dress_mask_match_at_0.5", "no_dress_mask_match_at_0.5"]


def test_closeout_preserves_other_status_sections(tmp_path):
    path = tmp_path / "status.md"
    path.write_text("history\n<!-- task -->old<!-- /task -->\nother", encoding="utf-8")
    replace_block(path, "<!-- task -->", "<!-- /task -->", "new")
    assert path.read_text(encoding="utf-8") == "history\n<!-- task -->\nnew\n<!-- /task -->\nother"
    with pytest.raises(ValueError, match="exactly one"):
        replace_block(path, "<!-- absent -->", "<!-- /task -->", "ignored")
