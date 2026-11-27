import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from multimodal_ecommerce.grounded_diagnostics import (
    classify_stages,
    require_end_to_end,
)
from multimodal_ecommerce.grounded_reporting import backend_state
from multimodal_ecommerce.grounded_segmentation import (
    dump,
    gt_arrays,
    mapped_row,
    save_prediction,
)
from multimodal_ecommerce.segmentation import sha256_file
from module3_top3_diagnostics import cached


@pytest.mark.parametrize(
    "labels,boxes,masks,reason",
    [
        ([1], [[1]], [[1]], "covered"),
        ([], np.empty((0, 1)), np.empty((0, 1)), "box_not_covered"),
        ([2], [[0.9]], [[0.9]], "class_confusion"),
        ([1], [[0.9]], [[0.3]], "mask_below_threshold"),
        ([1], [[0.3]], [[0.9]], "box_not_covered"),
    ],
)
def test_gt_stage_precedence(labels, boxes, masks, reason):
    result = classify_stages([1], labels, np.ones(len(labels)), boxes, masks)
    assert result["targets"][0]["reason"] == reason


def test_good_mask_must_come_from_the_covering_same_class_box():
    result = classify_stages([1], [1, 1], [0.9, 0.8], [[0.9], [0.2]], [[0.2], [0.9]])
    assert result["gt_counts"] == {"mask_below_threshold": 1}


def test_duplicate_and_wrong_class_overlap_are_not_called_background():
    result = classify_stages(
        [1],
        [1, 1, 2, 2],
        [0.8, 0.9, 0.7, 0.6],
        np.ones((4, 1)),
        [[0.9], [0.95], [0.8], [0.1]],
    )
    events = {r["prediction"]: r["reason"] for r in result["predictions"]}
    assert events == {
        1: "matched",
        0: "duplicate",
        2: "wrong_class_overlap",
        3: "other_unmatched",
    }


def test_independent_coverage_does_not_claim_one_to_one_ap():
    result = classify_stages([1, 1], [1], [0.9], [[0.9, 0.9]], [[0.9, 0.9]])
    assert result["gt_counts"] == {"covered": 2}
    assert result["prediction_counts"] == {"matched": 1}
    assert result["gt_coverage_is_not_one_to_one_ap"]


@pytest.mark.parametrize("flag", ["gt_boxes_used", "gt_classes_used", "not_end_to_end"])
def test_gt_assisted_protocol_rejected(flag):
    require_end_to_end({"identity": {}})
    with pytest.raises(ValueError, match="GT-assisted"):
        require_end_to_end({flag: True})
    with pytest.raises(ValueError, match="GT-assisted"):
        require_end_to_end({"identity": {flag: True}})


def test_running_inference_does_not_show_not_started(tmp_path):
    dump(
        tmp_path / "grounded_formal/progress.json",
        dict(status="running", completed=17, requested=5000),
    )
    value = backend_state(tmp_path, "grounded")
    assert value["status"] == value["inference_status"] == "running"
    assert value["evaluation_status"] == "not_started"


def finished_run(root):
    value = dict(
        status="completed",
        requested_images=5000,
        processed_images=5000,
        failed_images=[],
    )
    dump(root / "grounded_formal/run_summary.json", value)
    dump(root / "grounded_formal/progress.json", value)


def test_partial_metrics_never_mean_completed(tmp_path):
    finished_run(tmp_path)
    dump(tmp_path / "grounded_evaluation/metrics.json", dict(images=5000))
    value = backend_state(tmp_path, "grounded")
    assert (
        value["inference_status"] == "completed"
        and value["evaluation_status"] == "pending"
    )
    assert "metrics" not in value


def test_complete_evaluation_needs_success_receipt_and_all_outputs(tmp_path):
    finished_run(tmp_path)
    for name in [
        "metrics.json",
        "confusion.json",
        "groups.json",
        "cases.html",
        "matching_events.json",
        "visual_selection.json",
    ]:
        path = tmp_path / "grounded_evaluation" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(dict(images=5000)))
    dump(
        tmp_path / "grounded_evaluation.receipt.json",
        dict(status="completed", returncode=1),
    )
    assert backend_state(tmp_path, "grounded")["evaluation_status"] == "pending"
    dump(
        tmp_path / "grounded_evaluation.receipt.json",
        dict(status="completed", returncode=0),
    )
    assert backend_state(tmp_path, "grounded")["status"] == "completed"


def test_failed_inference_and_running_evaluation_states(tmp_path):
    dump(
        tmp_path / "grounded_formal/progress.json",
        dict(status="incomplete", processed_images=9, failed_images=["bad"]),
    )
    assert backend_state(tmp_path, "grounded")["inference_status"] == "failed"
    finished_run(tmp_path)
    dump(
        tmp_path / "pipeline.json", dict(status="running", stage="grounded_evaluation")
    )
    assert backend_state(tmp_path, "grounded")["evaluation_status"] == "running"


def test_cached_diagnosis_is_repeatable_and_preserves_predictions(tmp_path):
    image = tmp_path / "i.png"
    Image.new("RGB", (8, 8), "white").save(image)
    anno = tmp_path / "a.json"
    anno.write_text("{}")
    row = dict(
        image_id="validation/1",
        split="validation",
        height=8,
        width=8,
        image_path=str(image),
        annotation_path=str(anno),
        image_sha256=sha256_file(image),
        annotation_sha256=sha256_file(anno),
        objects=[
            dict(category_id=1, bbox=[0, 0, 4, 4], polygons=[[0, 0, 3, 0, 3, 3, 0, 3]])
        ],
    )
    manifest = tmp_path / "data.jsonl"
    manifest.write_text(json.dumps(row) + "\n")
    predroot = tmp_path / "run"
    folder = predroot / "predictions"
    folder.mkdir(parents=True)
    labels, masks, boxes = gt_arrays(mapped_row(row))
    path = folder / "validation_1.npz"
    save_prediction(
        path,
        dict(labels=labels, masks=masks, boxes=boxes, scores=np.array([0.9])),
        (8, 8),
    )
    before = sha256_file(path)
    dump(
        path.with_suffix(".json"),
        dict(
            identity_sha256="frozen",
            image_sha256=row["image_sha256"],
            annotation_sha256=row["annotation_sha256"],
            prediction_sha256=before,
        ),
    )
    dump(
        predroot / "protocol.json",
        dict(
            identity_sha256="frozen", identity=dict(subset_sha256=sha256_file(manifest))
        ),
    )
    dump(
        predroot / "run_summary.json",
        dict(status="completed", processed_images=1, requested_images=1),
    )
    args = argparse.Namespace(
        manifest=manifest,
        predictions=predroot,
        output=tmp_path / "diag",
        reference=None,
    )
    cached(args)
    first = (args.output / "objects.jsonl").read_bytes()
    cached(args)
    assert (args.output / "objects.jsonl").read_bytes() == first
    result = json.loads((args.output / "summary.json").read_text())
    assert result["gt_counts"] == {"covered": 1}
    assert result["metrics_recomputed"]["mask_map"] == 1
    assert sha256_file(path) == before
    assert (
        len(json.loads((args.output / "case_selection.json").read_text())["covered"])
        == 1
    )


def staged_project(tmp_path):
    import shutil

    project = tmp_path / "project"
    (project / "scripts").mkdir(parents=True)
    root = Path(__file__).resolve().parents[1]
    for name in ["module3_grounded_report.py", "module3_grounded.py"]:
        shutil.copy2(root / "scripts" / name, project / "scripts" / name)
    return project


def test_postrun_updates_are_staged_without_changing_live_sources(tmp_path):
    from module3_top3_postrun import stage, install

    project = staged_project(tmp_path)
    entry = project / "scripts/module3_grounded.py"
    before = entry.read_bytes()
    target = tmp_path / "updates"
    stage(project, target)
    assert entry.read_bytes() == before
    install(project, target)
    assert "require_end_to_end(protocol)" in entry.read_text()
    assert (
        "backend_state(root, backend"
        in (project / "scripts/module3_grounded_report.py").read_text()
    )
    install(project, target)


def test_postrun_update_does_not_overwrite_intervening_user_changes(tmp_path):
    from module3_top3_postrun import stage, install

    project = staged_project(tmp_path)
    target = tmp_path / "updates"
    stage(project, target)
    entry = project / "scripts/module3_grounded.py"
    entry.write_text(entry.read_text() + "\n# user change\n")
    with pytest.raises(ValueError, match="Source changed"):
        install(project, target)


def test_actual_staged_evaluator_rejects_oracle_before_scoring(tmp_path):
    import importlib.util
    from module3_top3_postrun import stage

    project = staged_project(tmp_path)
    target = tmp_path / "updates"
    stage(project, target)
    spec = importlib.util.spec_from_file_location(
        "staged_module3_entry", target / "module3_grounded.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    manifest = tmp_path / "data.jsonl"
    manifest.write_text("")
    predictions = tmp_path / "oracle"
    dump(predictions / "run_summary.json", dict(status="completed", requested_images=0))
    dump(
        predictions / "protocol.json",
        dict(gt_boxes_used=True, purpose="gt_box_diagnostic"),
    )
    with pytest.raises(ValueError, match="GT-assisted"):
        module.evaluate(
            argparse.Namespace(
                manifest=manifest,
                predictions=predictions,
                output=tmp_path / "bad_evaluation",
            )
        )
    assert not (tmp_path / "bad_evaluation").exists()


def test_followup_never_installs_updates_when_baseline_failed(tmp_path, monkeypatch):
    import module3_top3_followup as followup

    project = staged_project(tmp_path)
    monkeypatch.chdir(project)
    monkeypatch.setattr(followup, "PROJECT", project)
    root = project / "artifacts/run"
    dump(root / "pipeline.json", dict(status="failed", error="model failed"))
    source = project / "scripts/module3_grounded.py"
    before = source.read_bytes()
    with pytest.raises(RuntimeError, match="Frozen baseline failed"):
        followup.main(
            argparse.Namespace(
                root=root, document_python=Path("/unused"), doc_renderer=Path("/unused")
            )
        )
    assert source.read_bytes() == before
    state = json.loads((root / "phase2/pipeline.json").read_text())
    assert state["status"] == "failed"
    assert not (root / "phase2/installed_updates.json").exists()


def test_oracle_has_diagnostic_format_and_resumes_without_model(tmp_path, monkeypatch):
    import module3_top3_diagnostics as script

    image = tmp_path / "image.png"
    Image.new("RGB", (8, 8), "white").save(image)
    anno = tmp_path / "anno.json"
    anno.write_text("{}")
    raw = dict(
        image_id="validation/one",
        split="validation",
        height=8,
        width=8,
        image_path=str(image),
        annotation_path=str(anno),
        image_sha256=sha256_file(image),
        annotation_sha256=sha256_file(anno),
        objects=[
            dict(category_id=1, bbox=[0, 0, 4, 4], polygons=[[0, 0, 3, 0, 3, 3, 0, 3]])
        ],
    )
    manifest = tmp_path / "dev.jsonl"
    manifest.write_text(json.dumps(raw) + "\n")
    config = tmp_path / "config.json"
    config.write_text("{}")
    constructed = []

    class Model:
        def __init__(self, cfg):
            constructed.append(True)

        def segment(self, image, boxes):
            return np.ones((len(boxes), 8, 8), bool), np.ones(len(boxes)), 0.1

    monkeypatch.setattr(script, "GroundedPredictor", Model)
    monkeypatch.setattr(
        script,
        "run_identity",
        lambda cfg, path, backend: dict(subset_sha256=sha256_file(path)),
    )
    args = argparse.Namespace(
        config=config, manifest=manifest, output=tmp_path / "oracle"
    )
    script.oracle(args)
    script.oracle(args)
    assert len(constructed) == 1
    assert not (args.output / "run_summary.json").exists()
    result = json.loads((args.output / "diagnostic_summary.json").read_text())
    assert result["images"] == 1 and result["objects"] == 1
    assert result["gt_boxes_used"] and result["not_end_to_end"]
    assert result["mean_iou"] == 0.25
    with pytest.raises(ValueError, match="GT-assisted"):
        require_end_to_end(json.loads((args.output / "protocol.json").read_text()))
