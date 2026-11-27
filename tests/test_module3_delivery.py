"""Synthetic small artifacts exercise delivery; never manufacture real scores."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest

from multimodal_ecommerce.grounded_delivery import (
    Delivery,
    NotReady,
    validate_docx,
    rendered_pages,
)
from multimodal_ecommerce.grounded_segmentation import (
    digest,
    dump,
    save_prediction,
    LEAF_TO_TOP,
)
from multimodal_ecommerce.segmentation import sha256_file
from module3_top3_finalize import rebuild


def toy_docx(path, size="21", font="SimSun", indent="200"):
    path.parent.mkdir(parents=True, exist_ok=True)
    xml = f"""<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:pPr><w:spacing w:line="240" w:lineRule="auto"/><w:ind w:firstLineChars="{indent}"/></w:pPr><w:r><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:eastAsia="{font}"/><w:sz w:val="{size}"/></w:rPr><w:t>合成测试报告</w:t></w:r></w:p></w:body></w:document>"""
    with ZipFile(path, "w") as file:
        file.writestr("word/document.xml", xml.encode())


@pytest.fixture
def ready(tmp_path, monkeypatch):
    project = tmp_path
    root = project / "artifacts/module3_grounded_v1"
    phase = root / "phase2"
    data = project / "data/module3_grounded_official_v1"
    d = Delivery(project, root, expected=(2, 1))
    monkeypatch.setattr(d, "_models", lambda: None)
    data.mkdir(parents=True)
    sets = {}
    for name, n in [("formal", 2), ("development", 1)]:
        rows = []
        for i in range(n):
            image = tmp_path / f"{name}-{i}.png"
            Image.new("RGB", (8, 8), "white").save(image)
            anno = tmp_path / f"{name}-{i}.json"
            anno.write_text("{}")
            rows.append(
                dict(
                    image_id=f"validation/{name}-{i}",
                    split="validation",
                    image_path=str(image),
                    annotation_path=str(anno),
                    image_sha256=sha256_file(image),
                    annotation_sha256=sha256_file(anno),
                    objects=[dict(category_id=1)],
                )
            )
        sets[name] = rows
        (data / (name + ".jsonl")).write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
    dump(
        data / "manifest.json",
        dict(
            files={
                name + ".jsonl": sha256_file(data / (name + ".jsonl")) for name in sets
            }
        ),
    )

    def run(folder, rows, manifest, oracle=False):
        identity = dict(
            subset_sha256=sha256_file(manifest),
            config={"test": True},
            models={"test": "synthetic"},
            prompt="shirt.",
            taxonomy={str(k): v for k, v in LEAF_TO_TOP.items()},
            predictor_source_sha256="test",
        )
        protocol = dict(identity=identity)
        if oracle:
            protocol.update(
                purpose="gt_box_diagnostic",
                gt_boxes_used=True,
                gt_classes_used=True,
                not_end_to_end=True,
            )
            protocol["identity_sha256"] = digest(protocol)
        else:
            protocol["identity_sha256"] = digest(identity)
        dump(folder / "protocol.json", protocol)
        hashes = {}
        for row in rows:
            path = folder / "predictions" / (row["image_id"].replace("/", "_") + ".npz")
            path.parent.mkdir(parents=True, exist_ok=True)
            save_prediction(
                path,
                dict(
                    labels=np.array([1]),
                    scores=np.array([0.9]),
                    boxes=np.array([[0, 0, 8, 8]]),
                    masks=np.ones((1, 8, 8), bool),
                ),
                (8, 8),
            )
            hashes[row["image_id"]] = sha256_file(path)
            dump(
                path.with_suffix(".json"),
                dict(
                    identity_sha256=protocol["identity_sha256"],
                    image_sha256=row["image_sha256"],
                    annotation_sha256=row["annotation_sha256"],
                    prediction_sha256=sha256_file(path),
                ),
            )
        if not oracle:
            summary = dict(
                status="completed",
                processed_images=len(rows),
                requested_images=len(rows),
                failed_images=[],
            )
            dump(folder / "run_summary.json", summary)
            dump(folder / "progress.json", summary)
        return protocol, hashes

    def evaluation(folder, count):
        metrics = dict(
            images=count,
            mask_map=1.0,
            mask_ap50=1.0,
            per_class={"1": dict(ap=1.0, ap50=1.0, ground_truth=count)},
        )
        for name in [
            "metrics.json",
            "confusion.json",
            "groups.json",
            "matching_events.json",
            "visual_selection.json",
        ]:
            dump(folder / name, metrics if name == "metrics.json" else {})
        (folder / "cases.html").write_text("synthetic cases")
        return metrics

    def diagnostics(folder, protocol, hashes, metrics):
        result = dict(
            status="completed",
            images=metrics["images"],
            objects=metrics["images"],
            reference_ap_unchanged=True,
            metrics_recomputed=metrics,
        )
        dump(folder / "summary.json", result)
        dump(folder / "prediction_hashes.json", hashes)
        dump(
            folder / "protocol.json",
            dict(
                prediction_identity_sha256=protocol["identity_sha256"],
                manifest_sha256=protocol["identity"]["subset_sha256"],
            ),
        )
        (folder / "visuals").mkdir(exist_ok=True)
        Image.new("RGB", (10, 10), "white").save(folder / "visuals/case.png")
        dump(
            folder / "case_selection.json",
            {"covered": [dict(image="visuals/case.png", image_id="synthetic")]},
        )
        for name in ["objects.jsonl", "per_class.csv", "cases.html"]:
            (folder / name).write_text("synthetic diagnostic")
        return result

    formal = {}
    combined = {}
    for backend in ["legacy", "grounded"]:
        p, h = run(root / (backend + "_formal"), sets["formal"], data / "formal.jsonl")
        m = evaluation(root / (backend + "_evaluation"), 2)
        formal[backend] = diagnostics(phase / (backend + "_diagnostics"), p, h, m)
        combined[backend] = dict(metrics=m)
        dump(
            root / (backend + "_evaluation.receipt.json"),
            dict(status="completed", returncode=0),
        )
    p, h = run(
        phase / "development_run", sets["development"], data / "development.jsonl"
    )
    m = evaluation(phase / "development_evaluation", 1)
    diagnostics(phase / "development_diagnostics", p, h, m)
    run(
        phase / "development_gt_boxes",
        sets["development"],
        data / "development.jsonl",
        oracle=True,
    )
    oracle = dict(status="completed", images=1, objects=1, mean_iou=1.0, mean_dice=1.0)
    dump(phase / "development_gt_boxes/diagnostic_summary.json", oracle)
    dump(root / "pipeline.json", dict(status="completed"))
    dump(
        root / "summary.json",
        dict(status="completed", formal_images=2, models=combined),
    )
    dump(
        phase / "development_evaluate.receipt.json",
        dict(status="completed", returncode=0),
    )
    dump(
        phase / "test_receipt.json",
        dict(status="passed", tests=1, failures=0, errors=0),
    )
    dump(
        phase / "summary.json",
        dict(
            analysis_status="completed",
            formal_images=2,
            development_images=1,
            formal_diagnostics=formal,
            development=dict(end_to_end=m, oracle=oracle),
            test_used=False,
            training_performed=False,
            github_uploaded=False,
        ),
    )
    dump(phase / "pipeline.json", dict(status="awaiting_visual_review"))
    (phase / "progress.md").write_text(
        "# Synthetic fixture\n## 下一轮建议\ninitial suggestion"
    )
    d.builder.parent.mkdir(parents=True)
    d.builder.write_text("# synthetic builder, never executed\n")
    return d


def rendered_candidate(d):
    verified = d.verify()
    assessment = dict(
        results_fingerprint=verified["results_fingerprint"],
        conclusion="合成测试结论",
        basis="synthetic per-class/stage/prediction/case fixture",
    )
    dump(d.phase / "evidence_assessment.json", assessment)
    toy_docx(d.candidate)
    d.render.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (20, 20), "white").save(d.render / "page-1.png")
    record = dict(
        sha256=sha256_file(d.candidate),
        pages=1,
        results_fingerprint=verified["results_fingerprint"],
        page_sha256={"page-1.png": sha256_file(d.render / "page-1.png")},
        assessment_sha256=sha256_file(d.phase / "evidence_assessment.json"),
    )
    dump(d.phase / "word_candidate.json", record)
    review = d.phase / "test_review.json"
    dump(
        review,
        dict(
            status="passed",
            candidate_sha256=record["sha256"],
            results_fingerprint=record["results_fingerprint"],
            page_sha256=record["page_sha256"],
            reviewed_pages=[1],
            results_reviewed=True,
            conclusion=assessment["conclusion"],
            reviewer="synthetic unit test fixture",
        ),
    )
    return review


def test_incomplete_verify_is_read_only(tmp_path):
    d = Delivery(tmp_path, tmp_path / "artifacts/run")
    with pytest.raises(NotReady):
        d.verify()
    assert list(tmp_path.iterdir()) == []


def test_real_artifact_verifier_binds_complete_small_inputs(ready):
    a = ready.verify()
    b = ready.verify()
    assert a["results_fingerprint"] == b["results_fingerprint"]
    assert len(a["evidence"]["predictions"]["grounded"]) == 2


@pytest.mark.parametrize(
    "change",
    [
        "missing_prediction",
        "ap",
        "model_identity",
        "oracle_mixing",
        "failed_receipt",
        "split",
    ],
)
def test_corrupt_artifacts_are_rejected(ready, change):
    d = ready
    if change == "missing_prediction":
        next((d.root / "grounded_formal/predictions").glob("*.npz")).unlink()
    elif change == "ap":
        path = d.root / "grounded_evaluation/metrics.json"
        value = json.loads(path.read_text())
        value["mask_map"] = 0.5
        dump(path, value)
    elif change == "model_identity":
        path = d.phase / "development_run/protocol.json"
        value = json.loads(path.read_text())
        value["identity"]["prompt"] = "dress."
        dump(path, value)
    elif change == "oracle_mixing":
        dump(
            d.phase / "development_gt_boxes/run_summary.json", dict(status="completed")
        )
    elif change == "failed_receipt":
        dump(
            d.root / "grounded_evaluation.receipt.json",
            dict(status="completed", returncode=1),
        )
    else:
        path = d.data / "development.jsonl"
        row = json.loads(path.read_text())
        row["split"] = "test"
        path.write_text(json.dumps(row) + "\n")
    with pytest.raises((ValueError, NotReady)):
        d.verify()


@pytest.mark.parametrize(
    "change",
    [
        "missing_review",
        "not_all_pages",
        "changed_render",
        "changed_data",
        "changed_candidate",
        "no_assessment",
    ],
)
def test_unreviewed_or_stale_reports_cannot_replace_final(ready, change):
    d = ready
    review = rendered_candidate(d)
    d.final.parent.mkdir(parents=True)
    d.final.write_bytes(b"last usable report")
    if change == "missing_review":
        review.unlink()
    elif change == "not_all_pages":
        value = json.loads(review.read_text())
        value["reviewed_pages"] = []
        dump(review, value)
    elif change == "changed_render":
        Image.new("RGB", (20, 20), "black").save(d.render / "page-1.png")
    elif change == "changed_data":
        d.builder.write_text("# changed report source")
    elif change == "changed_candidate":
        d.candidate.write_bytes(b"changed")
    else:
        (d.phase / "evidence_assessment.json").unlink()
    with pytest.raises((ValueError, OSError)):
        d.publish(review)
    assert d.final.read_bytes() == b"last usable report"
    assert not (d.phase / "publication.json").exists()


def test_publication_is_atomic_idempotent_and_keeps_previous(ready):
    d = ready
    review = rendered_candidate(d)
    d.final.parent.mkdir(parents=True)
    d.final.write_bytes(b"previous")
    assert d.publish(review)["status"] == "published"
    first = (d.phase / "publication.json").read_bytes()
    assert d.final.read_bytes() == d.candidate.read_bytes()
    assert d.publish(review)["status"] == "already_published"
    assert (d.phase / "publication.json").read_bytes() == first
    assert len(list((d.phase / "delivery_history").glob("*.docx"))) == 1
    manifest = json.loads((d.phase / "artifact_manifest.json").read_text())
    assert manifest["files"][
        str((d.phase / "progress.md").relative_to(d.project))
    ] == sha256_file(d.phase / "progress.md")
    assert manifest["files"][str(d.final.relative_to(d.project))] == sha256_file(
        d.final
    )
    assert (d.project / "docs/module3_status.md").read_text().count(
        "## 正式报告发布"
    ) == 1


def test_publish_recovers_after_document_commit_interruption(ready, monkeypatch):
    import multimodal_ecommerce.grounded_delivery as module

    d = ready
    review = rendered_candidate(d)
    d.final.parent.mkdir(parents=True)
    d.final.write_bytes(b"previous")
    real_dump = module.dump

    def fail(path, value):
        if Path(path).name == "publication.json":
            raise OSError("simulated interrupted receipt")
        real_dump(path, value)

    monkeypatch.setattr(module, "dump", fail)
    with pytest.raises(OSError):
        d.publish(review)
    assert d.final.read_bytes() == d.candidate.read_bytes()
    monkeypatch.setattr(module, "dump", real_dump)
    assert d.publish(review)["status"] == "published"
    assert len(list((d.phase / "delivery_history").glob("*.docx"))) == 1


def test_document_only_rebuild_cleans_stale_pages_and_runs_no_model(ready, monkeypatch):
    import module3_top3_finalize as cli

    d = ready
    rendered_candidate(d)
    Image.new("RGB", (10, 10)).save(d.render / "page-9.png")
    prediction = next((d.root / "grounded_formal/predictions").glob("*.npz"))
    before = sha256_file(prediction)
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        if "--output_dir" in command:
            assert not (d.render / "page-9.png").exists()
            Image.new("RGB", (20, 20), "white").save(d.render / "page-1.png")
        else:
            toy_docx(d.candidate)

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    result = rebuild(d, Path("/bundled/python"), Path("/bundled/render_docx.py"))
    assert result["pages"] == 1 and len(commands) == 2
    assert all(
        not any("predict" == v or "pytest" == v for v in command)
        for command in commands
    )
    assert sha256_file(prediction) == before


def test_failed_rebuild_preserves_final_and_invalidates_old_candidate(
    ready, monkeypatch
):
    import module3_top3_finalize as cli

    d = ready
    review = rendered_candidate(d)
    d.final.parent.mkdir(parents=True)
    d.final.write_bytes(b"previous")
    monkeypatch.setattr(
        cli.subprocess,
        "run",
        lambda *a, **k: (_ for _ in ()).throw(OSError("render failed")),
    )
    with pytest.raises(OSError):
        rebuild(d, Path("/bundled/python"), Path("/bundled/renderer"))
    with pytest.raises(ValueError):
        d.publish(review)
    assert d.final.read_bytes() == b"previous"


@pytest.mark.parametrize(
    "kwargs", [dict(size="22"), dict(font="Arial"), dict(indent="100")]
)
def test_word_format_contract(tmp_path, kwargs):
    path = tmp_path / "test.docx"
    toy_docx(path, **kwargs)
    with pytest.raises(ValueError):
        validate_docx(path)


def test_noncontiguous_rendered_pages_rejected(tmp_path):
    Image.new("RGB", (10, 10)).save(tmp_path / "page-2.png")
    with pytest.raises(ValueError):
        rendered_pages(tmp_path)


def test_candidate_page_count_cannot_override_rendered_limit(ready):
    d = ready
    review = rendered_candidate(d)
    p = d.phase / "word_candidate.json"
    value = json.loads(p.read_text())
    value["pages"] = 7
    dump(p, value)
    with pytest.raises(ValueError, match="page count"):
        d.publish(review)


def test_missing_selected_case_is_not_publishable(ready):
    d = ready
    (d.phase / "grounded_diagnostics/visuals/case.png").unlink()
    with pytest.raises(ValueError, match="Required artifact missing"):
        d.verify()


def test_assessment_change_during_rebuild_invalidates_candidate(ready, monkeypatch):
    import module3_top3_finalize as cli

    d = ready
    rendered_candidate(d)

    def fake_run(command, **kwargs):
        if "--output_dir" in command:
            Image.new("RGB", (20, 20), "white").save(d.render / "page-1.png")
            path = d.phase / "evidence_assessment.json"
            value = json.loads(path.read_text())
            value["conclusion"] = "modified during build"
            dump(path, value)
        else:
            toy_docx(d.candidate)

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    with pytest.raises(ValueError, match="assessment changed"):
        rebuild(d, Path("/bundled/python"), Path("/bundled/render"))
    assert (
        json.loads((d.phase / "word_candidate.json").read_text())["status"]
        == "building"
    )


def test_publication_waits_for_active_analysis_owner(ready):
    import fcntl

    d = ready
    review = rendered_candidate(d)
    with (d.phase / "pipeline.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(NotReady, match="still owns"):
            d.publish(review)
    assert not d.final.exists()
