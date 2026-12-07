"""Fixed semantic case selection and rendering use completed evidence only."""

import numpy as np
from PIL import Image
import pytest

import module3_semantic_v3_cases as cases
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import digest, save_prediction
from multimodal_ecommerce.segmentation import sha256_file


def fixture(tmp_path, *, stage="no_winner"):
    root = tmp_path / "study"
    (root / "catalog").mkdir(parents=True)
    image = tmp_path / "image.png"
    Image.new("RGB", (64, 96), "#d9e3ee").save(image)
    annotation = tmp_path / "annotation.json"
    atomic_json(annotation, dict(offline=True))
    prediction = tmp_path / "native.npz"
    masks = np.zeros((5, 96, 64), dtype=bool)
    for index in range(5):
        masks[index, 10 + index * 5 : 60 + index * 5, 10:45] = True
    values = dict(
        labels=np.array([1, 2, 1, 2, 1]),
        scores=np.array([0.9, 0.8, 0.7, 0.6, 0.5], np.float32),
        masks=masks,
        boxes=np.tile([10, 10, 45, 90], (5, 1)).astype(np.float32),
        is_supplement=np.zeros(5, bool),
    )
    save_prediction(prediction, values, (96, 64))
    record = dict(
        image_id="validation/000001",
        image_path=str(image),
        image_sha256=sha256_file(image),
        prediction_path=str(prediction),
        native_count=5,
        labels=values["labels"].tolist(),
        native_scores=values["scores"].tolist(),
        current_supplements=[[0, 0.85], [1, 0.75], [2, 0.65]],
    )
    source = dict(
        image_id=record["image_id"],
        split="validation",
        image_path=str(image),
        annotation_path=str(annotation),
        annotation_sha256=sha256_file(annotation),
    )
    manifest = tmp_path / "manifest.jsonl"
    write_lines(manifest, [source])
    catalog = root / "catalog/development.jsonl"
    write_lines(catalog, [record])
    atomic_json(
        root / "catalog/development.json",
        dict(
            sha256=sha256_file(catalog),
            identity=dict(manifest_sha256=sha256_file(manifest)),
        ),
    )
    arm = "chosen" if stage != "no_winner" else "expanded_2"
    policy = dict(head="semantic", threshold=0.03, allow_new=True, cap=2)
    identity = dict(arms={arm: policy})
    audits = []
    for index, (kind, decision, old, new) in enumerate(
        (
            ("existing", "supplemental", False, False),
            ("existing", "supplemental", True, False),
            ("existing", "formal", False, False),
            ("new", "formal", False, True),
            ("new", "formal", False, False),
        )
    ):
        audits.append(
            dict(
                native_index=index,
                kind=kind,
                decision=decision,
                correct_before=old,
                correct_after=new,
                baseline_target=0 if old else None,
                candidate_target=0 if new else None,
                margin=-0.1 if decision == "supplemental" else 0.2,
                teacher_label="non_dress" if decision == "supplemental" else "dress",
                reason=(
                    "semantic_non_dress"
                    if decision == "supplemental"
                    else "retain_current"
                ),
                final_score=0.55,
            )
        )
    baseline = dict(
        labels=[1, 2, 1, 2, 1, 3, 3, 3],
        scores=[*record["native_scores"], 0.85, 0.75, 0.65],
    )
    compact = dict(
        labels=baseline["labels"], scores=[*record["native_scores"], 0.65, 0.55, 0.55]
    )
    replay = dict(
        image_id=record["image_id"],
        identity=identity,
        record_sha256=digest(record),
        baseline=baseline,
        arms={arm: dict(audit=audits, compact=compact)},
    )
    stem = "development" if stage == "existing_only" else "development_expanded"
    replay_path = root / (stem + ".replay.jsonl")
    write_lines(replay_path, [replay])
    atomic_json(
        root / (stem + ".json"),
        dict(images=1, identity=identity, replay_sha256=sha256_file(replay_path)),
    )
    atomic_json(root / "expansion_decision.json", dict(diagnostic_ranking=[arm]))
    atomic_json(
        root / "selection.json",
        dict(
            stage=stage,
            name=arm if stage != "no_winner" else None,
            policy=policy if stage != "no_winner" else None,
        ),
    )
    folder = root / "reviews/development"
    folder.mkdir(parents=True)
    for event in audits:
        raw = tmp_path / f"raw_{event['native_index']}.json"
        atomic_json(raw, dict(visible_evidence="同图真实模型证据测试替身"))
        responses = [
            dict(
                garment_type=(
                    "upper_garment"
                    if event["teacher_label"] == "non_dress"
                    else "one_piece_dress"
                ),
                waist_connection="continuous",
                region_complete="yes",
                evidence_cn="可见衣物区域连接。" * 44 + "衣物连续",
            )
        ] * 2
        teacher = dict(
            job=dict(
                image_id=record["image_id"],
                native_index=event["native_index"],
                image_path=str(image),
                image_sha256=sha256_file(image),
                prediction_path=str(prediction),
            ),
            prediction_sha256=sha256_file(prediction),
            label=event["teacher_label"],
            result=dict(
                responses=responses,
                prompts=[dict(receipt_path=str(raw), receipt_sha256=sha256_file(raw))],
            ),
        )
        teacher["content_sha256"] = digest(teacher)
        atomic_json(folder / f"validation_000001_{event['native_index']}.json", teacher)
    return root, manifest, record, replay, values


def write_lines(path, values):
    import json

    path.write_text(
        "".join(json.dumps(value) + "\n" for value in values), encoding="utf-8"
    )


def test_no_winner_uses_expanded_diagnostic_with_all_event_types(tmp_path):
    root, _, _, _, _ = fixture(tmp_path)
    result = cases.collect(root)
    assert result["diagnostic"] is True
    assert result["stem"] == "development_expanded"
    assert result["arm"] == "expanded_2"
    assert {event["category"] for event in result["selected"]} == set(cases.NAMES)
    assert sum(result["available_counts"].values()) == 5
    assert len({(e["image_id"], e["native_index"]) for e in result["selected"]}) == 5


@pytest.mark.parametrize(
    "stage,stem",
    [("expanded", "development_expanded"), ("existing_only", "development")],
)
def test_actual_winner_uses_matching_completed_replay(tmp_path, stage, stem):
    root, _, _, _, _ = fixture(tmp_path, stage=stage)
    result = cases.collect(root)
    assert result["stem"] == stem and result["diagnostic"] is False
    assert result["arm"] == "chosen"


def test_changed_replay_and_catalog_fail_before_render(tmp_path):
    root, _, _, _, _ = fixture(tmp_path)
    replay = root / "development_expanded.replay.jsonl"
    replay.write_text(replay.read_text() + "\n")
    with pytest.raises(ValueError, match="replay differs"):
        cases.collect(root)


def test_geometry_reconstruction_matches_exact_compact_sources(tmp_path):
    _, _, record, replay, values = fixture(tmp_path)
    views = cases._load_views(record, replay, "expanded_2")
    assert np.array_equal(views["candidate"]["masks"][5:], values["masks"][[2, 3, 4]])
    replay["arms"]["expanded_2"]["compact"]["scores"][-1] = 0.1
    with pytest.raises(ValueError, match="compact replay"):
        cases._load_views(record, replay, "expanded_2")


def test_full_mock_replay_renders_evidence_and_diagnostic_index(tmp_path, monkeypatch):
    root, manifest, _, _, values = fixture(tmp_path)
    truth = (np.array([3]), values["masks"][[1]], np.array([[10, 10, 45, 90]]))
    monkeypatch.setattr(cases, "mapped_row", lambda source: source)
    monkeypatch.setattr(cases, "gt_arrays", lambda source: truth)
    result = cases.render(root, manifest=manifest)
    index = read(result)
    assert index["model_forward_calls"] == 0
    assert index["default_changed"] is False
    assert index["diagnostic"] is True
    assert len(index["selected"]) == 5
    assert "未通过自动升级" in result.with_name("index.html").read_text(
        encoding="utf-8"
    )
    for event in index["selected"]:
        path = result.parent / event["filename"]
        assert sha256_file(path) == event["sha256"]
        with Image.open(path) as image:
            assert image.width == 1400 and 920 <= image.height <= 1400


def test_case_budget_is_bounded(tmp_path):
    root, _, _, _, _ = fixture(tmp_path)
    assert len(cases.collect(root, total=2)["selected"]) == 2
    with pytest.raises(ValueError, match="at most twelve"):
        cases.collect(root, total=13)
