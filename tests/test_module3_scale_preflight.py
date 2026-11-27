"""Expansion, isolated validation, resume identity and cost projection contracts."""

import argparse
import json

import pytest
import torch

from module3_config_comparison import main, restore_state, save_state
from module3_scale_benchmark import estimate_seconds, stratified
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.segmentation_subsets import select_ids, validate_subsets


def row(ident, split="train", sha=None):
    return dict(
        image_id=ident,
        split=split,
        image_sha256=sha or ident,
        eligible=True,
        width=512,
        height=512,
        objects=[dict(category_id=c, eligible=True) for c in range(1, 14)],
    )


def test_selection_retains_original_multi_object_rows_and_is_order_independent():
    original = [row("old")]
    metadata = [
        dict(image_id=f"new{i}", counts={c: 1 for c in range(1, 14)}) for i in range(10)
    ]
    ids = select_ids(metadata, original, 5, 2)
    assert ids == select_ids(list(reversed(metadata)), original, 5, 2)
    assert ids[0] == "old" and len(set(ids)) == 5


def test_selection_rejects_missing_coverage_and_too_small_target():
    original = [row("old")]
    with pytest.raises(ValueError, match="Coverage"):
        select_ids([], original, 2, 2)
    with pytest.raises(ValueError):
        select_ids(
            [dict(image_id="new", counts={c: 1 for c in range(1, 14)})], original, 1, 2
        )


def test_subset_validation_rejects_cross_split_bytes_size_and_wrong_labels():
    spec = dict(
        train_images=1,
        validation_images=1,
        min_train_instances=1,
        min_validation_instances=1,
    )
    source = dict(train=[row("t")], validation=[row("v", "validation")])
    validate_subsets(source, spec)
    with pytest.raises(ValueError, match="size"):
        validate_subsets(source, dict(spec, train_images=2))
    source["validation"][0]["image_sha256"] = "t"
    with pytest.raises(ValueError, match="collision"):
        validate_subsets(source, spec)
    source["validation"][0]["image_sha256"] = "v"
    source["train"][0]["objects"][0]["category_id"] = 14
    with pytest.raises(ValueError, match="category"):
        validate_subsets(source, spec)


def test_stratified_samples_include_extremes_and_cover_population():
    rows = []
    for i in range(100):
        r = row(f"train/{i:03}")
        r["width"] = 200 + i * 20
        r["objects"] = r["objects"][: 1 + i % 3]
        rows.append(r)
    a, labels, population, _ = stratified(rows, 50)
    b, _, _, _ = stratified(list(reversed(rows)), 50)
    assert [r["image_id"] for r in a] == [r["image_id"] for r in b]
    assert rows[-1] in a
    assert {labels[r["image_id"]] for r in a} == set(population)
    assert sum(population.values()) == 100


def test_forecast_includes_evaluation_checkpoint_and_safety_factor():
    forecast = estimate_seconds(1000, 106, 9, 0.3, 20, 1)
    assert forecast["updates"] == 9000
    assert forecast["raw_seconds"] == 2889
    assert forecast["planning_seconds"] == pytest.approx(3755.7)


def test_changed_subset_cannot_resume_old_state(tmp_path):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    checkpoint = tmp_path / "state.pt"
    save_state(checkpoint, model, optimizer, {}, dict(subsets="old"), 0, 0, 0)
    with pytest.raises(ValueError, match="subset"):
        restore_state(checkpoint, model, optimizer, {}, dict(subsets="expanded"))


def test_validate_only_checks_certificate_without_initializing_model(
    tmp_path, monkeypatch, capsys
):
    def write(path, value):
        path.write_text(json.dumps(value))
        return path

    parent = tmp_path / "parent"
    parent.mkdir()
    images = []
    for ident, split in [("t", "train"), ("v", "validation")]:
        image = tmp_path / f"{ident}.jpg"
        image.write_bytes(ident.encode())
        anno = tmp_path / f"{ident}.json"
        anno.write_text("{}")
        r = row(ident, split, sha256_file(image))
        r.update(
            image_path=str(image),
            annotation_path=str(anno),
            annotation_sha256=sha256_file(anno),
        )
        images.append(r)
    source = dict(train=[images[0]], validation=[images[1]])
    subsets = write(tmp_path / "subsets.json", source)
    weights = tmp_path / "weights.pth"
    weights.write_bytes(b"weight")
    identity = dict(
        subsets=sha256_file(subsets), manifest="release", weights=sha256_file(weights)
    )
    write(
        parent / "protocol.json",
        dict(config=dict(seed=42, freeze_policy="eval"), identity=identity),
    )
    spec = dict(
        train_images=1,
        validation_images=1,
        min_train_instances=1,
        min_validation_instances=1,
    )
    certificate = write(
        tmp_path / "manifest.json",
        dict(
            files={"subsets.json": sha256_file(subsets)},
            spec=spec,
            release_manifest_sha256="release",
            parent_subsets_sha256=sha256_file(subsets),
        ),
    )
    config = write(
        tmp_path / "config.json",
        dict(
            budget_seconds=30,
            device="cpu",
            parent=str(parent),
            seed=42,
            subsets=str(subsets),
            weights=str(weights),
            subset_spec=spec,
            subset_manifest=str(certificate),
            regression_subsets=str(subsets),
            cases=[dict(resume_baseline=False)],
        ),
    )

    def forbidden(*args):
        raise AssertionError("validate-only initialized model")

    monkeypatch.setattr("module3_config_comparison.initialize", forbidden)
    args = argparse.Namespace(
        config=config, output=tmp_path / "never-created", validate_only=True
    )
    main(args)
    assert json.loads(capsys.readouterr().out)["training_started"] is False
    assert not args.output.exists()
    tampered = json.loads(certificate.read_text())
    tampered["files"]["subsets.json"] = "changed"
    write(certificate, tampered)
    with pytest.raises(ValueError, match="manifest"):
        main(args)
