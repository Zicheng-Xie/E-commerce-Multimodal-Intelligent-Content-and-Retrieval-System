import json

import pytest

import module3_dress_admission_isolate as isolation
from multimodal_ecommerce.grounded_segmentation import iter_rows


def test_confirmation_excludes_known_ids_and_duplicate_bytes(tmp_path, monkeypatch):
    official = tmp_path / "official.jsonl"

    def row(image_id, sha, split="validation", eligible=True):
        return dict(image_id=image_id, image_sha256=sha, split=split, eligible=eligible)

    inputs = [
        row("known-id", "known-by-original-id"),
        row("duplicate-of-known-id", "known-by-original-id"),
        row("known-hash-alias", "known-by-asset-hash"),
        row("a", "first-allowed"),
        row("a-copy", "first-allowed"),
        row("b", "second-allowed"),
        row("wrong-split", "held-out", split="test"),
        row("not-eligible", "invalid", eligible=False),
    ]
    official.write_text("".join(json.dumps(record) + "\n" for record in inputs))
    monkeypatch.setattr(isolation, "OFFICIAL_VALIDATION", official)
    monkeypatch.setattr(isolation, "COUNT", 2)
    monkeypatch.setattr(isolation, "_exclusions",
                        lambda _: ({"known-id"}, {"known-by-asset-hash"}, {}, {}))
    root = tmp_path / "new"
    frozen = isolation.prepare_confirmation(root)
    path = root / "subsets" / "confirmation.jsonl"
    selected = list(iter_rows(path))
    assert {record["image_sha256"] for record in selected} == {"first-allowed", "second-allowed"}
    assert {record["split"] for record in selected} == {"validation"}
    assert frozen["selection_uses_annotations"] is False
    assert frozen == isolation.prepare_confirmation(root)

    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="confirmation manifest changed"):
        isolation.prepare_confirmation(root)
