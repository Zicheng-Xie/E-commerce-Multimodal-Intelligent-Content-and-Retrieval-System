"""Independent full-mask matching for quality-based image-only joint predictions."""

from pathlib import Path
import json

import numpy as np

from module3_joint_data import load_cache
from module3_semantic_v3_data import Data
from module3_semantic_v3_features import Features
from module3_semantic_v3_review import Reviews
from module3_semantic_v3_eval import _item
from module3_semantic_tiers_v3 import margins
from multimodal_ecommerce.dress_hard_verifier import credit
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_joint_quality import load_quality, predict_quality
from multimodal_ecommerce.dress_joint_runtime import apply_quality
from multimodal_ecommerce.dress_repair import classification_targets
from multimodal_ecommerce.regression_metrics import evaluate_curves
from multimodal_ecommerce.segmentation import sha256_file
from multimodal_ecommerce.grounded_segmentation import digest


def compact_output(record, current, formal, pool):
    """Evaluate chosen masks, not the old mask of a copied source region."""
    old = record["baseline"]
    n = len(current["labels"])
    for key in ("labels", "boxes", "masks"):
        if not np.array_equal(current[key], formal[key][:n]):
            raise ValueError(
                "Parent geometry or class changed; retained coverage cannot be claimed"
            )
    if len(old["labels"]) != n or list(current["labels"]) != old["labels"]:
        raise ValueError("Full parent source identity changed")
    overlaps = list(old["mask_ious"])
    for row in range(n, len(formal["labels"])):
        source = int(formal["linked_baseline_indices"][row])
        matches = [
            j
            for j, i in enumerate(pool["ids"])
            if int(i) == source
            and np.array_equal(pool["masks"][j], formal["masks"][row])
        ]
        if not matches:
            raise ValueError("New chosen mask lacks its own evaluated overlap")
        overlaps.append(pool["mask_ious"][matches[0]].tolist())
    return dict(
        image_id=record["image_id"],
        gt_labels=record["gt_labels"],
        labels=formal["labels"].tolist(),
        scores=formal["scores"].tolist(),
        mask_ious=overlaps,
    )


def protected_arrays(current, formal):
    old = current["labels"] != 3
    new = formal["labels"] != 3
    n = len(current["labels"])
    for name, value in current.items():
        if isinstance(value, np.ndarray) and value.ndim and len(value) == n:
            if not np.array_equal(value[old], formal[name][new]):
                return False
    return True


def recovery_counts(record, current, formal, compact):
    item = _item(record)
    before = [
        (int(current["linked_baseline_indices"][j]), float(current["scores"][j]))
        for j in np.flatnonzero(current["is_supplement"])
    ]
    old_credit = credit(item, before)
    overlaps = np.asarray(compact["mask_ious"], float).reshape(
        len(formal["labels"]), len(item.gt_labels)
    )
    covered = set(
        np.flatnonzero(
            (overlaps[: record["native_count"]][item.labels == 3] >= 0.5).any(axis=0)
        )
    )
    covered.update(old_credit.values())
    correct = 0
    for j in range(len(current["labels"]), len(formal["labels"])):
        if classification_targets(item.gt_labels, overlaps[j : j + 1])[0] != 3:
            continue
        target = int(np.argmax(np.where(item.gt_labels == 3, overlaps[j], -1)))
        if target not in covered:
            covered.add(target)
            correct += 1
    predicted = int(formal["is_supplement"].sum())
    return dict(
        predicted=predicted,
        correct=len(old_credit) + correct,
        false_positives=predicted - len(old_credit) - correct,
        lost_correct=0,
        new_accepted=len(formal["labels"]) - len(current["labels"]),
        new_correct=correct,
    )


def evaluate(root, config, protocol_id, role, arm, checkpoint, thresholds, seed=42):
    root = Path(root)
    if role not in ("calibration", "development", "formal", "confirmation"):
        raise ValueError("Unsupported evaluation role")
    if role in ("formal", "confirmation"):
        frozen = read(root / "frozen_candidate.json")
        if frozen["candidate"] != arm or list(thresholds) != [frozen["threshold"]]:
            raise ValueError("Regression may only evaluate the unique frozen rule")
        if (
            frozen["protocol_id"] != protocol_id
            or seed != 42
            or sha256_file(Path(checkpoint)) != frozen["checkpoint_sha256"]
            or Path(checkpoint).resolve() != Path(frozen["checkpoint"]).resolve()
        ):
            raise ValueError(
                "Regression checkpoint/seed/protocol differs from frozen candidate"
            )
    output = root / "evaluation" / f"{arm}_{role}_{seed}.json"
    identity = dict(
        protocol_id=protocol_id,
        role=role,
        arm=arm,
        seed=seed,
        checkpoint_sha256=sha256_file(Path(checkpoint)),
        thresholds=list(thresholds),
    )
    replay = output.with_suffix(".replay.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    data = Data()
    features = Features(data)
    review = Reviews(data, features)
    try:
        by_image = margins(data, features, role, config["semantic_policy"])
        lookup = {r["image_id"]: r for r in data.rows(role)}
        records = list(data.records(role))
        required = set()
        for record in records:
            oldlinks = {int(i) for i, _ in record["current_supplements"]}
            required.update(
                (record["image_id"], int(i))
                for i in record["candidate_ids"]
                if i not in oldlinks and by_image[record["image_id"]][i] > 0
            )
        labels = {}
        teacher_shas = {}
        expected = read(Path(config["current_release"]))["teacher_identity"]
        jobs, _ = review._jobs(role, by_image, 0, True)
        for job in jobs:
            key = job["image_id"], job["native_index"]
            if key not in required:
                continue
            path = review._path(role, job)
            value = review._validated(path, job=job, identity=expected)
            labels[key] = value["label"]
            teacher_shas[str(path)] = sha256_file(path)
        if set(labels) != required:
            raise ValueError("Required image-only visual evidence is incomplete")
        identity["teacher_records_sha256"] = digest(teacher_shas)
        identity["teacher_labels_sha256"] = digest(
            sorted((i, int(j), v) for (i, j), v in labels.items())
        )
        identity["semantic_margins_sha256"] = digest(by_image)
        # Bind model feature evidence before accepting completed evaluation caches.
        feature_shas = {
            r["image_id"]: load_cache(root, arm, role, r, protocol_id)[1]["sha256"]
            for r in records
        }
        if arm == "C" and role in ("formal", "confirmation"):
            for r in records:
                if (
                    load_cache(root, arm, role, r, protocol_id)[1]["lora_sha256"]
                    != frozen["lora_checkpoint_sha256"]
                ):
                    raise ValueError("Regression features used a different adapter")
        identity["features_sha256"] = digest(feature_shas)
        if output.exists():
            result = read(output)
            if result["identity"] != identity or result["replay_sha256"] != sha256_file(
                replay
            ):
                raise ValueError("Completed joint evaluation cache changed")
            return result
        saved = []
        if replay.exists():
            for line in replay.read_text().splitlines():
                saved.append(json.loads(line))
        model = load_quality(checkpoint)
        with replay.open("a", encoding="utf-8") as stream:
            for index, record in enumerate(records):
                if index < len(saved):
                    if (
                        saved[index]["identity"] != identity
                        or saved[index]["image_id"] != record["image_id"]
                    ):
                        raise ValueError("Resume image/protocol order changed")
                    continue
                pool, _ = load_cache(root, arm, role, record, protocol_id)
                pool["raw_supplement_scores"] = dict(
                    zip(
                        record["candidate_ids"],
                        record["raw_supplement_scores"],
                        strict=True,
                    )
                )
                _, _, current, *_ = data.load(role, lookup[record["image_id"]])
                oldlinks = set(
                    map(
                        int,
                        current["linked_baseline_indices"][current["is_supplement"]],
                    )
                )
                required = {
                    int(i)
                    for i in record["candidate_ids"]
                    if i not in oldlinks and by_image[record["image_id"]][i] > 0
                }
                if not all((record["image_id"], i) in labels for i in required):
                    raise ValueError(
                        "Missing visual review is an engineering failure, not a rejection"
                    )
                teacher = {
                    i: labels.get((record["image_id"], i), "uncertain")
                    for i in record["candidate_ids"]
                }
                quality = predict_quality(model, pool["x"])
                parts = {}
                for threshold in thresholds:
                    formal, side, audit = apply_quality(
                        current,
                        pool,
                        quality,
                        threshold,
                        teacher,
                        by_image[record["image_id"]],
                    )
                    compact = compact_output(record, current, formal, pool)
                    parts[str(threshold)] = dict(
                        compact=compact,
                        counts=recovery_counts(record, current, formal, compact),
                        protected_exact=protected_arrays(current, formal),
                        audit=audit,
                    )
                row = dict(identity=identity, image_id=record["image_id"], parts=parts)
                stream.write(
                    json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
                stream.flush()
                saved.append(row)
                if (index + 1) % 100 == 0:
                    print("JOINT_EVAL", arm, role, seed, index + 1, flush=True)
        if len(saved) != config["counts"][role]:
            raise ValueError("Only complete original cohorts may report metrics")
        results = {}
        for threshold in thresholds:
            values = [r["parts"][str(threshold)] for r in saved]
            keys = values[0]["counts"]
            counts = {k: sum(v["counts"][k] for v in values) for k in keys}
            counts["precision"] = (
                counts["correct"] / counts["predicted"] if counts["predicted"] else 0.0
            )
            results[str(threshold)] = dict(
                curves=evaluate_curves([v["compact"] for v in values], "mask_ious"),
                supplements=counts,
                protected_arrays_exact=all(v["protected_exact"] for v in values),
                images=len(saved),
                role=role,
            )
        result = dict(
            identity=identity,
            results=results,
            replay_sha256=sha256_file(replay),
            actual_model_calls=0,
        )
        atomic_json(output, result)
        return result
    finally:
        features.close()
        data.close()
