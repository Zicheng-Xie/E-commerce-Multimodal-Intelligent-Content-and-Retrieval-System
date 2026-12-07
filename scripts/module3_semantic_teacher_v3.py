"""Run the frozen 64-region local semantic-teacher comparison."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import time

from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import (
    iter_rows,
    load_prediction,
)
from multimodal_ecommerce.semantic_tier_teacher import MODELS, Teacher, TeacherError
from multimodal_ecommerce.segmentation import sha256_file

ROOT = Path("artifacts/module3_semantic_tiers_v3/teacher_pilot")


def validate_jobs(manifest: Path) -> list[dict]:
    """Require exactly the approved balanced training-only region protocol.

    Args:
        manifest: Frozen JSONL of region references and offline scoring labels.

    Returns:
        Sixty-four uniquely identified regions in their frozen manifest order.
    """
    rows = list(iter_rows(manifest))
    counts = Counter()
    identities = set()
    for row in rows:
        required = {
            "image_id",
            "image_path",
            "prediction_path",
            "native_index",
            "gt_label",
        }
        if not required.issubset(row) or not row["image_id"].startswith("train/"):
            raise ValueError("Teacher pilot accepts only official training regions")
        if row.get("split", "train") != "train":
            raise ValueError("Teacher pilot cannot contain validation or test rows")
        label, index = row["gt_label"], row["native_index"]
        if (
            type(label) is not int
            or label not in (1, 2, 3)
            or type(index) is not int
            or index < 0
        ):
            raise ValueError("Teacher pilot label or region index is invalid")
        identity = row["image_id"], index
        if identity in identities:
            raise ValueError("Teacher pilot repeats a region")
        identities.add(identity)
        counts["dress" if label == 3 else "non_dress"] += 1
        for name, field in (
            ("image_path", "image_sha256"),
            ("prediction_path", "prediction_sha256"),
        ):
            path = Path(row[name])
            if not path.is_file() or (field in row and sha256_file(path) != row[field]):
                raise ValueError("Teacher pilot input file changed " + str(path))
    if len(rows) != 64 or counts != {"dress": 32, "non_dress": 32}:
        raise ValueError(
            "Teacher pilot requires 32 dress and 32 clear upper/lower regions"
        )
    return rows


def statistics(rows: list[dict], model: str) -> dict:
    """Summarize the full scoring denominator, uncertainty and resource evidence.

    Args:
        rows: Completed region verdicts with offline GT labels.
        model: Frozen native model name.

    Returns:
        Balanced accuracy over all regions, with uncertainty counted as incorrect.
    """
    counts = Counter()
    memory = []
    for row in rows:
        expected = "dress" if row["gt_label"] == 3 else "non_dress"
        observed = row["result"]["label"]
        counts[expected] += 1
        counts[expected + "_correct"] += observed == expected
        counts["uncertain"] += observed == "uncertain"
        counts["explicit_wrong"] += observed not in (expected, "uncertain")
        for prompt in row["result"]["prompts"]:
            memory.append(prompt["memory"])
    balanced = (
        sum(counts[c + "_correct"] / counts[c] for c in ("dress", "non_dress")) / 2
    )
    return dict(
        model=model,
        images=len(rows),
        counts=dict(counts),
        balanced_accuracy=balanced,
        seconds=sum(r["result"]["seconds"] for r in rows),
        peak_model_resident_bytes=max(
            (m["model_resident_bytes"] for m in memory), default=0
        ),
        peak_observed_ollama_rss_bytes=max(
            (m["ollama_process_rss_bytes"] or 0 for m in memory), default=0
        ),
        memory_observed=bool(memory) and all(m["resident_observed"] for m in memory),
        inference_gt_used=False,
        uncertainty_counted_in_accuracy_denominator=True,
    )


def pilot(manifest: Path, root: Path) -> dict:
    """Run or recover the complete comparison, loading the two models sequentially.

    Args:
        manifest: Balanced, fixed official-training region manifest.
        root: Independent experiment output directory.

    Returns:
        A frozen winning model or an explicit unresolved-engineering status.
    """
    jobs = validate_jobs(manifest)
    root.mkdir(parents=True, exist_ok=True)
    sources = [
        Path(__file__),
        Path("src/multimodal_ecommerce/semantic_tier_teacher.py"),
    ]
    protocol = dict(
        schema_version=1,
        manifest=str(manifest),
        manifest_sha256=sha256_file(manifest),
        sources={str(p): sha256_file(p) for p in sources},
        models=list(MODELS),
        regions=64,
        positive=32,
        negative=32,
        prediction_gt_used=False,
        tie_break=[
            "balanced_accuracy",
            "fewer_explicit_wrong",
            "lower_seconds",
            "model_order",
        ],
    )
    marker = root / "protocol.json"
    if marker.exists() and read(marker) != protocol:
        raise ValueError("Teacher pilot protocol or input manifest changed")
    if not marker.exists():
        atomic_json(marker, protocol)
    results = {}
    failures = []
    start = time.perf_counter()
    for model in MODELS:
        teacher = Teacher(model, root / "cache")
        completed = []
        try:
            identity = teacher.identity
            for position, job in enumerate(jobs, 1):
                pred = load_prediction(Path(job["prediction_path"]))
                idx = job["native_index"]
                if (
                    idx >= len(pred["labels"])
                    or pred.get("is_supplement", [False] * len(pred["labels"]))[idx]
                ):
                    raise ValueError("Teacher pilot source is not a native region")
                try:
                    result = teacher.judge(
                        job["image_path"], pred["masks"][idx], pred["boxes"][idx]
                    )
                except (TeacherError, RuntimeError, OSError) as error:
                    failures.append(
                        dict(
                            model=model,
                            image_id=job["image_id"],
                            native_index=idx,
                            error=str(error),
                            error_type=type(error).__name__,
                        )
                    )
                    atomic_json(
                        root / "progress.json",
                        dict(
                            model=model,
                            completed=len(completed),
                            required=64,
                            failures=failures,
                            status="engineering_failure",
                        ),
                    )
                    raise
                completed.append(
                    dict(
                        image_id=job["image_id"],
                        native_index=idx,
                        gt_label=job["gt_label"],
                        result=result,
                    )
                )
                atomic_json(
                    root / "progress.json",
                    dict(
                        model=model,
                        completed=position,
                        required=64,
                        failures=failures,
                        status="running",
                        elapsed_seconds=time.perf_counter() - start,
                    ),
                )
                print("TEACHER", model, position, "/ 64", result["label"], flush=True)
            summary = dict(
                statistics(completed, model),
                identity=identity,
                protocol_sha256=sha256_file(marker),
                records=completed,
            )
            output = root / (model.replace(":", "_") + ".json")
            if output.exists() and read(output) != summary:
                raise ValueError("Completed teacher pilot result changed on resume")
            if not output.exists():
                atomic_json(output, summary)
            results[model] = summary
        finally:
            teacher.close()
    eligible = [name for name, value in results.items() if value["memory_observed"]]
    order = {model: i for i, model in enumerate(MODELS)}
    winner = (
        max(
            eligible,
            key=lambda name: (
                results[name]["balanced_accuracy"],
                -results[name]["counts"].get("explicit_wrong", 0),
                -results[name]["seconds"],
                -order[name],
            ),
        )
        if eligible
        else None
    )
    decision = dict(
        winner=winner,
        status="completed" if winner else "memory_evidence_missing",
        candidates={
            name: {k: v for k, v in result.items() if k != "records"}
            for name, result in results.items()
        },
        evidence={
            name: sha256_file(root / (name.replace(":", "_") + ".json"))
            for name in MODELS
        },
        protocol_sha256=sha256_file(marker),
        inference_gt_used=False,
    )
    path = root / "decision.json"
    if path.exists() and read(path) != decision:
        raise ValueError("Frozen teacher model selection changed")
    atomic_json(path, decision)
    atomic_json(
        root / "progress.json",
        dict(status=decision["status"], completed=128, required=128, winner=winner),
    )
    print("TEACHER_SELECTED", winner, flush=True)
    return decision


def main() -> None:
    """Run the independent local teacher pilot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("pilot",))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    pilot(args.manifest, args.root)


if __name__ == "__main__":
    main()
