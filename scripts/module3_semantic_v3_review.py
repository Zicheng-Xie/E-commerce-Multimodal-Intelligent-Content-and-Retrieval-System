"""Resumable image-only teacher reviews for selected and reopened garment regions."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import time
from typing import Any

import numpy as np

from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import digest, load_prediction
from multimodal_ecommerce.semantic_tier_teacher import Teacher, TeacherError
from multimodal_ecommerce.segmentation import sha256_file


def _content(value):
    return {key: item for key, item in value.items() if key != "content_sha256"}


class Reviews:
    """Review model-produced regions while keeping selection metadata out of prompts."""

    def __init__(self, data: Any, features: Any = None):
        self.data, self.features = data, features
        self.root = Path(data.root)

    def _model(self, model):
        if model is not None:
            return model, None
        folder = self.root / "teacher_pilot"
        decision = read(folder / "decision.json")
        model = decision.get("winner")
        if not model or decision.get("status") != "completed":
            raise ValueError(
                "Teacher reviews require a complete frozen model selection"
            )
        if any(
            sha256_file(folder / (name.replace(":", "_") + ".json")) != checksum
            for name, checksum in decision["evidence"].items()
        ):
            raise ValueError("Teacher pilot evidence changed")
        return model, decision["candidates"][model]["identity"]

    def _jobs(self, role, margins, threshold, expansion):
        jobs = []
        images = 0
        for record in self.data.records(role):
            images += 1
            current = {int(index) for index, _ in record["current_supplements"]}
            hard = {int(index) for index in record["hard_probabilities"]}
            candidates = {int(index) for index in record["candidate_ids"]}
            if not hard <= current or not current <= candidates:
                raise ValueError(
                    "Semantic review source links differ from the frozen candidate pool"
                )
            required = set(hard)
            if expansion:
                if margins is None or record["image_id"] not in margins:
                    raise ValueError(
                        "Reopened semantic regions require complete frozen margins"
                    )
                available = {
                    int(index): float(value)
                    for index, value in margins[record["image_id"]].items()
                }
                if not candidates <= available.keys() or not all(
                    np.isfinite(available[i]) for i in candidates
                ):
                    raise ValueError(
                        "Semantic expansion margins are missing or nonfinite"
                    )
                required.update(
                    index
                    for index in candidates - current
                    if available[index] > threshold
                )
            if not required <= candidates:
                raise ValueError(
                    "Teacher requested a region absent from the saved feature pool"
                )
            for index in sorted(required):
                # This is the full model input boundary. No target or GT fields are retained.
                jobs.append(
                    dict(
                        image_id=record["image_id"],
                        image_path=record["image_path"],
                        image_sha256=record["image_sha256"],
                        prediction_path=record["prediction_path"],
                        native_index=index,
                        catalog_record_sha256=digest(record),
                    )
                )
        keys = [(job["image_id"], job["native_index"]) for job in jobs]
        if len(keys) != len(set(keys)):
            raise ValueError("Semantic review jobs repeat a native region")
        return jobs, images

    def _path(self, role, job):
        stem = job["image_id"].replace("/", "_") + "_" + str(job["native_index"])
        return self.root / "reviews" / role / (stem + ".json")

    def _validated(self, path, *, job=None, identity=None):
        value = read(path)
        if value.get("content_sha256") != digest(_content(value)):
            raise ValueError("Stored semantic teacher verdict changed")
        if job is not None and value["job"] != job:
            raise ValueError("Stored semantic review source changed")
        if identity is not None and value["teacher_identity"] != identity:
            raise ValueError("Stored semantic review model or prompt identity changed")
        source = value["job"]
        if sha256_file(Path(source["image_path"])) != source["image_sha256"]:
            raise ValueError("Reviewed image bytes changed")
        if sha256_file(Path(source["prediction_path"])) != value["prediction_sha256"]:
            raise ValueError("Reviewed native prediction bytes changed")
        if value["label"] not in ("dress", "non_dress", "uncertain"):
            raise ValueError("Invalid completed teacher verdict")
        for prompt in value["result"]["prompts"]:
            if (
                prompt["receipt_path"] is None
                or sha256_file(Path(prompt["receipt_path"])) != prompt["receipt_sha256"]
            ):
                raise ValueError("Reviewed raw prompt receipt changed")
        return value

    def collect(
        self,
        role: str,
        model: str | None = None,
        margins_by_image: dict | None = None,
        threshold: float = 0,
        expansion: bool = False,
    ) -> dict:
        """Review all current hard additions and optional positive-margin new regions.

        Args:
            role: Frozen experiment cohort.
            model: Exact model override, or the completed pilot winner.
            margins_by_image: Per-image native-index semantic differences for expansion.
            threshold: Frozen nonnegative semantic expansion gate.
            expansion: Include rejected regions with a strictly higher semantic margin.

        Returns:
            A complete or pending summary, with actual uncertainty separate from failures.
        """
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("Teacher review threshold must be finite and nonnegative")
        model, pilot_identity = self._model(model)
        jobs, images = self._jobs(role, margins_by_image, threshold, expansion)
        folder = self.root / "reviews" / role
        folder.mkdir(parents=True, exist_ok=True)
        teacher = Teacher(model, self.root / "teacher_calls")
        records, errors = [], []
        started = time.perf_counter()
        try:
            identity = teacher.identity
            if pilot_identity is not None and identity != pilot_identity:
                raise ValueError(
                    "Selected teacher differs from the frozen pilot identity"
                )
            feature_protocol = self.root / "feature_protocol.json"
            selection = dict(
                role=role,
                model=model,
                teacher_identity=digest(identity),
                expansion=expansion,
                threshold=float(threshold) if expansion else None,
                jobs_sha256=digest(jobs),
                feature_protocol_sha256=(
                    sha256_file(feature_protocol) if feature_protocol.exists() else None
                ),
                source_sha256=sha256_file(Path(__file__)),
            )
            selection_id = digest(selection)
            summary_path = folder / (
                f"expansion_{selection_id}.json"
                if expansion
                else "existing_summary.json"
            )
            for position, job in enumerate(jobs, 1):
                path = self._path(role, job)
                if path.exists():
                    value = self._validated(path, job=job, identity=identity)
                else:
                    if sha256_file(Path(job["image_path"])) != job["image_sha256"]:
                        raise ValueError("Review image bytes changed")
                    prediction = load_prediction(job["prediction_path"])
                    index = job["native_index"]
                    if (
                        index >= len(prediction["labels"])
                        or prediction["is_supplement"][index]
                    ):
                        raise ValueError(
                            "Teacher review requires a native source region"
                        )
                    value = None
                    attempts = []
                    for attempt in range(1, 4):
                        try:
                            result = teacher.judge(
                                job["image_path"],
                                prediction["masks"][index],
                                prediction["boxes"][index],
                            )
                            value = dict(
                                job=job,
                                teacher_identity=identity,
                                label=result["label"],
                                result=result,
                                prediction_sha256=sha256_file(
                                    Path(job["prediction_path"])
                                ),
                                inference_gt_used=False,
                            )
                            value["content_sha256"] = digest(value)
                            atomic_json(path, value)
                            break
                        except (TeacherError, RuntimeError, OSError) as error:
                            attempts.append(
                                dict(
                                    attempt=attempt,
                                    error_type=type(error).__name__,
                                    error=str(error),
                                )
                            )
                            if attempt < 3:
                                time.sleep(1)
                    if value is None:
                        errors.append(
                            dict(
                                image_id=job["image_id"],
                                native_index=index,
                                attempts=attempts,
                            )
                        )
                        atomic_json(
                            folder / "pending.json",
                            dict(selection=selection, errors=errors),
                        )
                        continue
                records.append(value)
                if position % 10 == 0 or position == len(jobs):
                    print(
                        "SEMANTIC_REVIEW",
                        role,
                        position,
                        "/",
                        len(jobs),
                        value["label"],
                        flush=True,
                    )
            counts = Counter(value["label"] for value in records)
            result = dict(
                selection=selection,
                selection_id=selection_id,
                role=role,
                model=model,
                cohort_images=images,
                jobs=len(jobs),
                completed=len(records),
                errors=errors,
                status=(
                    "complete"
                    if not errors and len(records) == len(jobs)
                    else "pending"
                ),
                labels=dict(counts),
                records_sha256=digest(records),
                summed_teacher_seconds=sum(v["result"]["seconds"] for v in records),
                elapsed_this_resume_seconds=time.perf_counter() - started,
                inference_gt_used=False,
            )
            if summary_path.exists():
                old = read(summary_path)
                stable = (
                    "selection",
                    "selection_id",
                    "jobs",
                    "completed",
                    "status",
                    "records_sha256",
                    "labels",
                )
                if old["status"] == "complete":
                    if any(old[field] != result[field] for field in stable):
                        raise ValueError("Completed semantic-review selection changed")
                    return old
            atomic_json(summary_path, result)
            if not errors:
                atomic_json(
                    folder / "pending.json", dict(selection=selection, errors=[])
                )
            return result
        finally:
            teacher.close()

    def labels(self, role: str) -> dict[tuple[str, int], str]:
        """Return verified completed labels without converting pending work to uncertainty.

        Args:
            role: Frozen experiment cohort.

        Returns:
            Labels keyed by image ID and native source index, only for completed jobs.
        """
        result = {}
        folder = self.root / "reviews" / role
        if not folder.exists():
            return result
        for path in folder.glob("*.json"):
            if (
                path.name == "pending.json"
                or path.name == "existing_summary.json"
                or path.name.startswith("expansion_")
            ):
                continue
            record = self._validated(path)
            key = record["job"]["image_id"], record["job"]["native_index"]
            if key in result:
                raise ValueError("Completed semantic labels repeat a region")
            result[key] = record["label"]
        return result
