"""Seal observed top3 results and publish only the exact reviewed Word candidate.

No model inference, training, or metric recomputation is performed here.
"""

from contextlib import contextmanager
import fcntl
from pathlib import Path
import shutil
import time
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from PIL import Image

from .grounded_diagnostics import require_end_to_end
from .grounded_reporting import backend_state, read
from .grounded_segmentation import (
    LEAF_TO_TOP,
    digest,
    file_bundle_identity,
    iter_rows,
    resume_record,
    verify_input,
    dump,
)
from .segmentation import sha256_file


class NotReady(ValueError):
    """The existing run has not produced the required completed evidence."""


class Delivery:
    def __init__(self, project, root, expected=(5000, 106)):
        self.project = Path(project).absolute()
        self.root = Path(root).absolute()
        self.phase = self.root / "phase2"
        self.expected = expected
        self.data = self.project / "data/module3_grounded_official_v1"
        self.work = self.project / "ccfa-workfiles/reports/module3-grounded"
        self.builder = self.work / "source/build_report.py"
        self.candidate = self.work / "build/phase2-report.docx"
        self.render = self.work / "build/phase2-render"
        self.final = self.project / "docs/reports/模块三预训练分割基线汇报.docx"

    def _resolve(self, path):
        path = Path(path)
        return path if path.is_absolute() else self.project / path

    def verify(self):
        phase = read(self.phase / "summary.json")
        if phase.get("analysis_status") != "completed":
            progress = read(self.root / "grounded_formal/progress.json")
            raise NotReady(
                f"Formal/phase2 analysis is not complete ({progress.get('completed',progress.get('processed_images',0))}/{self.expected[0]})"
            )
        if (
            phase.get("formal_images") != self.expected[0]
            or phase.get("development_images") != self.expected[1]
        ):
            raise ValueError("Unexpected evaluation scope")
        for key in ["test_used", "training_performed", "github_uploaded"]:
            if phase.get(key) is not False:
                raise ValueError("Unexpected experiment boundary: " + key)
        if read(self.root / "pipeline.json").get("status") != "completed":
            raise NotReady("Frozen baseline controller is not complete")
        files = {}

        def bind(path):
            path = self._resolve(path)
            if not path.is_file():
                raise ValueError("Required artifact missing: " + str(path))
            files[str(path.relative_to(self.project))] = sha256_file(path)

        def bind_cases(folder, filename):
            selection = read(folder / filename)
            bind(folder / filename)
            for items in selection.values():
                for item in items:
                    image = (folder / item["image"]).resolve()
                    if (
                        not image.is_relative_to((folder / "visuals").resolve())
                        or image.suffix != ".png"
                    ):
                        raise ValueError("Invalid visual evidence path")
                    bind(image)

        bind(self.data / "manifest.json")
        release = read(self.data / "manifest.json")
        sets = {}
        for name, count in zip(["formal", "development"], self.expected):
            path = self.data / (name + ".jsonl")
            bind(path)
            if sha256_file(path) != release["files"][path.name]:
                raise ValueError("Frozen manifest changed")
            rows = list(iter_rows(path))
            ids = {r["image_id"] for r in rows}
            if (
                len(rows) != count
                or len(ids) != count
                or any(r["split"] != "validation" for r in rows)
            ):
                raise ValueError("Invalid official validation subset")
            sets[name] = rows
        if {r["image_id"] for r in sets["formal"]} & {
            r["image_id"] for r in sets["development"]
        }:
            raise ValueError("Development/formal overlap")
        object_counts = {
            k: sum(len(r["objects"]) for r in rows) for k, rows in sets.items()
        }
        self._models()
        combined = read(self.root / "summary.json")
        if (
            combined.get("status") != "completed"
            or combined.get("formal_images") != self.expected[0]
        ):
            raise NotReady("Combined report is not complete")
        bind(self.root / "summary.json")
        predictions = {}
        for backend in ["legacy", "grounded"]:
            if (
                backend_state(self.root, backend, self.expected[0])["status"]
                != "completed"
            ):
                raise NotReady("Unsealed evaluation: " + backend)
            run = self.root / (backend + "_formal")
            evaluation = self.root / (backend + "_evaluation")
            diag = self.phase / (backend + "_diagnostics")
            metrics = read(evaluation / "metrics.json")
            diagnostics = read(diag / "summary.json")
            if combined["models"][backend].get("metrics") != metrics:
                raise ValueError("Combined report has stale metrics")
            self._check_diagnostics(
                diagnostics, metrics, self.expected[0], object_counts["formal"]
            )
            hashes = self._predictions(
                run, sets["formal"], sha256_file(self.data / "formal.jsonl")
            )
            if hashes != read(diag / "prediction_hashes.json"):
                raise ValueError("Diagnosed predictions changed")
            predictions[backend] = hashes
            protocol = read(diag / "protocol.json")
            if protocol.get("prediction_identity_sha256") != read(
                run / "protocol.json"
            )["identity_sha256"] or protocol.get("manifest_sha256") != sha256_file(
                self.data / "formal.jsonl"
            ):
                raise ValueError("Diagnostic protocol mismatch")
            for path in [
                run / "protocol.json",
                run / "run_summary.json",
                self.root / (backend + "_evaluation.receipt.json"),
            ]:
                bind(path)
            for name in [
                "metrics.json",
                "confusion.json",
                "groups.json",
                "cases.html",
                "matching_events.json",
                "visual_selection.json",
            ]:
                bind(evaluation / name)
            for name in [
                "protocol.json",
                "summary.json",
                "prediction_hashes.json",
                "objects.jsonl",
                "per_class.csv",
                "case_selection.json",
                "cases.html",
            ]:
                bind(diag / name)
            for folder in [evaluation / "visuals", diag / "visuals"]:
                for path in sorted(folder.glob("*.png")):
                    bind(path)
            bind_cases(evaluation, "visual_selection.json")
            bind_cases(diag, "case_selection.json")
            if phase["formal_diagnostics"][backend] != diagnostics:
                raise ValueError("Phase2 embeds stale formal diagnostics")
        dev = self.phase / "development_run"
        evaluation = self.phase / "development_evaluation"
        dev_summary = read(dev / "run_summary.json")
        if (
            dev_summary.get("status") != "completed"
            or dev_summary.get("processed_images") != self.expected[1]
            or dev_summary.get("requested_images") != self.expected[1]
        ):
            raise NotReady("Development prediction incomplete")
        predictions["development"] = self._predictions(
            dev, sets["development"], sha256_file(self.data / "development.jsonl")
        )
        native = read(self.root / "grounded_formal/protocol.json")["identity"]
        dev_identity = read(dev / "protocol.json")["identity"]
        if any(
            dev_identity[k] != native[k]
            for k in [
                "config",
                "models",
                "prompt",
                "taxonomy",
                "predictor_source_sha256",
            ]
        ):
            raise ValueError("Development model differs from the formal baseline")
        metrics = read(evaluation / "metrics.json")
        self._check_diagnostics(
            read(self.phase / "development_diagnostics/summary.json"),
            metrics,
            self.expected[1],
            object_counts["development"],
        )
        if (
            read(self.phase / "development_diagnostics/prediction_hashes.json")
            != predictions["development"]
        ):
            raise ValueError("Development diagnosis refers to different predictions")
        if phase["development"]["end_to_end"] != metrics:
            raise ValueError("Stale development metrics")
        oracle = self.phase / "development_gt_boxes"
        oracle_protocol = read(oracle / "protocol.json")
        oracle_summary = read(oracle / "diagnostic_summary.json")
        if (oracle / "run_summary.json").exists() or not all(
            oracle_protocol.get(k) is True
            for k in ["gt_boxes_used", "gt_classes_used", "not_end_to_end"]
        ):
            raise ValueError("Oracle/end-to-end isolation failed")
        if oracle_protocol.get("purpose") != "gt_box_diagnostic" or oracle_protocol[
            "identity"
        ]["subset_sha256"] != sha256_file(self.data / "development.jsonl"):
            raise ValueError("Oracle manifest mismatch")
        if (
            oracle_summary.get("status") != "completed"
            or oracle_summary.get("images") != self.expected[1]
            or oracle_summary.get("objects") != object_counts["development"]
        ):
            raise NotReady("Oracle incomplete")
        if phase["development"]["oracle"] != oracle_summary:
            raise ValueError("Stale oracle summary")
        oracle_identity = dict(oracle_protocol)
        oracle_identity.pop("identity_sha256")
        if digest(oracle_identity) != oracle_protocol["identity_sha256"]:
            raise ValueError("Oracle identity corrupted")
        predictions["oracle"] = {}
        for row in sets["development"]:
            receipt = resume_record(
                oracle / "predictions", row, oracle_protocol["identity_sha256"]
            )
            if not receipt:
                raise ValueError("Missing oracle receipt")
            predictions["oracle"][row["image_id"]] = receipt["prediction_sha256"]
        tests = read(self.phase / "test_receipt.json")
        if (
            tests.get("status") != "passed"
            or not tests.get("tests")
            or tests.get("failures") != 0
            or tests.get("errors") != 0
        ):
            raise NotReady("Regression has not passed")
        receipt = read(self.phase / "development_evaluate.receipt.json")
        if receipt.get("status") != "completed" or receipt.get("returncode") != 0:
            raise NotReady("Development evaluation not sealed")
        for path in [
            dev / "protocol.json",
            dev / "run_summary.json",
            oracle / "protocol.json",
            oracle / "diagnostic_summary.json",
            self.phase / "summary.json",
            self.phase / "test_receipt.json",
            self.phase / "development_evaluate.receipt.json",
        ]:
            bind(path)
        for name in ["metrics.json", "confusion.json", "groups.json", "cases.html"]:
            bind(evaluation / name)
        bind_cases(evaluation, "visual_selection.json")
        bind_cases(self.phase / "development_diagnostics", "case_selection.json")
        for folder in [dev / "predictions", oracle / "predictions"]:
            for path in sorted(folder.glob("*.json")):
                bind(path)
        bind(self.builder)
        delivery_tests = read(self.phase / "delivery_test_receipt.json")
        if delivery_tests:
            if (
                delivery_tests.get("status") != "passed"
                or delivery_tests.get("failures") != 0
                or delivery_tests.get("errors") != 0
            ):
                raise NotReady("Delivery regression has not passed")
            bind(self.phase / "delivery_test_receipt.json")
        evidence = dict(
            files=files,
            predictions=predictions,
            formal_images=self.expected[0],
            development_images=self.expected[1],
            delivery_source_sha256=sha256_file(Path(__file__)),
        )
        return dict(
            status="ready",
            results_fingerprint=digest(evidence),
            evidence=evidence,
            tests=max(tests["tests"], delivery_tests.get("tests", 0)),
        )

    def _models(self):
        protocol = read(self.root / "grounded_formal/protocol.json")
        cfg = protocol["identity"]["config"]
        if read(self.project / "configs/module3_grounded_v1.json") != cfg:
            raise ValueError("Frozen configuration changed")
        for key in ["dino", "sam"]:
            # Native assets have relative upstream paths; callers use project cwd.
            actual = file_bundle_identity(self._resolve(cfg[key + "_path"]))
            if actual != protocol["identity"]["models"][key]:
                raise ValueError("Model assets changed")
        if (
            sha256_file(
                self.project / "src/multimodal_ecommerce/grounded_segmentation.py"
            )
            != protocol["identity"]["predictor_source_sha256"]
        ):
            raise ValueError("Frozen predictor source changed")
        legacy = read(self.root / "legacy_formal/protocol.json")["identity"]
        if (
            sha256_file(self._resolve(legacy["config"]["legacy_checkpoint"]))
            != legacy["legacy_checkpoint_sha256"]
        ):
            raise ValueError("Historical checkpoint changed")

    def _predictions(self, run, rows, manifest_sha):
        protocol = read(run / "protocol.json")
        require_end_to_end(protocol)
        if protocol["identity"].get("taxonomy") != {
            str(k): v for k, v in LEAF_TO_TOP.items()
        }:
            raise ValueError("Top-level category mapping changed")
        if (
            digest(protocol["identity"]) != protocol["identity_sha256"]
            or protocol["identity"]["subset_sha256"] != manifest_sha
        ):
            raise ValueError("Prediction identity corrupted")
        expected = {r["image_id"].replace("/", "_") + ".npz" for r in rows}
        if {p.name for p in (run / "predictions").glob("*.npz")} != expected:
            raise ValueError("Prediction file coverage mismatch")
        hashes = {}
        for row in rows:
            verify_input(row)
            receipt = resume_record(
                run / "predictions", row, protocol["identity_sha256"]
            )
            if not receipt:
                raise ValueError("Missing committed prediction")
            hashes[row["image_id"]] = receipt["prediction_sha256"]
        return hashes

    @staticmethod
    def _check_diagnostics(diag, metrics, images, objects):
        if (
            diag.get("status") != "completed"
            or diag.get("images") != images
            or diag.get("objects") != objects
        ):
            raise NotReady("Cached diagnostic incomplete")
        if metrics.get("images") != images or not diag.get("reference_ap_unchanged"):
            raise ValueError("Diagnostic reference missing")
        recomputed = diag["metrics_recomputed"]
        for key in ["mask_map", "mask_ap50"]:
            if abs(metrics[key] - recomputed[key]) > 1e-12:
                raise ValueError("AP mismatch")
        if set(metrics["per_class"]) != set(recomputed["per_class"]):
            raise ValueError("Class coverage mismatch")
        for c in metrics["per_class"]:
            for key in ["ap", "ap50", "ground_truth"]:
                if (
                    abs(metrics["per_class"][c][key] - recomputed["per_class"][c][key])
                    > 1e-12
                ):
                    raise ValueError("Per-class AP mismatch")

    @contextmanager
    def lock(self):
        if not self.phase.exists():
            raise NotReady("Phase2 has not started")
        with (
            (self.phase / "pipeline.lock").open("a") as analysis,
            (self.phase / "delivery.lock").open("a") as delivery,
        ):
            try:
                fcntl.flock(analysis, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(delivery, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise NotReady("Analysis/document controller still owns the output")
            yield

    def candidate_record(self, verified):
        record = read(self.phase / "word_candidate.json")
        if record.get("results_fingerprint") != verified["results_fingerprint"]:
            raise ValueError(
                "Candidate is not bound to current results; rebuild documents"
            )
        if record.get("sha256") != sha256_file(self.candidate):
            raise ValueError("Candidate changed since rendering")
        pages = rendered_pages(self.render)
        if record.get("pages") != len(pages):
            raise ValueError("Candidate page count differs from the rendered pages")
        if record.get("page_sha256") != {p.name: sha256_file(p) for p in pages}:
            raise ValueError("Rendered pages changed")
        assessment = read(self.phase / "evidence_assessment.json")
        if (
            not assessment.get("conclusion")
            or assessment.get("results_fingerprint") != verified["results_fingerprint"]
            or not assessment.get("basis")
            or record.get("assessment_sha256")
            != sha256_file(self.phase / "evidence_assessment.json")
        ):
            raise ValueError(
                "Evidence assessment missing, stale, or not included in the candidate"
            )
        validate_docx(self.candidate)
        return record

    def publish(self, review_path):
        with self.lock():
            verified = self.verify()
            candidate = self.candidate_record(verified)
            review = read(review_path)
            if (
                review.get("status") != "passed"
                or review.get("candidate_sha256") != candidate["sha256"]
                or review.get("results_fingerprint") != verified["results_fingerprint"]
                or review.get("page_sha256") != candidate["page_sha256"]
                or review.get("reviewed_pages")
                != list(range(1, candidate["pages"] + 1))
                or review.get("results_reviewed") is not True
                or review.get("conclusion")
                != read(self.phase / "evidence_assessment.json")["conclusion"]
            ):
                raise ValueError(
                    "Exact candidate, evidence and every page must be reviewed"
                )
            published = read(self.phase / "publication.json")
            if (
                published.get("sha256") == candidate["sha256"]
                and published.get("results_fingerprint")
                == verified["results_fingerprint"]
                and self.final.exists()
                and sha256_file(self.final) == candidate["sha256"]
            ):
                self._complete_metadata(published, review["conclusion"])
                return dict(published, status="already_published")
            self.final.parent.mkdir(parents=True, exist_ok=True)
            previous = None
            if self.final.exists() and sha256_file(self.final) != candidate["sha256"]:
                previous = sha256_file(self.final)
                history = self.phase / "delivery_history"
                history.mkdir(exist_ok=True)
                backup = history / (previous + ".docx")
                if not backup.exists():
                    shutil.copy2(self.final, backup)
            dump(
                self.phase / "delivery_transaction.json",
                dict(
                    status="prepared",
                    previous_sha256=previous,
                    candidate_sha256=candidate["sha256"],
                    results_fingerprint=verified["results_fingerprint"],
                ),
            )
            temp = self.final.with_name(self.final.name + ".delivery.tmp")
            shutil.copy2(self.candidate, temp)
            temp.replace(self.final)
            receipt = dict(
                status="published",
                sha256=candidate["sha256"],
                results_fingerprint=verified["results_fingerprint"],
                review_sha256=sha256_file(Path(review_path)),
                pages=candidate["pages"],
                published_unix=time.time(),
                destination=str(self.final),
            )
            dump(self.phase / "publication.json", receipt)
            self._complete_metadata(receipt, review["conclusion"])
            return receipt

    def _complete_metadata(self, receipt, conclusion):
        state = read(self.phase / "pipeline.json")
        state.update(
            status="completed",
            stage="published",
            word_report_status="published",
            updated_unix=time.time(),
        )
        dump(self.phase / "pipeline.json", state)
        dump(
            self.phase / "delivery_transaction.json", dict(receipt, status="committed")
        )
        marker = "\n## 正式报告发布\n"
        path = self.project / "docs/module3_status.md"
        content = (
            path.read_text(encoding="utf-8").split(marker)[0]
            if path.exists()
            else "# 模块三当前进度\n"
        )
        content += (
            marker
            + "\n5000图基线和106图诊断已核验，Word逐页检查后正式发布。工程交付完成不等于业务效果验收。\n\n[Word报告](reports/模块三预训练分割基线汇报.docx) · [诊断报告](../artifacts/module3_grounded_v1/phase2/progress.md)\n"
        )
        path.write_text(content, encoding="utf-8")
        path = self.phase / "progress.md"
        marker = "\n## 复核后的结论\n"
        content = (
            path.read_text(encoding="utf-8").split(marker)[0]
            if path.exists()
            else "# 模块三诊断报告\n"
        )
        content = content.replace("## 下一轮建议", "## 程序初步线索")
        path.write_text(
            content
            + marker
            + "\n"
            + conclusion
            + "\n\nWord已逐页检查并发布；本轮没有启动优化实验。\n",
            encoding="utf-8",
        )
        manifest_path = self.phase / "artifact_manifest.json"
        manifest = read(manifest_path)
        files = manifest.setdefault("files", {})
        for artifact in [
            self.phase / "progress.md",
            self.phase / "publication.json",
            self.project / "docs/module3_status.md",
            self.final,
        ]:
            files[str(artifact.relative_to(self.project))] = sha256_file(artifact)
        manifest.update(
            word_report_status="published",
            publication_sha256=sha256_file(self.phase / "publication.json"),
        )
        dump(manifest_path, manifest)


def rendered_pages(folder):
    folder = Path(folder)
    pages = list(folder.glob("page-*.png"))
    expected = [folder / f"page-{i}.png" for i in range(1, len(pages) + 1)]
    if not 1 <= len(pages) <= 6 or set(pages) != set(expected):
        raise ValueError("Invalid or stale rendered page sequence")
    for path in expected:
        with Image.open(path) as image:
            image.verify()
    return expected


def validate_docx(path):
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    prefix = "{" + ns["w"] + "}"
    with ZipFile(path) as file:
        root = ET.fromstring(file.read("word/document.xml"))
    table_paragraphs = {
        p for table in root.findall(".//w:tbl", ns) for p in table.findall(".//w:p", ns)
    }
    for run in root.findall(".//w:r", ns):
        if not "".join(e.text or "" for e in run.findall("w:t", ns)):
            continue
        size = run.find("w:rPr/w:sz", ns)
        fonts = run.find("w:rPr/w:rFonts", ns)
        if size is None or size.get(prefix + "val") != "21":
            raise ValueError("Visible Word font size must be 10.5pt")
        if fonts is None or any(
            fonts.get(prefix + k) != v
            for k, v in [("ascii", "Arial"), ("hAnsi", "Arial"), ("eastAsia", "SimSun")]
        ):
            raise ValueError("Word fonts must be Arial/SimSun")
    for paragraph in root.findall(".//w:p", ns):
        if not "".join(e.text or "" for e in paragraph.findall(".//w:t", ns)):
            continue
        spacing = paragraph.find("w:pPr/w:spacing", ns)
        if (
            spacing is None
            or spacing.get(prefix + "line") != "240"
            or spacing.get(prefix + "lineRule", "auto") != "auto"
        ):
            raise ValueError("Word paragraphs must use single line spacing")
        style = paragraph.find("w:pPr/w:pStyle", ns)
        alignment = paragraph.find("w:pPr/w:jc", ns)
        if (
            paragraph in table_paragraphs
            or (
                style is not None
                and style.get(prefix + "val")
                in ["Title", "Heading1", "Heading2", "Caption"]
            )
            or (alignment is not None and alignment.get(prefix + "val") == "center")
        ):
            continue
        indent = paragraph.find("w:pPr/w:ind", ns)
        if indent is None or indent.get(prefix + "firstLineChars") != "200":
            raise ValueError("Body first-line indentation must be two characters")
    return dict(
        font_size_pt=10.5,
        chinese_font="SimSun",
        latin_font="Arial",
        line_spacing=1,
        first_line_chars=2,
    )
