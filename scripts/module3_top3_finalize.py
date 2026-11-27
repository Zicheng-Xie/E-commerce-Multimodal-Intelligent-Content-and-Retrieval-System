"""Verify results, rebuild only documents, or publish the exact reviewed report."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from multimodal_ecommerce.grounded_delivery import (
    Delivery,
    NotReady,
    rendered_pages,
    validate_docx,
)
from multimodal_ecommerce.grounded_segmentation import dump
from multimodal_ecommerce.grounded_reporting import read
from multimodal_ecommerce.segmentation import sha256_file

PROJECT = Path(__file__).resolve().parents[1]


def rebuild(delivery, document_python, renderer):
    with delivery.lock():
        verified = delivery.verify()
        assessment = read(delivery.phase / "evidence_assessment.json")
        assessment_sha = (
            sha256_file(delivery.phase / "evidence_assessment.json")
            if assessment
            else None
        )
        if (
            assessment
            and assessment.get("results_fingerprint") != verified["results_fingerprint"]
        ):
            raise ValueError(
                "Evidence assessment is stale; review the changed results first"
            )
        dump(
            delivery.phase / "word_candidate.json",
            dict(
                status="building", results_fingerprint=verified["results_fingerprint"]
            ),
        )
        commands = [
            [str(document_python), str(delivery.builder)],
            [
                str(document_python),
                str(renderer),
                str(delivery.candidate),
                "--output_dir",
                str(delivery.render),
                "--emit_pdf",
            ],
        ]
        env = dict(
            os.environ,
            MODULE3_REPORT_OUTPUT=str(delivery.candidate),
            FONTCONFIG_FILE=str(delivery.work / "build/fonts.conf"),
        )
        with (delivery.phase / "delivery_rebuild.log").open(
            "a", encoding="utf-8"
        ) as log:
            for index, command in enumerate(commands):
                if index == 1:
                    delivery.render.mkdir(parents=True, exist_ok=True)
                    for path in delivery.render.glob("page-*.png"):
                        path.unlink()
                log.write("\nCOMMAND " + json.dumps(command) + "\n")
                log.flush()
                subprocess.run(
                    command,
                    env=env,
                    cwd=delivery.project,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        properties = validate_docx(delivery.candidate)
        pages = rendered_pages(delivery.render)
        after = delivery.verify()
        if after["results_fingerprint"] != verified["results_fingerprint"]:
            raise ValueError("Results changed while rebuilding documents")
        current_assessment = read(delivery.phase / "evidence_assessment.json")
        current_sha = (
            sha256_file(delivery.phase / "evidence_assessment.json")
            if current_assessment
            else None
        )
        if current_sha != assessment_sha:
            raise ValueError("Evidence assessment changed while rebuilding documents")
        status = "awaiting_visual_review" if assessment else "awaiting_evidence_review"
        record = dict(
            status=status,
            candidate=str(delivery.candidate),
            render_directory=str(delivery.render),
            pages=len(pages),
            sha256=sha256_file(delivery.candidate),
            results_fingerprint=verified["results_fingerprint"],
            page_sha256={p.name: sha256_file(p) for p in pages},
            properties=properties,
            assessment_sha256=(
                sha256_file(delivery.phase / "evidence_assessment.json")
                if assessment
                else None
            ),
            built_unix=time.time(),
            not_published=True,
        )
        dump(delivery.phase / "word_candidate.json", record)
        state = read(delivery.phase / "pipeline.json")
        state.update(
            status=status,
            stage=status,
            analysis_status="completed",
            updated_unix=time.time(),
        )
        dump(delivery.phase / "pipeline.json", state)
        return record


def runtime_args(args, phase):
    command = read(phase / "launch.json").get("command", [])

    def find(flag):
        return Path(command[command.index(flag) + 1]) if flag in command else None

    python = args.document_python or find("--document-python")
    renderer = args.doc_renderer or find("--doc-renderer")
    if not python or not renderer:
        raise ValueError(
            "Use the bundled document Python and renderer located by Codex workspace dependencies"
        )
    return python, renderer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["verify", "rebuild", "publish"])
    p.add_argument("--root", type=Path, default=Path("artifacts/module3_grounded_v1"))
    p.add_argument("--review", type=Path)
    p.add_argument("--document-python", type=Path)
    p.add_argument("--doc-renderer", type=Path)
    args = p.parse_args()
    os.chdir(PROJECT)
    delivery = Delivery(PROJECT, args.root)
    try:
        if args.command == "verify":
            result = delivery.verify()
            result.pop("evidence")
        elif args.command == "rebuild":
            result = rebuild(delivery, *runtime_args(args, delivery.phase))
        else:
            if not args.review:
                raise ValueError(
                    "Publish requires a review receipt created after viewing every rendered page"
                )
            result = delivery.publish(args.review)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except NotReady as exc:
        print(json.dumps(dict(status="not_ready", reason=str(exc)), ensure_ascii=False))
        raise SystemExit(2)
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        print(json.dumps(dict(status="failed", reason=str(exc)), ensure_ascii=False))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
