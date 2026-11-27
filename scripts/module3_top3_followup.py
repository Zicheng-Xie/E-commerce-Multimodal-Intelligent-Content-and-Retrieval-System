"""Continue the approved top3 mainline after v1 finishes; no training or test.

This controller waits without touching v1's frozen sources. It installs staged
report fixes only after v1 has exited, validates cached AP, runs the fixed106
diagnostics, and renders a Word candidate for the agent's visual review.
"""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from multimodal_ecommerce.grounded_segmentation import dump, iter_rows
from multimodal_ecommerce.grounded_reporting import backend_state, read
from multimodal_ecommerce.segmentation import sha256_file
from module3_top3_postrun import install, stage

PROJECT = Path(__file__).resolve().parents[1]
DATA = Path("data/module3_grounded_official_v1")
SUITES = [
    "test_segmentation.py",
    "test_instance_metrics.py",
    "test_module3_learning.py",
    "test_segmentation_device.py",
    "test_module3_freezing.py",
    "test_instance_confusion.py",
    "test_module3_comparison.py",
    "test_module3_seed_confirmation.py",
    "test_module3_scale_preflight.py",
    "test_module3_scale_training.py",
    "test_module3_scale_seed7.py",
    "test_module3_class3_probe.py",
    "test_module3_epoch_order.py",
    "test_module3_grounded.py",
    "test_module3_top3_diagnostics.py",
]


def main(args):
    os.chdir(PROJECT)
    root = args.root
    out = root / "phase2"
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "pipeline.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = dict(
        status="running",
        stage="waiting_for_frozen_baseline",
        pid=os.getpid(),
        started_unix=time.time(),
        training_performed=False,
        test_used=False,
        github_uploaded=False,
    )
    updates = out / "postrun_updates"
    if not (updates / "manifest.json").exists():
        stage(PROJECT, updates)
    if read(out / "pipeline.json").get("status") == "completed":
        return

    def heartbeat(name):
        state.update(stage=name, updated_unix=time.time())
        progress = read(root / "grounded_formal/progress.json")
        state["formal_completed"] = progress.get(
            "processed_images", progress.get("completed", 0)
        )
        dump(out / "pipeline.json", state)

    def run(name, command, env=None):
        heartbeat(name)
        started = time.time()
        with (out / (name + ".log")).open("a", encoding="utf-8") as log:
            log.write("\nCOMMAND " + json.dumps([str(x) for x in command]) + "\n")
            log.flush()
            child = subprocess.Popen(
                [str(x) for x in command],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, PYTHONPATH="src:scripts", **(env or {})),
            )
            state["child_pid"] = child.pid
            while child.poll() is None:
                heartbeat(name)
                time.sleep(10)
            if child.returncode:
                raise RuntimeError(
                    f"{name} failed ({child.returncode}); inspect its log"
                )
        dump(
            out / (name + ".receipt.json"),
            dict(
                status="completed",
                returncode=0,
                command=[str(x) for x in command],
                started_unix=started,
                completed_unix=time.time(),
            ),
        )

    def python(name, arguments):
        run(name, [sys.executable, *arguments])

    def diagnostic(backend, manifest, predictions, target, reference):
        python(
            backend,
            [
                "scripts/module3_top3_diagnostics.py",
                "cached",
                "--manifest",
                manifest,
                "--predictions",
                predictions,
                "--output",
                target,
                "--reference",
                reference,
            ],
        )

    try:
        # Preserve the live model configuration and all v1 source hashes.
        while read(root / "pipeline.json").get("status") != "completed":
            current = read(root / "pipeline.json")
            if current.get("status") == "failed":
                raise RuntimeError(
                    "Frozen baseline failed; restore/resume that protocol first"
                )
            if current.get("pid"):
                try:
                    os.kill(current["pid"], 0)
                except ProcessLookupError:
                    raise RuntimeError(
                        "Frozen baseline controller exited; resume its unchanged protocol first"
                    )
                except PermissionError:
                    pass  # Process visibility is restricted on some Mac sandboxes.
            heartbeat("waiting_for_frozen_baseline")
            time.sleep(20)
        v1_lock = (root / "pipeline.lock").open("r")
        while True:
            try:
                fcntl.flock(v1_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                heartbeat("waiting_for_baseline_exit")
                time.sleep(2)
        for backend in ["legacy", "grounded"]:
            if backend_state(root, backend)["status"] != "completed":
                raise ValueError("Baseline evaluation is not fully sealed")
        dump(out / "installed_updates.json", install(PROJECT, updates))
        python("refresh_baseline_report", ["scripts/module3_grounded_report.py", root])
        # Keep validation subsets isolated and bind to the original release hashes.
        release = read(DATA / "manifest.json")
        for name in ["formal", "development"]:
            if (
                sha256_file(DATA / (name + ".jsonl"))
                != release["files"][name + ".jsonl"]
            ):
                raise ValueError("Frozen subset changed")
        formal_ids = {r["image_id"] for r in iter_rows(DATA / "formal.jsonl")}
        dev_ids = {r["image_id"] for r in iter_rows(DATA / "development.jsonl")}
        if len(formal_ids) != 5000 or len(dev_ids) != 106 or formal_ids & dev_ids:
            raise ValueError("Development/formal split violation")
        for backend in ["legacy", "grounded"]:
            diagnostic(
                "diagnose_" + backend,
                DATA / "formal.jsonl",
                root / (backend + "_formal"),
                out / (backend + "_diagnostics"),
                root / (backend + "_evaluation/metrics.json"),
            )
        dev = out / "development_run"
        python(
            "development_predict",
            [
                "scripts/module3_grounded.py",
                "predict",
                "--backend",
                "grounded",
                "--manifest",
                DATA / "development.jsonl",
                "--output",
                dev,
            ],
        )
        evaluation = out / "development_evaluation"
        if not (out / "development_evaluate.receipt.json").exists():
            if evaluation.exists():
                evaluation.rename(
                    out / ("development_evaluation.partial." + str(int(time.time())))
                )
            python(
                "development_evaluate",
                [
                    "scripts/module3_grounded.py",
                    "evaluate",
                    "--manifest",
                    DATA / "development.jsonl",
                    "--predictions",
                    dev,
                    "--output",
                    evaluation,
                ],
            )
        diagnostic(
            "diagnose_development",
            DATA / "development.jsonl",
            dev,
            out / "development_diagnostics",
            evaluation / "metrics.json",
        )
        python(
            "development_oracle",
            [
                "scripts/module3_top3_diagnostics.py",
                "oracle",
                "--manifest",
                DATA / "development.jsonl",
                "--output",
                out / "development_gt_boxes",
            ],
        )
        python(
            "regression",
            [
                "-m",
                "pytest",
                *["tests/" + name for name in SUITES],
                "-q",
                "--junitxml",
                out / "tests.xml",
            ],
        )
        tree = ET.parse(out / "tests.xml").getroot()
        tests = dict(
            status="passed",
            tests=len(tree.findall(".//testcase")),
            failures=len(tree.findall(".//failure")),
            errors=len(tree.findall(".//error")),
        )
        if tests["failures"] or tests["errors"]:
            raise ValueError("Regression failures")
        dump(out / "test_receipt.json", tests)
        formal = {
            backend: read(out / (backend + "_diagnostics/summary.json"))
            for backend in ["legacy", "grounded"]
        }
        recommendations = {
            "box_not_covered": "优先进行一轮检测提示覆盖对照，保持HQ-SAM和其他参数不变，观察漏框是否减少。",
            "class_confusion": "优先进行一轮顶层提示与类别消歧对照，保持HQ-SAM及检测阈值不变，重点检查上装与连衣裙的冲突。",
            "mask_below_threshold": "优先检查固定候选框下的轮廓偏移，并结合正确框诊断设计一轮框提示对照；先不启动分割微调。",
            "none": "当前GT阶段覆盖未出现主要缺口，下一轮优先根据重复与其他未匹配预测案例研究候选清理，保持模型和阈值不变。",
        }
        result = dict(
            analysis_status="completed",
            formal_images=5000,
            development_images=106,
            formal_diagnostics=formal,
            development=dict(
                end_to_end=read(evaluation / "metrics.json"),
                oracle=read(out / "development_gt_boxes/diagnostic_summary.json"),
            ),
            recommendation=recommendations[formal["grounded"]["primary_stage"]],
            test_receipt=tests,
            recommendation_basis="largest independent GT-stage deficit; prediction errors reported separately, not proven root cause",
            word_report_status="awaiting_visual_review",
            test_used=False,
            training_performed=False,
            github_uploaded=False,
        )
        dump(out / "summary.json", result)
        publish(root, out, result)
        python(
            "refresh_baseline_report_final",
            ["scripts/module3_grounded_report.py", root],
        )
        # The baseline report writes the canonical status; append phase2 after it.
        append_status(out, result)
        candidate = (
            PROJECT / "ccfa-workfiles/reports/module3-grounded/build/phase2-report.docx"
        )
        run(
            "word_candidate",
            [
                args.document_python,
                "ccfa-workfiles/reports/module3-grounded/source/build_report.py",
            ],
            env={"MODULE3_REPORT_OUTPUT": str(candidate)},
        )
        rendered = (
            PROJECT / "ccfa-workfiles/reports/module3-grounded/build/phase2-render"
        )
        run(
            "word_render",
            [
                args.document_python,
                args.doc_renderer,
                candidate,
                "--output_dir",
                rendered,
                "--emit_pdf",
            ],
            env={
                "FONTCONFIG_FILE": str(
                    PROJECT / "ccfa-workfiles/reports/module3-grounded/build/fonts.conf"
                )
            },
        )
        pages = sorted(rendered.glob("page-*.png"))
        if not 1 <= len(pages) <= 6:
            raise ValueError("Word page limit exceeded")
        with ZipFile(candidate) as file:
            document = ET.fromstring(file.read("word/document.xml"))
            ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
            if {
                e.attrib["{" + ns["w"] + "}val"]
                for e in document.findall(".//w:sz", ns)
            } != {"21"}:
                raise ValueError("Word font size changed")
        dump(
            out / "word_candidate.json",
            dict(
                status="awaiting_visual_review",
                candidate=str(candidate),
                render_directory=str(rendered),
                pages=len(pages),
                sha256=sha256_file(candidate),
                not_published=True,
            ),
        )
        state.update(
            status="awaiting_visual_review",
            analysis_status="completed",
            completed_unix=time.time(),
        )
        heartbeat("awaiting_visual_review")
    except BaseException as exc:
        state.update(
            status="failed",
            failed_stage=state["stage"],
            error_type=type(exc).__name__,
            error=str(exc),
        )
        heartbeat("failed")
        raise


def publish(root, out, result):
    names = {
        "box_not_covered": "框未覆盖",
        "class_confusion": "框覆盖但类别冲突",
        "mask_below_threshold": "同类框覆盖但轮廓未达线",
        "covered": "阶段覆盖通过",
    }
    lines = [
        "# 模块三三大类基线与分阶段诊断",
        "",
        "主线：预训练检测与分割 → 5000图基线 → 找框/类别/轮廓诊断 → 单因素优化建议 → 二级识别。",
        "",
        "正式5000图和开发106图保持隔离；没有训练、test或GitHub上传。",
        "",
        "## 正式5000图同口径结果",
        "",
        "|方案|mask AP|AP50|",
        "|---|---:|---:|",
    ]
    for backend in ["legacy", "grounded"]:
        m = read(root / (backend + "_evaluation/metrics.json"))
        lines.append(f"|{backend}|{m['mask_map']*100:.2f}%|{m['mask_ap50']*100:.2f}%|")
    lines += [
        "",
        "两条实际方案使用各自配置；不是等输入分辨率、阈值或计算量消融。",
        "",
        "## 新链路GT阶段覆盖",
        "",
        "|结果|目标数|",
        "|---|---:|",
    ]
    for key, label in names.items():
        lines.append(
            f"|{label}|{result['formal_diagnostics']['grounded']['gt_counts'].get(key,0)}|"
        )
    lines += [
        "",
        "此表逐GT独立判断，不等于一对一AP；额外预测另分重复、错类重叠和其他未匹配，不全部称背景误检。",
        "",
        "## 106图分离诊断",
        "",
    ]
    d = result["development"]
    e = d["end_to_end"]
    o = d["oracle"]
    lines.append(
        f"端到端AP={e['mask_map']*100:.2f}%，AP50={e['mask_ap50']*100:.2f}%；正确框诊断IoU={o['mean_iou']:.4f}，Dice={o['mean_dice']:.4f}。正确框诊断不是端到端AP，不能把不同指标的差额解释成检测损失。"
    )
    lines += [
        "",
        "## 下一轮建议",
        "",
        result["recommendation"],
        "",
        "该建议依据GT阶段最大缺口，并需结合预测错误案例；不是唯一根因证明，本轮没有自动开展优化。",
        "",
        f"{result['test_receipt']['tests']}项回归通过；缓存重算AP及各类指标与正式原值一致，原预测SHA256未改写。",
        "",
        "[新链路案例](grounded_diagnostics/cases.html) · [旧模型案例](legacy_diagnostics/cases.html) · [开发集诊断](development_diagnostics/cases.html)",
    ]
    (out / "progress.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (out / "comparison.csv").open("w", encoding="utf-8") as file:
        file.write("backend,mask_ap,ap50\n")
        for backend in ["legacy", "grounded"]:
            m = read(root / (backend + "_evaluation/metrics.json"))
            file.write(f"{backend},{m['mask_map']},{m['mask_ap50']}\n")
    files = [
        out / "summary.json",
        out / "progress.md",
        out / "comparison.csv",
        out / "test_receipt.json",
        out / "installed_updates.json",
    ]
    dump(
        out / "artifact_manifest.json",
        dict(
            analysis_status="completed",
            files={str(p): sha256_file(p) for p in files},
            prediction_checksums="all formal prediction hashes checked by resume_record and saved in each backend diagnostic",
            test_used=False,
        ),
    )


def append_status(out, result):
    marker = "\n## 第二阶段 分阶段诊断\n"
    path = Path("docs/module3_status.md")
    s = path.read_text(encoding="utf-8").split(marker)[0]
    s += (
        marker
        + f"\n5000图缓存诊断与106图分离检查已完成，{result['test_receipt']['tests']}项回归通过。\n\n{result['recommendation']}\n\n[完整诊断](../artifacts/module3_grounded_v1/phase2/progress.md)。Word候选已进入生成及渲染流程，发布前须逐页检查。\n"
    )
    path.write_text(s, encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("artifacts/module3_grounded_v1"))
    p.add_argument("--document-python", type=Path, required=True)
    p.add_argument("--doc-renderer", type=Path, required=True)
    main(p.parse_args())
