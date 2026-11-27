"""Run the frozen local baseline and publish only observed, complete results.

Re-running this command resumes per-image predictions. It never starts training,
uses test, changes thresholds, or uploads anything.
"""

import argparse
import fcntl
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import importlib.metadata

from multimodal_ecommerce.grounded_segmentation import dump
from multimodal_ecommerce.segmentation import sha256_file
from module3_grounded_report import main as report

PROJECT = Path(__file__).resolve().parents[1]
DATA = Path("data/module3_grounded_official_v1")


def complete(folder, count):
    path = folder / "run_summary.json"
    if not path.exists():
        return False
    value = json.loads(path.read_text())
    return value["status"] == "completed" and value["processed_images"] == count


def main(root):
    os.chdir(PROJECT)
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "pipeline.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ["PYTHONPATH"] = "src:scripts"
    started = time.time()
    state = dict(
        status="running",
        pid=os.getpid(),
        started_unix=started,
        test_used=False,
        training_performed=False,
        github_uploaded=False,
    )
    packages = {}
    for name in [
        "torch",
        "torchvision",
        "transformers",
        "timm",
        "numpy",
        "pillow",
        "safetensors",
    ]:
        packages[name] = importlib.metadata.version(name)
    sources = [
        Path("src/multimodal_ecommerce/grounded_segmentation.py"),
        *sorted(Path("scripts").glob("module3_grounded*.py")),
        Path("configs/module3_grounded_v1.json"),
    ]
    snapshot = root / "source_native"
    snapshot.mkdir(exist_ok=True)
    for source in sources:
        target = snapshot / source
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(source, target)
        elif sha256_file(target) != sha256_file(source):
            raise ValueError("Frozen pipeline source changed: " + str(source))
    dump(
        root / "environment.json",
        dict(
            python=sys.version,
            executable=sys.executable,
            platform=platform.platform(),
            machine=platform.machine(),
            packages=packages,
            device="cpu",
            threads=2,
            source_sha256={str(p): sha256_file(p) for p in sources},
        ),
    )

    def heartbeat(stage):
        state.update(stage=stage, updated_unix=time.time())
        dump(root / "pipeline.json", state)
        report(root)

    def run(stage, arguments):
        heartbeat(stage)
        command = [sys.executable, *arguments]
        stamp = time.time()
        with (root / (stage + ".log")).open("a") as log:
            log.write("\nCOMMAND " + json.dumps(command) + "\n")
            log.flush()
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            state["child_pid"] = child.pid
            while child.poll() is None:
                heartbeat(stage)
                time.sleep(20)
            if child.returncode:
                raise RuntimeError(
                    f"Stage {stage} failed ({child.returncode}); see {stage}.log"
                )
        dump(
            root / (stage + ".receipt.json"),
            dict(
                command=command,
                status="completed",
                started_unix=stamp,
                completed_unix=time.time(),
                returncode=0,
            ),
        )

    def evaluate(backend):
        folder = root / (backend + "_evaluation")
        needed = [
            "metrics.json",
            "confusion.json",
            "groups.json",
            "cases.html",
            "matching_events.json",
        ]
        if all((folder / x).exists() for x in needed):
            if json.loads((folder / "metrics.json").read_text())["images"] == 5000:
                return
        if folder.exists():
            folder.rename(root / (folder.name + ".partial." + str(int(time.time()))))
        run(
            backend + "_evaluation",
            [
                "scripts/module3_grounded.py",
                "evaluate",
                "--manifest",
                str(DATA / "formal.jsonl"),
                "--predictions",
                str(root / (backend + "_formal")),
                "--output",
                str(folder),
            ],
        )

    try:
        native_check = json.loads((root / "native_check.json").read_text())
        if (
            native_check["pixel_difference"] != 0
            or not native_check["all_parameters_frozen"]
        ):
            raise ValueError("Native real-weight parity check has not passed")
        if not complete(root / "grounded_pilot", 30):
            raise ValueError("Complete the native 30-image pilot first")
        # A legacy inference process was already launched during integration.
        # Wait for that exact run rather than start a duplicate or mutate its source.
        legacy = root / "legacy_formal"
        launch_path = root / "legacy.launch.json"
        while not complete(legacy, 5000):
            if not launch_path.exists():
                run(
                    "legacy_formal",
                    [
                        "scripts/module3_grounded.py",
                        "predict",
                        "--backend",
                        "legacy",
                        "--manifest",
                        str(DATA / "formal.jsonl"),
                        "--output",
                        str(legacy),
                    ],
                )
                break
            pid = json.loads(launch_path.read_text())["pid"]
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                raise RuntimeError(
                    "Existing legacy run stopped before completion; inspect its frozen source and log"
                )
            heartbeat("waiting_for_existing_legacy")
            time.sleep(20)
        evaluate("legacy")
        if not complete(root / "grounded_formal", 5000):
            run(
                "grounded_formal",
                [
                    "scripts/module3_grounded.py",
                    "predict",
                    "--backend",
                    "grounded",
                    "--manifest",
                    str(DATA / "formal.jsonl"),
                    "--output",
                    str(root / "grounded_formal"),
                ],
            )
        evaluate("grounded")
        summary = report(root)
        if summary["status"] != "completed":
            raise ValueError("Both same-manifest evaluations must complete")
        state.update(
            status="completed",
            completed_unix=time.time(),
            word_report_status="refresh_and_visual_QA_required",
        )
        heartbeat("completed")
    except BaseException as exc:
        state.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        heartbeat("failed")
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
