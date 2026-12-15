"""Observe one local joint-quality run; no model calls or version selection."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import time

from multimodal_ecommerce.dress_inference import atomic_json, read

ROOT = Path("artifacts/module3_dress_joint_quality_v1")
COUNTS = dict(
    train=2048, calibration=1024, development=500, formal=5000, confirmation=1000
)
TERMINAL = {"complete", "no_development_candidate_passed", "seed_repeat_failed"}


def finish_docs(progress):
    stage = progress["stage"]
    if stage == "complete":
        result = read(ROOT / "regression_acceptance.json")
        detail = (
            f"原5,000／1,000图回归结束，六项历史最高线验收通过：{result['passed']}。"
            f"种子7复验通过：{result.get('seed_repeat_passed', '未记录')}。"
        )
    elif stage == "no_development_candidate_passed":
        detail = (
            "训练／校准对照结束，没有候选通过开发升级条件，未启动5,000／1,000图回归。"
        )
    else:
        detail = "选型候选的种子复验未通过，未启动5,000／1,000图回归。"
    for filename, start, end, link in (
        (
            "README.md",
            "<!-- joint-quality-local -->",
            "<!-- /joint-quality-local -->",
            "artifacts/module3_dress_joint_quality_v1/report.md",
        ),
        (
            "docs/module3_status.md",
            "<!-- joint-quality-local -->",
            "<!-- /joint-quality-local -->",
            "../artifacts/module3_dress_joint_quality_v1/report.md",
        ),
    ):
        path = Path(filename)
        value = path.read_text(encoding="utf-8")
        if value.count(start) != 1 or value.count(end) != 1:
            continue
        left, rest = value.split(start, 1)
        _, right = rest.split(end, 1)
        body = (
            "\n**本机CPU／MPS连衣裙质量与修复实验：阶段结束。** "
            + detail
            + " 默认仍为expanded_2，未自动并入、未使用test、未上传GitHub。"
        )
        body += f" [完整实验记录]({link})\n"
        path.write_text(left + start + body + end + right, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True)
    args = parser.parse_args()
    while True:
        progress = read(ROOT / "progress.json")
        counts = {
            arm: {
                role: dict(
                    completed_images=len(
                        list((ROOT / "features" / arm / role).glob("*.json"))
                    ),
                    expected_images=n,
                )
                for role, n in COUNTS.items()
            }
            for arm in ("A", "B", "C")
        }
        value = dict(
            updated_utc=datetime.now(timezone.utc).isoformat(),
            pid=args.pid,
            progress=progress,
            cohorts=counts,
            seed7_cohorts={
                role: dict(
                    completed_images=len(
                        list((ROOT / "seed7/features/C" / role).glob("*.json"))
                    ),
                    expected_images=COUNTS[role],
                )
                for role in ("train", "calibration", "development")
            },
            disk_free_bytes=shutil.disk_usage(ROOT).free,
            reserve_bytes=25_000_000_000,
            cuda_used=False,
            default_changed=False,
        )
        if progress["stage"] in TERMINAL:
            finish_docs(progress)
            value["status"] = "complete"
            atomic_json(ROOT / "live_progress.json", value)
            return
        try:
            os.kill(args.pid, 0)
            value["status"] = "running"
        except ProcessLookupError:
            value["status"] = "stopped_before_completion"
            atomic_json(ROOT / "live_progress.json", value)
            return
        atomic_json(ROOT / "live_progress.json", value)
        time.sleep(30)


if __name__ == "__main__":
    main()
