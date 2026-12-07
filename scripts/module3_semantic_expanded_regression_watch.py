"""Persist progress and close out this one regression job when it finishes."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from module3_semantic_expanded_regression import ARM, ROOT, ROLES
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.segmentation import sha256_file


def replace_block(path, start, end, body):
    text = path.read_text(encoding="utf-8")
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError("Expected exactly one task-owned status block: " + str(path))
    left, rest = text.split(start, 1)
    _, right = rest.split(end, 1)
    path.write_text(left + start + "\n" + body + "\n" + end + right, encoding="utf-8")


def finish():
    subprocess.run([sys.executable, "scripts/module3_semantic_expanded_regression_audit.py"], check=True)
    summary = read(ROOT / "summary.json")
    if not summary["all_completed"]:
        raise ValueError("All 6000 regression images must be complete before closeout")
    rows = ["| 已知回归集 | 连衣裙 AP 变化 | AP50 变化 | AP75 变化 | 上下装六项 | 补报精度 |",
            "|---|---:|---:|---:|---|---:|"]
    for role, count in ROLES.items():
        value = summary["cohorts"][role]
        candidate = value["candidate"]
        if not candidate["checks"]["protected_curves_exact"]:
            raise ValueError("Protected curves changed")
        d = candidate["delta_pp"]
        rows.append(f"| 原 {count} 图 | {d['ap']:+.4f} 个百分点 | {d['ap50']:+.4f} 个百分点 | {d['ap75']:+.4f} 个百分点 | 精确一致 | {candidate['supplements']['precision']*100:.2f}% |")
    table = "\n".join(rows)
    body = ("## 当前完成　`expanded_2` 原 5,000／1,000 图回归（2026-12-06 启动）\n\n"
            "已完成原 6,000 张同图回归，配置、清单、提示词、权重和每图两件补报上限保持不变，与 HARD 0.50 父链逐项比较。"
            "两批均为已曝光的已知回归集，不称独立未见验证。\n\n" + table + "\n\n"
            "检测、HQ-SAM 及完整区域语义特征使用哈希校验的缓存；缺失的区域双提示核验真实执行。"
            "正确补回、失去覆盖、撤回正确补报、重复覆盖、未记账补报及耗时和内存见完整报告。"
            "本轮不调参、不重新选型、不自动回滚用户已采用的版本；原精度80%自动条件的未通过记录保留。"
            "官方 test 未使用，未上传 GitHub。"
            "[完整九项对照与收据](../artifacts/module3_semantic_expanded_regression_v1/report.md) · "
            "[结构化指标](../artifacts/module3_semantic_expanded_regression_v1/summary.json)")
    replace_block(Path("docs/module3_status.md"), "<!-- semantic-expanded-regression-status -->",
                  "<!-- /semantic-expanded-regression-status -->", body)
    replace_block(Path("README.md"), "<!-- semantic-expanded-regression-latest -->",
                  "<!-- /semantic-expanded-regression-latest -->",
                  "**当前 `expanded_2` 原 5,000／1,000 图同图回归已完成。** "
                  "固定采用方案与 HARD 0.50 父链比较，上下装六项精确一致；连衣裙实际涨跌、补报与精度取舍见"
                  "[最新完整报告](artifacts/module3_semantic_expanded_regression_v1/report.md)。"
                  "两批均为已知回归，缺失视觉核验真实运行，检测和分割缓存复用另列；未使用 test、未上传 GitHub。")
    path = Path("docs/module3_mainline.md")
    text = path.read_text(encoding="utf-8")
    previous = "2026-12-06 已启动当前 `expanded_2` 的原 5,000／1,000 图已知回归。默认配置和算法不变；本轮复用校验后的检测、掩码及语义特征，真实补齐缺失的双提示区域核验，分别与同图 0.50 父链比较。两批完整指标尚未形成。[运行范围与进度](module3_status.md)"
    replacement = "当前 `expanded_2` 原 5,000／1,000 图已知回归已完成，默认配置和算法不变；上下装六项精确一致，连衣裙实际指标与补报取舍见[完整同图报告](../artifacts/module3_semantic_expanded_regression_v1/report.md)。本轮真实补齐缺失双提示区域核验，检测、掩码及语义特征复用情况单列。"
    if previous in text:
        path.write_text(text.replace(previous, replacement, 1), encoding="utf-8")
    report_path = ROOT / "report.md"
    report = report_path.read_text(encoding="utf-8")
    header = "## 重复覆盖与撤回诊断"
    if header not in report:
        report += "\n" + header + "\n\n"
        for role, count in ROLES.items():
            value = read(ROOT / f"{role}_diagnostics.json")
            totals = value["overlap_categories"]["candidate"]
            events = value["events"]
            report += (f"原 {count} 图：补报中已有原生连衣裙覆盖的目标 {totals.get('native_dress_already_covers_target',0)} 条，"
                       f"补报之间重复覆盖 {totals.get('duplicate_supplement_target',0)} 条，"
                       f"无连衣裙掩码匹配@0.5 {totals.get('no_dress_mask_match_at_0.5',0)} 条。"
                       f"撤回旧正确补报 {len(events['removed_correct'])} 条，撤回未获记账补报 {len(events['removed_uncredited'])} 条。\n\n")
        report_path.write_text(report, encoding="utf-8")
    files = [ROOT / "report.md", ROOT / "summary.json", Path("docs/module3_status.md"),
             Path("docs/module3_mainline.md"), Path("README.md"), Path(__file__)]
    atomic_json(ROOT / "closeout.json", dict(status="complete", images=sum(ROLES.values()),
        completed_utc=datetime.now(timezone.utc).isoformat(),
        files_sha256={str(p):sha256_file(p) for p in files}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True)
    args = parser.parse_args()
    while True:
        progress = read(ROOT / "progress.json")
        status = dict(updated_utc=datetime.now(timezone.utc).isoformat(),
                      process_pid=args.pid, stage=progress.get("stage"), cohorts={})
        for role in ROLES:
            jobs = read(ROOT / f"{role}_jobs.json")
            folder = Path("artifacts/module3_semantic_tiers_v3/reviews") / role
            completed = sum((folder/(j['image_id'].replace('/','_')+'_'+str(j['native_index'])+'.json')).exists() for j in jobs)
            status["cohorts"][role] = dict(teacher_regions=len(jobs), completed_regions=completed,
                                             evaluation_complete=(ROOT/f"{role}.json").exists())
        if progress.get("status") == "complete":
            finish()
            status["status"] = "complete"
            atomic_json(ROOT / "live_progress.json", status)
            return
        try:
            os.kill(args.pid, 0)
            status["status"] = "running"
        except ProcessLookupError:
            status["status"] = "stopped_before_completion"
            atomic_json(ROOT / "live_progress.json", status)
            raise RuntimeError("Regression process stopped; inspect run.log and resume the same protocol")
        atomic_json(ROOT / "live_progress.json", status)
        time.sleep(30)


if __name__ == "__main__":
    main()
