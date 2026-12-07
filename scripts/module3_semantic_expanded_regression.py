"""Run the adopted expanded_2 on the original, known 5000/1000 cohorts.

Verified model evidence is reused; missing image-only teacher calls are real.
This audit never selects another policy, changes the default, or opens new data.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import time

from module3_grounded_prompt import exclusive
from module3_semantic_expanded_adoption import _release
from module3_semantic_tiers_v3 import immutable, margins
from module3_semantic_v3_data import Data
from module3_semantic_v3_eval import evaluate_role
from module3_semantic_v3_features import Features
from module3_semantic_v3_review import Reviews
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.segmentation import sha256_file

ROOT = Path("artifacts/module3_semantic_expanded_regression_v1")
MARKER = Path("configs/module3_selected_semantic_tiers.json")
ROLES = {"formal": 5000, "confirmation": 1000}
ARM = "expanded_2"
METRICS = ("ap", "ap50", "ap75")


def scoped_labels(reviewer, role, jobs):
    required = {(job["image_id"], job["native_index"]) for job in jobs}
    labels = reviewer.labels(role)
    if not required <= labels.keys():
        raise RuntimeError("Required real teacher reviews are incomplete")
    return {key: labels[key] for key in sorted(required)}


def prepare(data, features):
    release = _release(MARKER)
    files = [MARKER, Path(__file__), Path(release["baseline_release"]),
             Path(release["adapter_checkpoint"]), data.root / "feature_protocol.json"]
    cohorts = {}
    reviewer = Reviews(data, features)
    ids, hashes = set(), set()
    for role, count in ROLES.items():
        data.catalog(role)
        rows = data.rows(role)
        if len(rows) != count or any(row["split"] != "validation" for row in rows):
            raise ValueError("Only the exact original validation cohorts may run")
        own_ids = {row["image_id"] for row in rows}
        own_hashes = {row["image_sha256"] for row in rows}
        if own_ids & ids or own_hashes & hashes:
            raise ValueError("Regression cohorts overlap")
        ids.update(own_ids)
        hashes.update(own_hashes)
        values = margins(data, features, role, release["policy"])
        jobs, images = reviewer._jobs(role, values, 0, True)
        job_path = ROOT / f"{role}_jobs.json"
        immutable(job_path, jobs)
        manifest = data.manifest(role)
        files += [manifest, job_path, data.root / "catalog" / f"{role}.json",
                  data.root / "catalog" / f"{role}.jsonl",
                  data.root / f"{role}_features.json"]
        cohorts[role] = dict(images=images, teacher_regions=len(jobs),
                             manifest=str(manifest), jobs_sha256=digest(jobs))
    protocol = dict(
        schema_version=1, candidate=ARM, policy=release["policy"], cohorts=cohorts,
        baseline="same-image HARD add=0.50 parent", order=list(ROLES),
        input_sha256={str(path): sha256_file(path) for path in files},
        release_evidence_sha256=release["evidence_sha256"] if "evidence_sha256" in release else None,
        cache_policy="reuse hash-validated geometry/features and identical teacher requests",
        missing_teacher_requests="real local image-only inference, two fixed prompts",
        tuning_allowed=False, default_change_allowed=False,
        cohorts_are_previously_exposed=True, official_test_used=False,
    )
    immutable(ROOT / "protocol.json", protocol)
    return release, protocol


def _prompt_paths(data):
    return {str(path) for path in (data.root / "teacher_calls").rglob("prompt_*.json")
            if not path.name.endswith(".failed.json")}


def run_role(data, features, release, role):
    before_path = ROOT / f"{role}_started.json"
    reviewer = Reviews(data, features)
    values = margins(data, features, role, release["policy"])
    jobs, images = reviewer._jobs(role, values, 0, True)
    if before_path.exists():
        before = read(before_path)
    else:
        before = dict(
            started_utc=datetime.now(timezone.utc).isoformat(),
            cached_review_keys=[(job["image_id"], job["native_index"]) for job in jobs
                                if reviewer._path(role, job).exists()],
            prompt_paths=sorted(_prompt_paths(data)),
        )
        immutable(before_path, before)
    tick = time.perf_counter()
    summary = reviewer.collect(role, margins_by_image=values, threshold=0, expansion=True)
    atomic_json(ROOT / f"{role}_reviews.json", summary)
    if summary["status"] != "complete":
        raise RuntimeError("Pending model failures; rerun the same command to resume")
    labels = scoped_labels(reviewer, role, jobs)
    output_name = os.path.relpath(ROOT / role, data.root)
    if (data.root / output_name).resolve() != (ROOT / role).resolve():
        raise ValueError("Evaluation output must remain in this audit directory")
    result = evaluate_role(data, features, role, {ARM: release["policy"]}, labels,
                           output_name=output_name)
    candidate = result["candidates"][ARM]
    if not candidate["protected_arrays_exact"] or not candidate["checks"]["protected_curves_exact"]:
        raise RuntimeError("Protected upper/lower predictions or curves changed")
    original_prompts = set(before["prompt_paths"])
    new_prompts = {}
    for job in jobs:
        verdict = reviewer._validated(reviewer._path(role, job), job=job)
        for prompt in verdict["result"]["prompts"]:
            path = prompt["receipt_path"]
            if path not in original_prompts:
                new_prompts[path] = read(Path(path))
    memories = [p["memory"] for p in new_prompts.values()]
    receipt = dict(
        role=role, images=images, completed_utc=datetime.now(timezone.utc).isoformat(),
        started_utc=before["started_utc"], elapsed_this_resume_seconds=time.perf_counter()-tick,
        cached_review_regions_at_start=len(before["cached_review_keys"]),
        newly_completed_review_regions=len(jobs)-len(before["cached_review_keys"]),
        actual_new_teacher_prompts=len(new_prompts),
        new_teacher_seconds=sum(p["seconds"] for p in new_prompts.values()),
        model_resident_bytes_max=max((m["model_resident_bytes"] for m in memories), default=0),
        model_vram_bytes_max=max((m["model_vram_bytes"] for m in memories), default=0),
        ollama_process_rss_bytes_max=max((m["ollama_process_rss_bytes"] or 0 for m in memories), default=0),
        python_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        cached_geometry_images=images, cached_semantic_feature_images=images,
        actual_new_groundingdino_calls=0, actual_new_hq_sam_calls=0,
        actual_new_fg_clip_calls=0, prediction_gt_used=False,
        result_sha256=sha256_file(ROOT / f"{role}.json"),
        teacher_summary_sha256=sha256_file(ROOT / f"{role}_reviews.json"),
        default_marker_unchanged=True,
    )
    receipt_path = ROOT / f"{role}_receipt.json"
    if not receipt_path.exists():
        atomic_json(receipt_path, receipt)
    print("EXPANDED_REGRESSION_COMPLETE", json.dumps(dict(
        role=role, delta_pp=candidate["delta_pp"], supplements=candidate["supplements"]
    )), flush=True)
    return result


def report():
    lines = ["# expanded_2 原规模同图回归", "",
             "固定当前已采用方案，与 HARD 0.50 父链对照。两批都是已曝光的已知回归集，不能视为独立未见验证。",
             "本轮复用哈希校验的检测、分割和区域特征，仅补齐缺失的真实视觉语言核验；未调参、未改默认版本。", ""]
    results = {}
    for role, count in ROLES.items():
        path = ROOT / f"{role}.json"
        if not path.exists():
            lines += [f"## {count} 图：尚未完成", ""]
            continue
        result = read(path)
        old, new = result["baseline"], result["candidates"][ARM]
        receipt = read(ROOT / f"{role}_receipt.json")
        results[role] = dict(images=count, baseline=old, candidate=new, receipt=receipt)
        lines += [f"## 原 {count} 图", "",
                  "| 类别 | 指标 | 0.50 父链 | expanded_2 | 变化（百分点） |",
                  "|---|---|---:|---:|---:|"]
        for cid, name in (("1", "上装"), ("2", "下装"), ("3", "连衣裙")):
            a, b = old["curves"]["per_class"][cid], new["curves"]["per_class"][cid]
            for metric in METRICS:
                lines.append(f"| {name} | {metric.upper()} | {a[metric]*100:.4f}% | {b[metric]*100:.4f}% | {(b[metric]-a[metric])*100:+.6f} |")
        lines += ["", "| 补报诊断 | 父链 | expanded_2 |", "|---|---:|---:|"]
        for key, label in (("predicted", "正式补报数"), ("correct", "正确补回目标数"),
                           ("false_positives", "未获独立目标记账的补报数"),
                           ("lost_correct", "失去覆盖的旧正确目标数"),
                           ("new_accepted", "新增补报数"), ("new_correct", "新增且获目标记账的补报数"),
                           ("removed", "撤回补报数"), ("removed_correct", "撤回旧正确补报数")):
            lines.append(f"| {label} | {old['supplements'][key]} | {new['supplements'][key]} |")
        lines += ["", f"上下装受保护数组及完整评测曲线精确一致：{new['checks']['protected_arrays_exact'] and new['checks']['protected_curves_exact']}。",
                  f"补报总记账精度：{new['supplements']['precision']*100:.2f}%。原自动门槛通过：{new['passed']}。",
                  f"新增真实核验请求 {receipt['actual_new_teacher_prompts']} 次，累计请求耗时 {receipt['new_teacher_seconds']/60:.2f} 分钟；检测/分割/语义特征各复用 {count} 图。",
                  f"核验模型驻留最大 {receipt['model_resident_bytes_max']/1024**3:.2f} GiB，Ollama RSS 观测最大 {receipt['ollama_process_rss_bytes_max']/1024**3:.2f} GiB（非整机峰值）。", ""]
    lines += ["## 解释口径", "",
              "AP/AP50/AP75沿用项目实例评测器；补报目标记账要求找回尚未被原生连衣裙覆盖的不同GT。未获记账可包含重复、原生已覆盖及不匹配候选，不能全部解释为非连衣裙，也不是标准AP的FP计数。",
              "逐项报告实际涨跌；旧精度80%规则的未通过记录保留。当前方案此前由用户采用，本轮回归不自动切换或回滚主线。", ""]
    (ROOT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    atomic_json(ROOT / "summary.json", dict(completed=list(results), cohorts=results,
                                              all_completed=len(results)==len(ROLES)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "report"))
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with exclusive(ROOT):
        if args.command == "report":
            report()
            return
        data = Data()
        features = Features(data)
        try:
            release, protocol = prepare(data, features)
            print("EXPANDED_REGRESSION_FROZEN", protocol["cohorts"], flush=True)
            if args.command == "run":
                for role in ROLES:
                    atomic_json(ROOT / "progress.json", dict(stage=role, status="running"))
                    run_role(data, features, release, role)
                    report()
                _release(MARKER)
                if any(sha256_file(Path(p)) != h for p, h in protocol["input_sha256"].items()):
                    raise RuntimeError("Frozen regression inputs changed during execution")
                atomic_json(ROOT / "progress.json", dict(status="complete", images=sum(ROLES.values())))
        finally:
            features.close()
            data.close()


if __name__ == "__main__":
    main()
