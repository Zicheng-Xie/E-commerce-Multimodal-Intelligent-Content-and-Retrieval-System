"""Frozen development-selected dress stability experiment; default stays unchanged."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from module3_grounded_prompt import exclusive
from module3_semantic_expanded_adoption import _release
from module3_semantic_tiers_v3 import immutable, margins
from module3_semantic_v3_data import Data
from module3_semantic_v3_eval import _checks, _compare_rows, _item, _protected, _summarize
from module3_semantic_v3_features import Features
from module3_semantic_v3_review import Reviews
from module3_dress_supplement_tiers import complete_lines, supplements
from multimodal_ecommerce.dress_hard_verifier import compact
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.grounded_segmentation import digest
from multimodal_ecommerce.semantic_stability_policy import stable_partition
from multimodal_ecommerce.segmentation import sha256_file

ROOT = Path("artifacts/module3_semantic_stability_v1")
CONFIG = Path("configs/module3_semantic_stability_v1.json")
SOURCE = Path("artifacts/module3_semantic_tiers_v3")
METRICS = ("ap", "ap50", "ap75")
COUNTS = dict(calibration=1024, development=500, formal=5000, confirmation=1000)


def reference_path(role):
    return (SOURCE / f"{role}_expanded.json" if role in ("calibration", "development")
            else Path("artifacts/module3_semantic_expanded_regression_v1") / f"{role}.json")


def freeze(data):
    config = read(CONFIG)
    release = _release(Path(config["current_release"]))
    if release["policy"] != config["policy"]:
        raise ValueError("Current policy differs from this fixed experiment")
    files = [CONFIG, Path(__file__), Path(config["current_release"]), Path(config["parent_release"]),
             Path("src/multimodal_ecommerce/semantic_stability_policy.py"),
             Path("src/multimodal_ecommerce/dress_quality.py"),
             Path("src/multimodal_ecommerce/dress_protected_study.py"),
             Path("configs/module3_grounded_v1.json"),
             SOURCE / "feature_protocol.json", SOURCE / "models/free.npz"]
    for role in COUNTS:
        data.catalog(role)
        files.extend([data.manifest(role), SOURCE / "catalog" / f"{role}.json",
                      SOURCE / "catalog" / f"{role}.jsonl", SOURCE / f"{role}_features.json",
                      reference_path(role)])
    identity = dict(config=config, input_sha256={str(p):sha256_file(p) for p in files},
                    known_regression_only=True, inference_gt_used=False)
    immutable(ROOT / "protocol.json", identity)
    return config, identity


def evaluate(data, features, role, arms, identity):
    path, replay = ROOT / f"{role}.json", ROOT / f"{role}.replay.jsonl"
    execution = dict(protocol_sha256=digest(identity), arms=arms,
                     frozen_selection_sha256=sha256_file(ROOT/"frozen_candidate.json") if role in ("formal", "confirmation") else None)
    values = margins(data, features, role, identity["config"]["policy"])
    reviewer = Reviews(data, features)
    jobs, _ = reviewer._jobs(role, values, 0, True)
    per_image = {}
    review_hashes = {}
    for job in jobs:
        p = reviewer._path(role, job)
        if not p.exists():
            raise ValueError("Missing real visual evidence; no synthetic substitute allowed")
        v = reviewer._validated(p, job=job)
        if v["teacher_identity"] != _release_cached["teacher_identity"]:
            raise ValueError("Teacher model identity differs")
        per_image.setdefault(job["image_id"], {})[job["native_index"]] = v["result"]
        review_hashes[str(p)] = sha256_file(p)
    immutable(ROOT / f"{role}_review_identity.json", review_hashes)
    execution["review_sha256"] = digest(review_hashes)
    if path.exists():
        result = read(path)
        if result["identity"] != execution or result["replay_sha256"] != sha256_file(replay):
            raise ValueError("Completed stability evaluation identity changed")
        return result
    rows = complete_lines(replay)
    lookup = {row["image_id"]:row for row in data.rows(role)}
    started = time.perf_counter()
    with replay.open("a", encoding="utf-8") as stream:
        for index, record in enumerate(data.records(role)):
            if index < len(rows):
                if rows[index]["image_id"] != record["image_id"] or rows[index]["identity"] != execution:
                    raise ValueError("Resumed row identity differs")
                continue
            _, _, current, _, _, _, _ = data.load(role, lookup[record["image_id"]])
            item = _item(record)
            row = dict(image_id=item.image_id, identity=execution,
                       baseline=compact(item, supplements(current)),
                       baseline_counts=dict(predicted=len(supplements(current)),
                                            correct=0, false_positives=0, lost_correct=0,
                                            net_new_targets=0,new_accepted=0,new_correct=0,
                                            removed=0,removed_false=0,removed_correct=0), arms={})
            from multimodal_ecommerce.dress_hard_verifier import credit
            correct = len(credit(item, supplements(current)))
            row["baseline_counts"].update(correct=correct, false_positives=len(supplements(current))-correct)
            verdicts = per_image.get(item.image_id, {})
            for arm in arms:
                formal, _, audit = stable_partition(current, item.ids, values[item.image_id],
                                                    verdicts, record["raw_supplement_scores"], arm)
                counts = _compare_rows(item, current, formal, audit)
                row["arms"][arm] = dict(compact=compact(item, supplements(formal)),
                    counts=counts, protected_exact=_protected(current, formal), teacher_failures=0, audit=audit)
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"))+"\n")
            stream.flush()
            rows.append(row)
            if (index+1)%100 == 0:
                print("STABILITY_EVAL", role, index+1, flush=True)
    if len(rows) != COUNTS[role]:
        raise ValueError("Incomplete official original cohort")
    baseline = _summarize(rows)
    reference = read(reference_path(role))
    if baseline["curves"] != reference["baseline"]["curves"]:
        raise ValueError("Parent control differs from frozen regression")
    candidates = {}
    for arm in arms:
        value = _summarize(rows, arm)
        candidates[arm] = dict(value, **_checks(baseline, value, allow_new=True))
    result = dict(identity=execution, role=role, images=len(rows), baseline=baseline,
        expanded_2_reference=reference["candidates"]["expanded_2"], candidates=candidates,
        replay_sha256=sha256_file(replay), seconds=time.perf_counter()-started,
        actual_model_calls=0, verified_cache_replay=True, default_changed=False)
    atomic_json(path, result)
    print("STABILITY_DONE", role, {a:c["delta_pp"] for a,c in candidates.items()}, flush=True)
    return result


def choose(results, arms):
    candidates = {}
    for arm in arms:
        values = [r["candidates"][arm] for r in results]
        checks = dict(
            all_metrics_not_below_parent=all(all(d>=0 for d in v["delta_pp"].values()) for v in values),
            protected_exact=all(v["checks"]["protected_arrays_exact"] and v["checks"]["protected_curves_exact"] for v in values),
            no_correct_targets_lost=all(v["supplements"]["lost_correct"]==0 for v in values),
            precision_not_below_expanded=all(v["supplements"]["precision"]>=r["expanded_2_reference"]["supplements"]["precision"] for r,v in zip(results,values,strict=True)),
        )
        score = [min(v["delta_pp"]["ap"] for v in values),sum(v["delta_pp"]["ap"] for v in values),-arms.index(arm)]
        candidates[arm] = dict(checks=checks, eligible=all(checks.values()), score=score)
    available = [a for a in arms if candidates[a]["eligible"]] or list(arms)
    selected = max(available, key=lambda a:candidates[a]["score"])
    return dict(selected=selected, candidates=candidates,
                upgrade_selection_passed=candidates[selected]["eligible"],
                regression_roles_not_used_for_selection=True,
                protocol_sha256=sha256_file(ROOT/"protocol.json"))


def report():
    selected = read(ROOT/"frozen_candidate.json")
    lines = ["# 连衣裙统一稳定规则实验", "",
             "当前 expanded_2 主线保持不变。只在原训练内1,024图校准和500图开发集选择规则，冻结一个候选后在原5,000与1,000图同图回归。两批回归均已曝光，本轮结果不是独立未见验证。",
             "仅复用校验后的真实检测、分割、语义特征及完整双提示回答，无新增大模型调用。", "",
             "五组固定对照均保留父链全部原始实例、分数和顺序，补报总上限2件；三组分别使用类型一致、两次轮廓完整、再要求两次腰部连续。另两组分别在类型一致和完整规则下，把新增补报分数乘0.1，放入低于父链0.125分数下界的保守排序带。该分数仅表示排序优先级，不是校准后的概率。父链下界不满足时暂停新增补报；不改父链评分。", "",
             f"冻结方案：`{selected['selected']}`；校准/开发筛选通过：{selected['upgrade_selection_passed']}。", "",
             "| 数据集 | 方案 | 连衣裙AP | AP50 | AP75 | 补报记账精度 | 失去旧正确目标 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    all_results = {}
    for role, count in COUNTS.items():
        path=ROOT/f"{role}.json"
        if not path.exists():continue
        r=read(path);all_results[role]=r
        for name,value in [("HARD0.50",r["baseline"]),("当前expanded_2",r["expanded_2_reference"]),*r["candidates"].items()]:
            c=value["curves"]["per_class"]["3"];s=value["supplements"]
            lines.append(f"| {role} {count} | {name} | {c['ap']*100:.4f}% | {c['ap50']*100:.4f}% | {c['ap75']*100:.4f}% | {s['precision']*100:.2f}% | {s['lost_correct']} |")
    lines += ["", "## 同图九项指标与两种参照", ""]
    conclusions={}
    for role in ("formal","confirmation"):
        if role not in all_results:continue
        r=all_results[role];candidate=r["candidates"][selected["selected"]]
        deltas={ref:{m:100*(candidate["curves"]["per_class"]["3"][m]-value["curves"]["per_class"]["3"][m]) for m in METRICS} for ref,value in (("parent",r["baseline"]),("expanded_2",r["expanded_2_reference"]))}
        conclusions[role]=dict(delta_pp=deltas,protected_exact=candidate["checks"]["protected_arrays_exact"] and candidate["checks"]["protected_curves_exact"],supplements=candidate["supplements"])
        lines += [f"### {role} {r['images']} 图", "", "| 类别 | 指标 | 父链 | 当前expanded_2 | 冻结候选 |", "|---|---|---:|---:|---:|"]
        for cid,name in (("1","上装"),("2","下装"),("3","连衣裙")):
            for m in METRICS:
                vals=[v["curves"]["per_class"][cid][m]*100 for v in (r["baseline"],r["expanded_2_reference"],candidate)]
                lines.append(f"| {name} | {m.upper()} | {vals[0]:.4f}% | {vals[1]:.4f}% | {vals[2]:.4f}% |")
        lines += ["",f"相对父链三项变化（百分点）：{deltas['parent']}；相对当前expanded_2：{deltas['expanded_2']}。",
                  f"上下装完整曲线和受保护数组精确一致：{conclusions[role]['protected_exact']}。", ""]
    lines += ["## 判读和边界", "",
              "补报记账只统计找到尚未被原生连衣裙覆盖的不同标注目标。未记账包括重复、原生已覆盖与不匹配，不能直接等同标准AP误报。完整预测排序使用原评测器，AP与AP50/AP75分别报告。",
              "没有按评测批次选择版本，没有把不同方案最高分拼接。旧实验未改写，当前默认版本未更改；即使两批改善也不自动发布。若冻结候选仍有退步，如实记录且不继续在同一1,000图调参。", ""]
    (ROOT/"report.md").write_text("\n".join(lines),encoding="utf-8")
    atomic_json(ROOT/"summary.json",dict(selection=selected,regression=conclusions,default_changed=False))


_release_cached = None


def main():
    global _release_cached
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("run","report"))
    args=parser.parse_args();ROOT.mkdir(parents=True,exist_ok=True)
    with exclusive(ROOT):
        if args.command=="report":report();return
        data=Data();features=Features(data)
        try:
            config,identity=freeze(data)
            _release_cached=_release(Path(config["current_release"]))
            results=[evaluate(data,features,role,config["arms"],identity) for role in config["selection_roles"]]
            selection=choose(results,config["arms"])
            immutable(ROOT/"frozen_candidate.json",selection)
            print("STABILITY_FROZEN",selection,flush=True)
            report()
            for role in ("formal","confirmation"):
                evaluate(data,features,role,[selection["selected"]],identity)
                report()
            if any(sha256_file(Path(p))!=h for p,h in identity["input_sha256"].items()):
                raise ValueError("Frozen protocol changed during experiment")
            _release(Path(config["current_release"]))
            atomic_json(ROOT/"completion.json",dict(status="complete",images=sum(COUNTS.values()),
                completed_utc=datetime.now(timezone.utc).isoformat(),actual_model_calls=0,default_changed=False))
        finally:
            features.close();data.close()


if __name__=="__main__":main()
