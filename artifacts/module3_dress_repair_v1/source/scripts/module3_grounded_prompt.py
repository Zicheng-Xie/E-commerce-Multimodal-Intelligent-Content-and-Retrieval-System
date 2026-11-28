"""Prompt-only local experiment: prepare, resumable run, and evidence report."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
import fcntl
import gc
import html
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from multimodal_ecommerce.grounded_prompt import (
    PromptGroundedPredictor, assert_parity, prompt_spec, select_confirmation,
    select_winner, candidate_gate,
)
from multimodal_ecommerce.grounded_segmentation import (
    ALIASES, TOP_NAMES, digest, dump, iter_rows, dataset_distribution,
    mapped_row, gt_arrays, save_prediction, load_prediction, resume_record,
    run_identity, verify_input,
)
from multimodal_ecommerce.grounded_diagnostics import classify_stages
from multimodal_ecommerce.instance_accumulator import InstanceAccumulator
from multimodal_ecommerce.segmentation import sha256_file
from module3_grounded import evaluate, bbox_overlaps, same_class_matches

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = Path("configs/module3_grounded_prompt_v1.json")
DEFAULT_OUTPUT = Path("artifacts/module3_grounded_prompt_v1")
SOURCES = [Path(__file__).relative_to(PROJECT),
           Path("src/multimodal_ecommerce/grounded_prompt.py"),
           Path("src/multimodal_ecommerce/grounded_segmentation.py"),
           Path("src/multimodal_ecommerce/grounded_diagnostics.py"),
           Path("src/multimodal_ecommerce/instance_accumulator.py"),
           Path("src/multimodal_ecommerce/instance_confusion.py"),
           Path("src/multimodal_ecommerce/segmentation.py"),
           Path("scripts/module3_grounded.py")]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def immutable_json(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError("Frozen file differs: " + str(path))
    else:
        dump(path, value)


def config_at(path):
    cfg = read(path)
    if list(cfg["candidates"]) != ["B0", "B1", "B2"]:
        raise ValueError("Exactly B0/B1/B2 required")
    if cfg["candidates"]["B0"] != [list(x) for x in ALIASES]:
        raise ValueError("B0 must equal historical aliases")
    for aliases in cfg["candidates"].values():
        prompt_spec(aliases)
        if {c for _, c in aliases} != {1, 2, 3}:
            raise ValueError("Prompt lacks top class")
    if cfg["rules"] != dict(minimum_ap_gain=.01, minimum_ap50_gain=0., maximum_class_drop=.02):
        raise ValueError("Selection rules differ from agreed protocol")
    if cfg["confirmation_images"] != 1000 or cfg["selection_namespace"] != "module3-grounded-prompt-v1:":
        raise ValueError("Confirmation protocol changed")
    base = read(cfg["base_config"])
    historical = read(Path(cfg["historical_run"]) / "protocol.json")
    if base != historical["identity"]["config"]:
        raise ValueError("Historical model configuration changed")
    return cfg, base


def check_rows(rows):
    if not rows or any(r["split"] != "validation" for r in rows):
        raise ValueError("Only labelled official validation is allowed")
    if len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate image IDs")
    for row in rows:
        mapped_row(row)
        verify_input(row)


def prepare(config, output):
    cfg, base = config_at(config)
    historical = Path(cfg["historical_data"])
    development = list(iter_rows(historical / "development.jsonl"))
    formal = list(iter_rows(historical / "formal.jsonl"))
    if len(development) != 106 or len(formal) != 5000:
        raise ValueError("Historical subset size changed")
    development_ids, formal_ids = ({r["image_id"] for r in rows} for rows in (development, formal))
    if development_ids & formal_ids:
        raise ValueError("Historical split overlap")
    confirmation = select_confirmation(
        iter_rows(Path(cfg["official_data"]) / "validation.jsonl"),
        development_ids | formal_ids, cfg["confirmation_images"], cfg["selection_namespace"],
    )
    check_rows(development)
    check_rows(confirmation)
    subsets = output / "subsets"
    subsets.mkdir(parents=True, exist_ok=True)
    content = {
        "development.jsonl": (historical / "development.jsonl").read_bytes(),
        "confirmation.jsonl": "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in confirmation).encode(),
    }
    for name, value in content.items():
        target = subsets / name
        if target.exists() and target.read_bytes() != value:
            raise ValueError("Frozen subset differs")
        if not target.exists():
            target.write_bytes(value)
    spec = dict(
        schema_version=1, config=cfg, base_config=base,
        config_sha256=sha256_file(config),
        source_sha256={str(p): sha256_file(p) for p in SOURCES},
        source_manifests={str(p): sha256_file(p) for p in [
            historical/"manifest.json", historical/"formal.jsonl",
            Path(cfg["official_data"])/"manifest.json",
            Path(cfg["historical_run"])/"protocol.json",
            Path(cfg["historical_evaluation"])/"metrics.json",
            Path(cfg["historical_cases"])]},
        files={name: sha256_file(subsets/name) for name in content},
        distributions={"development": dataset_distribution(development),
                       "confirmation": dataset_distribution(confirmation)},
        official_split_unchanged=True, test_used=False, training_performed=False,
        historical_5000_is_unseen=False,
    )
    immutable_json(output / "protocol.json", spec)
    for path in SOURCES + [config]:
        target = output / "source" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(path, target)
        elif sha256_file(path) != sha256_file(target):
            raise ValueError("Frozen source differs")
    print("PREPARED", json.dumps(spec["distributions"]), flush=True)
    return spec


def verify_prepared(config, output):
    cfg, base = config_at(config)
    spec = read(output / "protocol.json")
    if spec["config"] != cfg or spec["base_config"] != base or spec["config_sha256"] != sha256_file(config):
        raise ValueError("Experiment configuration changed")
    for path, value in {**spec["source_sha256"], **spec["source_manifests"]}.items():
        if sha256_file(Path(path)) != value:
            raise ValueError("Frozen experiment dependency changed: " + path)
    for name, value in spec["files"].items():
        if sha256_file(output/"subsets"/name) != value:
            raise ValueError("Frozen subset changed")
    return spec


@contextmanager
def exclusive(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def prediction_identity(spec, manifest, candidate):
    identity = run_identity(spec["base_config"], manifest, "grounded")
    identity.update(prompt=prompt_spec(spec["config"]["candidates"][candidate])[0],
                    aliases=spec["config"]["candidates"][candidate], candidate=candidate,
                    experiment_protocol_sha256=digest(spec),
                    experiment_source_sha256=spec["source_sha256"])
    return identity


def checked_predictions(folder, manifest):
    protocol = read(folder/"protocol.json")
    if digest(protocol["identity"]) != protocol["identity_sha256"]:
        raise ValueError("Prediction protocol corrupted")
    if protocol["identity"]["subset_sha256"] != sha256_file(manifest):
        raise ValueError("Prediction subset differs")
    records = []
    rows = list(iter_rows(manifest))
    check_rows(rows)
    for row in rows:
        receipt = resume_record(folder/"predictions", row, protocol["identity_sha256"])
        if receipt is None:
            raise ValueError("Missing committed prediction")
        records.append(receipt)
    summary = read(folder/"run_summary.json")
    if (summary["status"] != "completed" or summary["processed_images"] != len(rows)
            or summary["requested_images"] != len(rows)):
        raise ValueError("Prediction set incomplete")
    return records


def predict(spec, manifest, folder, candidate, predictor_factory=PromptGroundedPredictor):
    rows = list(iter_rows(manifest))
    check_rows(rows)
    identity = prediction_identity(spec, manifest, candidate)
    key = digest(identity)
    folder.mkdir(parents=True, exist_ok=True)
    immutable_json(folder/"protocol.json", dict(identity=identity, identity_sha256=key,
                   purpose="end_to_end", prompt=identity["prompt"], top_names={str(k):v for k,v in TOP_NAMES.items()}, test_used=False))
    predictions = folder/"predictions"
    predictions.mkdir(exist_ok=True)
    records, pending = [], []
    for row in rows:
        receipt = resume_record(predictions, row, key)
        (records if receipt else pending).append(receipt if receipt else row)
    model = predictor_factory(spec["base_config"], spec["config"]["candidates"][candidate]) if pending else None
    started = time.time()
    try:
        for row in pending:
            pred, timing = model.predict(row["image_path"])
            stem = row["image_id"].replace("/", "_")
            target = predictions/(stem+".npz")
            save_prediction(target, pred, (row["height"], row["width"]))
            aliases = spec["config"]["candidates"][candidate]
            instances = [dict(top_category_id=int(c), leaf_category_id=None,
                             bbox_xyxy=pred["boxes"][j].tolist(), detection_score=float(pred["scores"][j]),
                             sam_quality=float(pred["sam_quality"][j]),
                             trigger_phrase=aliases[int(pred["alias_indices"][j])][0],
                             phrase_score=float(pred["scores"][j]))
                         for j,c in enumerate(pred["labels"])]
            receipt = dict(image_id=row["image_id"], identity_sha256=key,
                           image_sha256=row["image_sha256"], annotation_sha256=row["annotation_sha256"],
                           prediction_sha256=sha256_file(target), predictions=len(instances),
                           candidate=candidate, prompt=identity["prompt"], timing=timing,
                           process_max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                           leaf_prediction="unavailable", category_level="top", instances=instances)
            dump(target.with_suffix(".json"), receipt)
            records.append(receipt)
            dump(folder/"progress.json", dict(status="running", completed=len(records), requested=len(rows),
                 last_image_id=row["image_id"], elapsed_this_attempt=time.time()-started))
            if len(records) % 10 == 0 or len(records) == 1:
                print("PROGRESS", candidate, len(records), "/", len(rows), row["image_id"], flush=True)
    except Exception as exc:
        dump(folder/"progress.json", dict(status="failed", completed=len(records), requested=len(rows),
             error_type=type(exc).__name__, error=str(exc)))
        raise
    finally:
        del model
        gc.collect()
    times = [r["timing"]["total_seconds"] for r in records]
    summary = dict(status="completed", backend="grounded", candidate=candidate,
                   requested_images=len(rows), processed_images=len(records), failed_images=[],
                   seconds_sum=sum(times), mean_seconds=float(np.mean(times)), p95_seconds=float(np.percentile(times,95)),
                   process_max_rss_bytes=max(r["process_max_rss_bytes"] for r in records),
                   predictions=sum(r["predictions"] for r in records), identity_sha256=key,
                   elapsed_this_attempt=time.time()-started, test_used=False)
    dump(folder/"run_summary.json", summary)
    dump(folder/"progress.json", summary)
    return summary


def parity(spec, output):
    rows = list(iter_rows(output/"subsets/development.jsonl"))[:5]
    manifest = output/"subsets/parity.jsonl"
    content = "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows)
    if manifest.exists() and manifest.read_text() != content:
        raise ValueError("Parity manifest changed")
    manifest.write_text(content)
    folder = output/"parity_B0"
    predict(spec, manifest, folder, "B0")
    historical = Path(spec["config"]["historical_run"])
    historical_protocol = read(historical/"protocol.json")
    errors = []
    for row in rows:
        receipt = resume_record(historical/"predictions", row, historical_protocol["identity_sha256"])
        if receipt is None:
            raise ValueError("Missing historical parity prediction")
        name = row["image_id"].replace("/", "_")+".npz"
        errors.append(dict(image_id=row["image_id"], errors=assert_parity(
            load_prediction(folder/"predictions"/name), load_prediction(historical/"predictions"/name))))
    result = dict(status="passed", images=5, atol=1e-6, rtol=0, instances=errors,
                  historical_protocol_sha256=sha256_file(historical/"protocol.json"))
    dump(output/"parity.json", result)
    return result


def evaluate_cached(manifest, predictions, target):
    records = checked_predictions(predictions, manifest)
    identity = dict(manifest_sha256=sha256_file(manifest),
                    prediction_protocol_sha256=sha256_file(predictions/"protocol.json"),
                    prediction_hashes={r["image_id"]:r["prediction_sha256"] for r in records},
                    evaluation_source_sha256={str(p):sha256_file(p) for p in SOURCES})
    if target.exists():
        seal = read(target/"seal.json")
        if seal["identity"] != identity:
            raise ValueError("Evaluation cache identity changed")
        for name, expected in seal["files"].items():
            if sha256_file(target/name) != expected:
                raise ValueError("Evaluation cache corrupted")
        return read(target/"metrics.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="evaluation-", dir=target.parent) as tmp:
        work = Path(tmp)/"result"
        evaluate(SimpleNamespace(manifest=manifest, predictions=predictions, output=work))
        acc, stages, extras, counts = InstanceAccumulator(), Counter(), Counter(), Counter()
        by_class = defaultdict(Counter)
        boxes_by_class = defaultdict(list)
        events = []
        for raw in sorted(iter_rows(manifest), key=lambda r:r["image_id"]):
            name = raw["image_id"].replace("/", "_")+".npz"
            pred = load_prediction(predictions/"predictions"/name)
            labels, masks, gtboxes = gt_arrays(mapped_row(raw))
            acc.update(dict(gt_labels=labels, gt_masks=masks, labels=pred["labels"], masks=pred["masks"], scores=pred["scores"]))
            compact = acc.images[-1]
            biou = bbox_overlaps(pred["boxes"], gtboxes)
            event = classify_stages(labels, pred["labels"], pred["scores"], biou, compact["overlaps"])
            stages.update(event["gt_counts"])
            extras.update(event["prediction_counts"])
            counts.update(int(c) for c in pred["labels"])
            for e in event["targets"]:
                by_class[e["category_id"]][e["reason"]] += 1
            box_values = same_class_matches(dict(compact, overlaps=biou))
            for c,v in zip(labels,box_values):
                boxes_by_class[int(c)].append(float(v))
            events.append(dict(image_id=raw["image_id"], **event))
        diagnostics = dict(gt_counts=dict(stages), prediction_counts=dict(extras),
                           per_class={str(k):dict(v) for k,v in by_class.items()},
                           prediction_numbers={str(c):counts[c] for c in TOP_NAMES},
                           mean_bbox_iou=float(np.mean([v for vs in boxes_by_class.values() for v in vs])),
                           bbox_iou_matching="class-aware score-ordered one-to-one box IoU>=.5; unmatched GT=0",
                           per_class_bbox_iou={str(c):float(np.mean(boxes_by_class[c])) for c in TOP_NAMES})
        dump(work/"diagnostics.json", diagnostics)
        dump(work/"stage_events.json", events)
        with (work/"per_class.csv").open("w",encoding="utf-8",newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["category_id","name","gt","predictions","ap","ap50","mask_iou","dice","bbox_iou","box_recall50"])
            for c in TOP_NAMES:
                m = read(work/"metrics.json")["per_class"][str(c)]
                writer.writerow([c,TOP_NAMES[c],m["ground_truth"],counts[c],m["ap"],m["ap50"],m["mean_mask_iou"],m["mean_dice"],diagnostics["per_class_bbox_iou"][str(c)],m["box_recall_50"]])
        seal = dict(identity=identity, files={str(p.relative_to(work)):sha256_file(p) for p in work.rglob("*") if p.is_file()})
        dump(work/"seal.json", seal)
        work.rename(target)
    return read(target/"metrics.json")


def compare_cases(spec, output, stage, baseline, candidate, candidate_id):
    folder = output/stage/"comparison"/candidate_id
    folder.mkdir(parents=True, exist_ok=True)
    baseline_events = read(output/stage/"B0_evaluation/stage_events.json")
    candidate_events = read(output/stage/(candidate_id+"_evaluation")/"stage_events.json")
    selection = defaultdict(list)
    if stage == "development":
        for reason, items in read(spec["config"]["historical_cases"]).items():
            selection[reason] = [r["image_id"] for r in items]
    else:
        for event in sorted(candidate_events, key=lambda r:r["image_id"]):
            reasons = {r["reason"] for r in event["targets"]+event["predictions"]}
            for reason in sorted(reasons):
                if len(selection[reason]) < 6:
                    selection[reason].append(event["image_id"])
    before = {r["image_id"]:r for r in baseline_events}
    after = {r["image_id"]:r for r in candidate_events}
    # Also expose both directions of change, using deterministic first IDs.
    for image_id in sorted(before):
        b = sum(e["reason"]=="covered" for e in before[image_id]["targets"])
        a = sum(e["reason"]=="covered" for e in after[image_id]["targets"])
        reason = "coverage_improved" if a>b else "coverage_regressed" if a<b else None
        if reason and len(selection[reason]) < 6:
            selection[reason].append(image_id)
    rows = {r["image_id"]:r for r in iter_rows(output/"subsets"/(stage+".jsonl"))}
    font = ImageFont.load_default(size=14)
    colors = {1:(55,120,190),2:(40,153,120),3:(163,97,174)}
    for image_id in sorted({s for ids in selection.values() for s in ids}):
        raw = rows[image_id]
        labels, masks, boxes = gt_arrays(mapped_row(raw))
        stem = image_id.replace("/", "_")
        p0, pc = (load_prediction(p/"predictions"/(stem+".npz")) for p in (baseline,candidate))
        with Image.open(raw["image_path"]) as im:
            base = im.convert("RGB")
        panels = [("Image", [], [], [], []), ("GT",masks,boxes,labels,[]),
                  ("B0",p0["masks"],p0["boxes"],p0["labels"],p0["scores"]),
                  (candidate_id,pc["masks"],pc["boxes"],pc["labels"],pc["scores"])]
        canvas = Image.new("RGB",(1440,500),"white")
        draw = ImageDraw.Draw(canvas)
        for i,(title,ms,bs,cs,ss) in enumerate(panels):
            panel=base.copy()
            for m,c in zip(ms,cs):
                panel.paste(Image.new("RGB",base.size,colors[int(c)]),mask=Image.fromarray(m.astype("uint8")*85))
            resized=ImageOps.contain(panel,(340,390))
            x,y=i*360+10,35
            canvas.paste(resized,(x,y))
            draw.text((x,10),title,fill="black",font=font)
            for j,(b,c) in enumerate(zip(bs,cs)):
                rect=[x+b[0]*resized.width/base.width,y+b[1]*resized.height/base.height,
                      x+b[2]*resized.width/base.width,y+b[3]*resized.height/base.height]
                draw.rectangle(rect,outline=colors[int(c)],width=2)
                text={1:"upper",2:"lower",3:"dress"}[int(c)]
                if len(ss): text+=f" {ss[j]:.3f}"
                draw.text((rect[0],max(y,rect[1]-15)),text,fill="black",font=font,stroke_width=1,stroke_fill="white")
        draw.text((10,455),image_id+" | same image, same official labels",fill="black",font=font)
        canvas.save(folder/(stem+".png"))
    dump(folder/"selection.json",dict(selection))
    lines=['<!doctype html><meta charset="utf-8"><title>Prompt comparison</title>',
           '<h1>B0 / '+candidate_id+'</h1><p>Fixed IDs; extra predictions are not all background errors.</p>']
    for reason,ids in selection.items():
        lines.append('<h2>'+html.escape(reason)+'</h2>')
        for image_id in ids:
            lines.append('<p>'+image_id+'</p><img style="max-width:100%" src="'+image_id.replace('/','_')+'.png">')
    (folder/"cases.html").write_text('\n'.join(lines),encoding="utf-8")


def report(output):
    if not (output/"protocol.json").exists():
        return
    spec=read(output/"protocol.json")
    state=read(output/"summary.json") if (output/"summary.json").exists() else {"status":"prepared"}
    lines=["# 模块三：检测提示优化与条件扩样", "", "统一主线：预训练模型接入 → 5000图基线 → 分阶段诊断 → 本轮提示对照 → 条件扩样 → 13类二级识别。", "",
           "历史5000图：mask AP 38.04%、AP50 59.89%；522个框未覆盖、504个类别冲突。本轮只改变提示词，模型、阈值、缩放和候选清理保持不变。", "",
           "当前状态：`"+state["status"]+"`。不训练、不使用test、不租服务器、不上传GitHub。", "",
           "|数据|方案|mask AP|AP50|框覆盖率|mask IoU|Dice|bbox IoU|预测数|", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    table=[]
    for stage in ("development","confirmation"):
        for candidate in spec["config"]["candidates"]:
            folder=output/stage/(candidate+"_evaluation")
            if not (folder/"seal.json").exists(): continue
            m,d=read(folder/"metrics.json"),read(folder/"diagnostics.json")
            lines.append(f"|{stage}|{candidate}|{m['mask_map']:.4%}|{m['mask_ap50']:.4%}|{m['box_recall_50']:.4%}|{m['mean_mask_iou']:.4f}|{m['mean_dice']:.4f}|{d['mean_bbox_iou']:.4f}|{sum(d['prediction_numbers'].values())}|")
            table.append(dict(stage=stage,candidate=candidate,**m,diagnostics=d))
    lines += ["", "## 选择规则与结论", "", "AP至少提高1个百分点，AP50不下降，各大类AP/AP50下降不超过2个百分点；按未取整值选择。开发集选优后只确认一个方案，确认集不再调词。", "",state.get("conclusion","实验尚未完成，不提前报告改善。")]
    for stage in ("development","confirmation"):
        decision=output/(stage+"_decision.json")
        if decision.exists():
            lines += ["", "### "+stage, "", "```json",json.dumps(read(decision),ensure_ascii=False,indent=2),"```"]
    lines += ["", "## 指标口径与证据", "", "AP采用项目内类感知101点实现；IoU/Dice为同类一对一匹配，未匹配GT计0。框IoU按框独立同类匹配；分阶段覆盖按GT独立检查，不等于AP。属性分组以整图是否包含对应属性划分，可重叠。", "", "历史5000图已用于分析，不再称为未见验证集。新增1000图与106/5000均不重叠，官方划分未变。各阶段evaluation目录保存分类别CSV、分组指标和逐图诊断；comparison目录保存固定四栏对照图。"]
    (output/"progress.md").write_text('\n'.join(lines)+'\n',encoding="utf-8")
    dump(output/"comparison.json",table)
    with (output/"comparison.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["stage","candidate","AP","AP50","box_recall50","mask_iou","dice","bbox_iou","predictions"])
        for r in table:
            writer.writerow([r["stage"],r["candidate"],r["mask_map"],r["mask_ap50"],r["box_recall_50"],r["mean_mask_iou"],r["mean_dice"],r["diagnostics"]["mean_bbox_iou"],sum(r["diagnostics"]["prediction_numbers"].values())])


def run(config, output):
    with exclusive(output):
        if not (output/"protocol.json").exists():
            prepare(config,output)
        spec=verify_prepared(config,output)
        state=dict(status="running",stage="parity",test_used=False,training_performed=False,github_uploaded=False)
        def update(stage):
            state.update(stage=stage,updated_unix=time.time())
            dump(output/"summary.json",state)
            report(output)
            print("STAGE",stage,flush=True)
        try:
            update("parity")
            parity(spec,output)
            manifest=output/"subsets/development.jsonl"
            baseline=Path(spec["config"]["historical_run"])
            update("development_B0_evaluate")
            m0=evaluate_cached(manifest,baseline,output/"development/B0_evaluation")
            reference=read(Path(spec["config"]["historical_evaluation"])/"metrics.json")
            for key in ("mask_map","mask_ap50","per_class"):
                if m0[key] != reference[key]:
                    raise ValueError("Historical development metrics changed")
            metrics={}
            for candidate in ("B1","B2"):
                update("development_"+candidate+"_predict")
                folder=output/"development"/candidate
                predict(spec,manifest,folder,candidate)
                update("development_"+candidate+"_evaluate")
                metrics[candidate]=evaluate_cached(manifest,folder,output/"development"/(candidate+"_evaluation"))
                compare_cases(spec,output,"development",baseline,folder,candidate)
            decision=select_winner(m0,metrics,spec["config"]["rules"])
            immutable_json(output/"development_decision.json",decision)
            winner=decision["winner"]
            if winner is None:
                state.update(status="completed_no_candidate",default_candidate="B0",confirmation_started=False,
                             conclusion="B1、B2均未满足预设开发筛选条件，保留B0；未启动1000图推理，也未追加词表或改变阈值。提示优化本轮未证明收益，下一轮应根据逐类退步和阶段错误单独设计检测端实验。")
            else:
                manifest=output/"subsets/confirmation.jsonl"
                confirmed={}
                for candidate in ("B0",winner):
                    update("confirmation_"+candidate+"_predict")
                    folder=output/"confirmation"/candidate
                    predict(spec,manifest,folder,candidate)
                    update("confirmation_"+candidate+"_evaluate")
                    confirmed[candidate]=evaluate_cached(manifest,folder,output/"confirmation"/(candidate+"_evaluation"))
                result=dict(candidate=winner,**candidate_gate(confirmed["B0"],confirmed[winner],spec["config"]["rules"]))
                immutable_json(output/"confirmation_decision.json",result)
                compare_cases(spec,output,"confirmation",output/"confirmation/B0",output/"confirmation"/winner,winner)
                state.update(status="completed_confirmed" if result["passed"] else "completed_not_confirmed",
                             default_candidate=winner if result["passed"] else "B0",confirmation_started=True,
                             conclusion=(winner+"在开发与新增1000图均满足本轮相对改善条件，可进入更大规模评测和二级识别设计；不是业务验收。" if result["passed"] else winner+"通过106图筛选，但新增1000图未满足同一改善条件，保留B0；不在确认集继续调词或改测另一候选。"))
            state.update(stage="finished",completed_unix=time.time())
            dump(output/"summary.json",state)
            report(output)
            print("FINISHED",json.dumps(state,ensure_ascii=False),flush=True)
        except Exception as exc:
            state.update(status="failed",error_type=type(exc).__name__,error=str(exc))
            dump(output/"summary.json",state)
            report(output)
            raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["prepare","run","report"])
    p.add_argument("--config",type=Path,default=DEFAULT_CONFIG)
    p.add_argument("--output",type=Path,default=DEFAULT_OUTPUT)
    args=p.parse_args()
    os.chdir(PROJECT)
    if args.command=="run": run(args.config,args.output)
    elif args.command=="prepare":
        with exclusive(args.output):
            prepare(args.config,args.output)
            report(args.output)
    else:
        with exclusive(args.output):
            verify_prepared(args.config,args.output)
            report(args.output)


if __name__=="__main__":
    main()
