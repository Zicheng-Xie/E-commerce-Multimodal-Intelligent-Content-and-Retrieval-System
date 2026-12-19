"""Run shz-dev's copywriting rules with the Mac's existing local Ollama API."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, filename: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    if spec is None or spec.loader is None:
        raise ImportError("无法加载模块一规则：" + filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rules = _load("module_one_upstream_rules", "test_copywriting_batch.py")
grounding = _load("module_one_grounding", "local_grounding.py")
semantics = _load("module_one_semantics", "local_semantics.py")
semantics.install(rules)
catalog = _load("module_one_catalog", "local_catalog.py")
catalog.install(rules)

BASE_URL = "http://127.0.0.1:11434"
DAILY_MODEL = "qwen3.5:9b-q8_0"
COMPLEX_MODEL = "qwen3.5:27b-q4_K_M"
ALLOWED_MODELS = (DAILY_MODEL, COMPLEX_MODEL)
ROUTING_VERSION = "daily9b_complex27b_v1"
INFERENCE_OPTIONS = dict(temperature=0, seed=42, num_ctx=8192, num_predict=768)


def model_request(path: str, payload: dict | None = None) -> dict:
    """Call only the installed loopback Ollama service, without environment proxies.

    Args:
        path: Fixed Ollama endpoint path.
        payload: Optional local inference request.

    Returns:
        Parsed model service response.
    """
    if payload and payload.get("model") not in {None, *ALLOWED_MODELS}:
        raise ValueError("模块一仅允许使用日常 9B 和复杂文案 27B 模型")
    request = urllib.request.Request(
        BASE_URL + path,
        data=json.dumps(payload, ensure_ascii=False).encode() if payload else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=240) as response:
            value = json.load(response)
    except (OSError, urllib.error.URLError, ValueError) as error:
        raise RuntimeError(
            "本地 Ollama 请求失败，请确认 Ollama 已启动：" + str(error)
        ) from error
    if not isinstance(value, dict) or value.get("error"):
        raise RuntimeError("Ollama 未返回有效响应")
    return value


def health() -> dict:
    """Report actual installed model availability without loading weights.

    Returns:
        Installed model name, availability and actual digest.
    """
    tags = model_request("/api/tags").get("models", [])
    models = {
        name: dict(
            available=any(item.get("name") == name for item in tags),
            model=name,
            digest=next(
                (item.get("digest") for item in tags if item.get("name") == name), None
            ),
        )
        for name in ALLOWED_MODELS
    }
    return dict(
        available=all(item["available"] for item in models.values()), models=models
    )


def options() -> dict:
    """Expose supported source categories and product types for the form.

    Returns:
        Original category rules and local model name.
    """
    return dict(
        model=DAILY_MODEL,
        models=dict(daily=DAILY_MODEL, complex=COMPLEX_MODEL),
        routing_version=ROUTING_VERSION,
        attribute_rules_version=grounding.VERSION,
        semantics_version=semantics.VERSION,
        source_policy_version=catalog.VERSION,
        categories={name: item["types"] for name, item in rules.KNOWLEDGE.items()},
    )


def prepare(value: dict) -> dict:
    """Validate public input and reuse the branch's original fact normalization.

    Args:
        value: Public product title, label, attributes and writing preferences.

    Returns:
        Parsed facts, generation payload and input conflict diagnostics.
    """
    allowed = {"title", "label", "pv", "style", "length", "product_id"}
    if not isinstance(value, dict) or set(value) - allowed:
        raise ValueError("仅支持商品标题、类型、属性、风格、长度和商品编号")
    limits = dict(title=512, label=80, pv=6000, style=80, length=10, product_id=256)
    for key, item in value.items():
        if not isinstance(item, str) or len(item) > limits[key]:
            raise ValueError("输入字段过长或格式不正确：" + key)
    title = value.get("title", "").strip()
    if not title:
        raise ValueError("请填写商品原始标题")
    length = value.get("length", "medium")
    if length not in {"short", "medium", "long"}:
        raise ValueError("文案长度须为 short、medium 或 long")
    pv = value.get("pv", "").strip()
    if pv and "#:#" not in pv:
        entries = []
        for line in pv.splitlines():
            if not line.strip():
                continue
            key, separator, item = line.replace("：", ":", 1).partition(":")
            if not separator or not key.strip() or not item.strip():
                raise ValueError("属性每行填写“属性名：属性值”，也支持官方 pv 格式")
            entries.append(key.strip() + "#:#" + item.strip())
        pv = "#;#".join(entries)
    if pv:
        for item in pv.split("#;#"):
            if item and (
                item.count("#:#") != 1 or not all(p.strip() for p in item.split("#:#"))
            ):
                raise ValueError("属性格式错误，请检查属性名与属性值")
    record = dict(
        title=title, label=value.get("label", "").strip(), pv=pv, url="", video=""
    )
    sample = rules.normalize_product(value.get("product_id") or "manual", record)
    if sample is None:
        raise ValueError(
            "无法确定支持的商品类型，请选择具体类型；当前支持 3C、服饰和家居"
        )
    catalog.harmonize(rules, sample)
    audit = grounding.normalize(rules, sample)
    title_max, description_max, point_max = {
        "short": (24, 80, 24),
        "medium": (30, 150, 40),
        "long": (40, 300, 60),
    }[length]
    args = argparse.Namespace(
        style=value.get("style", "").strip(),
        title_max=title_max,
        description_max=description_max,
        point_max=point_max,
        points=3,
    )
    payload = rules.make_payload(sample, args)
    payload["required_fields"] = list(payload["facts"])
    catalog.payload_policy(payload, sample)
    pending = rules.unresolved_attribute_issues(sample)
    blocked = bool(pending or sample.get("conflicts") or audit["blocked"])
    return dict(
        input=value,
        sample=sample,
        payload=payload,
        blocked=blocked,
        facts=sample["facts"],
        category=sample["category"],
        source_issues=list(
            dict.fromkeys(sample.get("source_issues", []) + audit["issues"])
        ),
        attribute_audit=audit,
        attribute_issues=pending,
        fashion_tags=sample.get("fashion_tags", {}),
        note="商品图仅作参考；生成使用已解析的文本事实，未提供的属性不会从图片推断。",
    )


def select_model(prepared: dict) -> dict:
    """Choose the daily model or a bounded, explainable complex-input route.

    Args:
        prepared: Validated source attributes and normalized generation facts.

    Returns:
        Initial model selection with explicit routing reasons and version.
    """
    sample = prepared["sample"]
    attrs, _ = rules.parse_pv(sample["raw_record"].get("pv", ""))
    reasons = []
    if prepared["input"].get("length", "medium") == "long":
        reasons.append("详细文案")
    if sum(len(values) for values in attrs.values()) >= 8:
        reasons.append("商品属性达到 8 项")
    if len(sample["raw_record"].get("pv", "")) >= 800:
        reasons.append("商品属性较长")
    combinations = 1
    for values in sample.get("options", {}).values():
        if len(values) > 1:
            combinations *= len(values)
    if combinations >= 4:
        reasons.append("多规格组合达到 4 种")
    if (
        len(
            {"面料成分", "尺寸", "含绒量", "充绒量", "接口", "功率", "容量"}
            & set(prepared["facts"])
        )
        >= 3
    ):
        reasons.append("多项关键规格")
    return dict(
        version=ROUTING_VERSION,
        initial_model=COMPLEX_MODEL if reasons else DAILY_MODEL,
        reasons=reasons or ["日常文案"],
        repair_model=COMPLEX_MODEL,
    )


def generate(value: dict, progress: Callable[[str], None] = lambda _: None) -> dict:
    """Generate and repair with upstream rules, preserving every observed attempt.

    Args:
        value: Public product information accepted by prepare.
        progress: Callback receiving actual inference stage messages.

    Returns:
        Actual model output, validation and per-attempt evidence.
    """
    prepared = prepare(value)
    if prepared["blocked"]:
        raise ValueError(
            "输入属性存在冲突、未识别或待核验项："
            + "；".join(prepared["source_issues"][:3])
        )
    started = time.perf_counter()
    installed = health()
    if not installed["available"]:
        missing = [
            name for name, item in installed["models"].items() if not item["available"]
        ]
        raise RuntimeError(
            "本机未安装 " + "、".join(missing) + "，请检查现有 Ollama 模型"
        )
    routing = select_model(prepared)
    payload, sample = prepared["payload"], prepared["sample"]
    assert grounding.__file__ is not None and rules.__file__ is not None
    assert semantics.__file__ is not None and catalog.__file__ is not None
    pipeline = grounding.identity(
        [
            Path(__file__),
            Path(grounding.__file__),
            Path(rules.__file__),
            Path(semantics.__file__),
            Path(catalog.__file__),
        ],
        dict(
            models=list(ALLOWED_MODELS),
            routing_version=ROUTING_VERSION,
            inference=INFERENCE_OPTIONS,
            keep_alive=0,
            think=False,
        ),
    )
    request, previous, attempts = payload, None, []
    checks: dict[str, Any] = {}
    result = None
    answer = ""
    for attempt in range(2):
        model = routing["initial_model"] if attempt == 0 else COMPLEX_MODEL
        identity = installed["models"][model]
        progress(
            ("9B 日常模型" if model == DAILY_MODEL else "27B 复杂文案模型")
            + "正在生成标题、详情与卖点…"
            if attempt == 0
            else "27B 模型正在按事实与表达规则修复文案…"
        )
        safe = rules.generation_payload(
            request, rules.unresolved_attribute_issues(sample)
        )
        safe.pop("writing_example", None)
        safe["negative_facts"] = sample.get("negative_facts", [])
        targets = request.get("repair", {}).get("target_fields", [])
        fields = targets or ["title", "description", "selling_points"]
        schema = dict(
            type="object",
            required=fields,
            additionalProperties=False,
            properties={
                key: (
                    dict(type="array", items=dict(type="string"), maxItems=3)
                    if key == "selling_points"
                    else dict(type="string")
                )
                for key in fields
            },
        )
        observed = model_request(
            "/api/chat",
            dict(
                model=model,
                stream=False,
                think=False,
                keep_alive=0,
                format=schema,
                options=INFERENCE_OPTIONS,
                messages=[
                    dict(role="system", content=rules.generation_system(request)),
                    dict(role="user", content=json.dumps(safe, ensure_ascii=False)),
                ],
            ),
        )
        raw = observed.get("message", {}).get("content", "")
        if not isinstance(raw, str):
            raise RuntimeError("模型返回的文案格式不正确，请重试")
        answer = rules.merge_partial(raw, previous, targets) if targets else raw
        if targets and not answer:
            raise RuntimeError("局部修复未返回可合并的文案字段")
        edits = []
        for repair in (
            rules.repair_applicability_wording,
            rules.repair_title,
            rules.repair_selling_points,
            rules.deduplicate_selling_points,
            rules.repair_grounded_copy,
        ):
            answer, changes = repair(answer, payload, targets)
            edits.extend(changes)
        result, checks = grounding.validate(rules, answer, payload, sample)
        if isinstance(result, dict):
            risks = catalog.output_issues(result, sample)
            if risks:
                checks["fact_risks"] = list(
                    dict.fromkeys(checks.get("fact_risks", []) + risks)
                )
                checks["fact_rule_pass"] = checks["quality_gate_pass"] = False
                checks.setdefault("field_issues", {}).setdefault(
                    "description", []
                ).extend(risks)
                rules.finalize_quality_issues(checks, result, payload)
        attempts.append(
            dict(
                raw_answer=raw,
                result=result,
                validation=checks,
                local_repairs=edits,
                model=identity,
                stage="generate" if attempt == 0 else "repair",
                eval_count=observed.get("eval_count"),
                total_duration_ns=observed.get("total_duration"),
                load_duration_ns=observed.get("load_duration"),
                prompt_eval_duration_ns=observed.get("prompt_eval_duration"),
                eval_duration_ns=observed.get("eval_duration"),
                generation_request=safe,
                system_prompt=rules.generation_system(request),
            )
        )
        if checks.get("quality_gate_pass"):
            break
        previous = result
        request = rules.build_repair_request(payload, answer, checks)
    if (
        not isinstance(result, dict)
        or any(
            not isinstance(result.get(key), str) or not result[key].strip()
            for key in ("title", "description")
        )
        or not isinstance(result.get("selling_points"), list)
        or not result["selling_points"]
        or any(
            not isinstance(item, str) or not item.strip()
            for item in result["selling_points"]
        )
    ):
        raise RuntimeError("模型未生成有效 JSON 文案，请重试")
    output = dict(
        state="generated" if checks.get("quality_gate_pass") else "needs_review",
        result=result,
        validation=checks,
        facts=prepared["facts"],
        fashion_tags=prepared["fashion_tags"],
        category=prepared["category"],
        source_issues=prepared["source_issues"],
        input=value,
        attempts=attempts,
        model=identity,
        routing=routing,
        attribute_audit=prepared["attribute_audit"],
        evidence=sample["evidence"],
        pipeline=pipeline,
        backend="ollama",
        upstream_branch="shz-dev",
        processing_seconds=round(time.perf_counter() - started, 3),
        formal_metrics=None,
        note="规则检查不等于质量验收，发布前请核对商品事实。",
    )
    folder = ROOT / "outputs/local" / uuid.uuid4().hex
    folder.mkdir(parents=True)
    (folder / "record.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (folder / "review.template.json").write_text(
        json.dumps(
            dict(
                release_id=pipeline["release_id"],
                record_sha256=hashlib.sha256(
                    (folder / "record.json").read_bytes()
                ).hexdigest(),
                reviewer="",
                relevance_pass=None,
                fluency_pass=None,
                factual_error=None,
                fashion_tags_correct=None,
                fashion_tags_total=None,
                selling_points_score=None,
                note="请先对照商品来源独立评分；规则检查不是人工评分。",
            ),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    progress("文案生成及规则检查已完成")
    return output


def main() -> None:
    """Offer a Mac CLI that does not require CUDA or a second copy of the weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, help="包含 title、label、pv 的单商品 JSON"
    )
    parser.add_argument("--check", action="store_true", help="只解析输入，不调用模型")
    args = parser.parse_args()
    if not args.input:
        print(json.dumps(health(), ensure_ascii=False, indent=2))
        return
    value = json.loads(args.input.read_text(encoding="utf-8"))
    output = prepare(value) if args.check else generate(value)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
