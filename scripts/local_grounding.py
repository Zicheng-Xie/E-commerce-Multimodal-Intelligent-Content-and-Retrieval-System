"""Preserve explicit product attributes and audit coverage without guessing facts."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from types import ModuleType

VERSION = "product_attribute_evidence_v2_common"
EXTRA_ALIASES = {
    "型号": ["型号", "产品型号"],
    "货号": ["货号", "商品货号", "款号"],
    "款式": ["款式", "服装款式"],
    "性别": ["性别", "适用性别"],
    "适用人群": ["适用人群", "适用对象"],
    "适用季节": ["适用季节", "季节"],
    "厚薄": ["厚薄", "厚度类型"],
    "工艺": ["工艺", "制作工艺"],
    "重量": ["重量", "净重", "产品重量"],
}


def normalize(rules: ModuleType, sample: dict) -> dict:
    """Retain supplied fields and expose every input attribute's disposition.

    Args:
        rules: Unmodified branch fact normalization and validation functions.
        sample: Product sample already normalized by the branch.

    Returns:
        Attribute audit, explicit blockers and schema identity.
    """
    attrs, parse_issues = rules.parse_pv(sample["raw_record"].get("pv", ""))
    aliases = {
        key: list(values)
        for key, values in rules.KNOWLEDGE[sample["category"]]["aliases"].items()
    }
    aliases.update(EXTRA_ALIASES)
    aliases["面料成分"] = ["面料成分", "材质成分", "面料成分含量"]
    for field, names in rules.EXTRA_FIELDS[sample["category"]].items():
        aliases.setdefault(field, list(names))
    lookup = {name: field for field, names in aliases.items() for name in names}
    for name in sample.get("options", {}):
        lookup.setdefault(name, name)
    lookup.update(
        {name: "商品类型" for name in ["品类", "商品品类", "产品类别", "类别"]}
    )
    issues = list(parse_issues)
    blocked_fields = {item["field"] for item in sample.get("conflicts", [])}
    blocked_fields.update(
        item["field"] for item in rules.unresolved_attribute_issues(sample)
    )
    for field, names in EXTRA_ALIASES.items():
        entries = [
            dict(field=name, value=value)
            for name in names
            for value in attrs.get(name, [])
            if value.lower() not in rules.PLACEHOLDERS
        ]
        values = list(dict.fromkeys(item["value"] for item in entries))
        if field in blocked_fields or not values:
            continue
        if len(values) > 1 and field in {"性别", "适用人群", "适用季节", "款式"}:
            sample["options"][field] = values
            sample["facts"].pop(field, None)
            sample["evidence"].pop(field, None)
            continue
        if len(values) > 1:
            blocked_fields.add(field)
            issues.append(field + "有多个不同值，请明确当前商品或 SKU")
            continue
        if field in sample["facts"] and sample["facts"][field] != values[0]:
            blocked_fields.add(field)
            issues.append(field + "与已解析事实冲突")
            continue
        if (
            field == "型号"
            and sample["category"] == "服饰穿搭"
            and "产品型号" not in attrs
            and re.fullmatch(
                r"(?:1[5-9][05]|20[05]|210)(?:/\d{2,3}[A-Za-z]?)?", values[0]
            )
        ):
            blocked_fields.add(field)
            issues.append(
                "型号“"
                + values[0]
                + "”可能是服装尺码：若是尺码请改填“尺码”；若确为型号请用“产品型号”明确填写"
            )
            continue
        sample["facts"][field] = values[0]
        sample["evidence"][field] = dict(source="pv", entries=entries)
    audit = []
    for name, values in attrs.items():
        field = lookup.get(name)
        if all(value.lower() in rules.PLACEHOLDERS for value in values):
            status, reason = "unknown", "原始值未知，未作为事实"
        elif field in blocked_fields:
            status, reason = "blocked", "属性待核验或存在冲突"
        elif field in sample["facts"]:
            evidence = sample["evidence"].get(field, {})
            source_names = {entry.get("field") for entry in evidence.get("entries", [])}
            if name in source_names or (
                field == "商品类型" and evidence.get("source") == "pv品类字段"
            ):
                status, reason = "accepted", "已保留为商品事实"
            else:
                status, reason = "not_used", "未能可靠映射；保留原文，不用于文案"
        elif name in sample.get("options", {}) or field in sample.get("options", {}):
            status, reason = "option", "保留为候选规格，不推断 SKU 组合"
        elif field is not None:
            status, reason = "not_used", "值或单位未可靠解析；保留原文，不用于文案"
        else:
            status, reason = "not_used", "未支持字段；保留原文，不用于文案"
        audit.append(
            dict(
                source_field=name,
                canonical_field=field,
                values=values,
                status=status,
                reason=reason,
            )
        )
    if len(sample["facts"]) < 2:
        issues.append("请至少补充一项已确认的商品属性")
    sample["core_fields"] = list(sample["facts"])
    sample["fashion_tags"] = rules.build_tags(sample)
    if sample["category"] == "服饰穿搭":
        for field in [
            "型号",
            "货号",
            "款式",
            "性别",
            "适用人群",
            "适用季节",
            "厚薄",
            "工艺",
        ]:
            if field in sample["facts"]:
                sample["fashion_tags"][field] = dict(
                    value=sample["facts"][field],
                    source=sample["evidence"][field],
                    status="用户提供，未独立核实",
                )
    return dict(
        version=VERSION,
        attributes=audit,
        issues=list(dict.fromkeys(issues)),
        blocked=bool(
            issues
            or blocked_fields
            or any(
                item["status"] in {"unresolved", "unsupported", "blocked"}
                for item in audit
            )
        ),
        public_attributes=dict(sample["facts"]),
        optional_attributes=dict(sample["options"]),
        not_used_attributes=[row for row in audit if row["status"] == "not_used"],
        blocking_issues=list(dict.fromkeys(issues)),
        source_note="仅采用明确公共事实；可选规格和未采用字段保留原文，不推断组合。来源可追溯不代表商品真实性已核实。",
    )


def _covered(rules: ModuleType, field: str, value: str, text: str) -> bool:
    if not rules.fact_covered(field, value, text):
        return False
    if field in {"型号", "货号", "尺码"}:
        expected = rules.canonical_text(value)
        actual = unicodedata.normalize("NFKC", text).lower()
        if field == "尺码":
            return bool(
                re.search(
                    r"(?:尺码|码数|尺寸)\s*(?:为|是|[:：])?\s*"
                    + re.escape(expected)
                    + r"(?![a-z0-9])|(?<![a-z0-9])"
                    + re.escape(expected)
                    + "码",
                    actual,
                )
            )
        return bool(
            re.search(r"(?<![a-z0-9])" + re.escape(expected) + r"(?![a-z0-9])", actual)
        )
    return True


def validate(rules: ModuleType, answer: str, payload: dict, sample: dict) -> tuple:
    """Require every accepted fact to remain covered after all local repairs.

    Args:
        rules: Original branch format, fact-risk and expression checks.
        answer: Final or repaired JSON text from the current attempt.
        payload: Generation facts and output length constraints.
        sample: Source sample retaining evidence for accepted facts.

    Returns:
        Parsed result and combined branch/evidence coverage diagnostics.
    """
    result, checks = rules.validate(answer, payload)
    locations = {}
    if isinstance(result, dict):
        for field in ["title", "description"]:
            if isinstance(result.get(field), str):
                locations[field] = result[field]
        if isinstance(result.get("selling_points"), list):
            locations.update(
                {
                    f"selling_points[{index}]": text
                    for index, text in enumerate(result["selling_points"])
                    if isinstance(text, str)
                }
            )
    text = " ".join(locations.values())
    coverage = []
    for field, value in payload["facts"].items():
        coverage.append(
            dict(
                field=field,
                value=value,
                covered=_covered(rules, field, value, text),
                locations=[
                    name
                    for name, part in locations.items()
                    if _covered(rules, field, value, part)
                ],
                source=sample["evidence"].get(field),
            )
        )
    missing = [item["field"] for item in coverage if not item["covered"]]
    checks["attribute_coverage"] = coverage
    checks["attribute_rules_version"] = VERSION
    checks["all_known_facts_covered"] = not missing
    checks["missing_required_fields"] = list(
        dict.fromkeys(checks.get("missing_required_fields", []) + missing)
    )
    if missing:
        reason = "详情需补充已知关键字段：" + "、".join(missing)
        checks.setdefault("copywriting_issues", []).append(reason)
        checks.setdefault("field_issues", {}).setdefault("description", []).append(
            reason
        )
        checks["quality_gate_pass"] = False
        checks["copywriting_rule_pass"] = False
        rules.finalize_quality_issues(checks, result, payload)
    return result, checks


def identity(paths: list, settings: dict) -> dict:
    """Bind outputs to actual local source bytes and inference configuration.

    Args:
        paths: Known rule and adapter source files.
        settings: Frozen inference options and pipeline versions.

    Returns:
        Source digests, configuration and deterministic release identifier.
    """
    sources = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
    }
    release = dict(sources=sources, settings=settings, attribute_rules_version=VERSION)
    release["release_id"] = hashlib.sha256(
        json.dumps(release, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    return release
