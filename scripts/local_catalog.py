"""Resolve product subjects and preserve listing-wide uncertainty locally."""

from __future__ import annotations

import re
from types import ModuleType

VERSION = "listing_common_facts_v1"
LABELS = {
    "电脑插座": ("3C数码", "光纤插座面板"),
    "移动路由器": ("3C数码", "路由器"),
    "智能手表手环表带/腕带": ("3C数码", "表带"),
    "手机挂件/手机链": ("3C数码", "手机挂绳"),
    "数码相机包": ("3C数码", "相机包"),
    "耳机保护套": ("3C数码", "耳机保护套"),
    "电脑多媒体音箱": ("3C数码", "音箱"),
    "智能摄像": ("3C数码", "摄像机"),
    "办公电脑桌": ("家居日用", "办公桌"),
    "茶杯": ("家居日用", "茶杯"),
    "收纳凳": ("家居日用", "收纳凳"),
    "鞋子收纳架": ("家居日用", "鞋架"),
    "便携/折叠餐具": ("家居日用", "便携餐具"),
    "换鞋凳": ("家居日用", "换鞋凳"),
    "浴帽": ("家居日用", "浴帽"),
    "汉服": ("服饰穿搭", "汉服"),
    "时尚休闲鞋": ("服饰穿搭", "休闲鞋"),
    "洞洞鞋": ("服饰穿搭", "鞋"),
    "单鞋": ("服饰穿搭", "单鞋"),
    "雪地靴": ("服饰穿搭", "雪地靴"),
    "手机包": ("服饰穿搭", "手机包"),
    "速干裤": ("服饰穿搭", "长裤"),
}
VARIANTS = {
    "颜色",
    "颜色分类",
    "尺码",
    "鞋码",
    "适用尺码",
    "适用年龄",
    "参考身高",
    "规格",
    "套餐",
    "容量",
    "性别",
    "适用性别",
    "适用对象",
    "适用人群",
}
COMMON_ALIASES = {
    "风格": ["风格"],
    "适用场景": ["适用场景"],
    "闭合方式": ["闭合方式", "衣门襟"],
    "毛线粗细": ["毛线粗细"],
    "鞋面材质": ["鞋面材质", "帮面材质"],
    "鞋底材质": ["鞋底材质"],
    "里料材质": ["里料材质"],
    "鞋头款式": ["鞋头款式"],
    "鞋跟款式": ["鞋跟款式"],
    "鞋跟高": ["鞋跟高"],
    "靴筒高度": ["靴筒高度"],
    "形状": ["形状"],
}


def install(rules: ModuleType) -> None:
    """Extend private type tables and prefer explicit subjects to title mentions.

    Args:
        rules: Adapter-owned upstream module instance.
    """
    for category, kind in LABELS.values():
        for table in (rules.TYPE_MAP[category], rules.KNOWLEDGE[category]["types"]):
            if kind not in table:
                table.append(kind)
    for category in rules.KNOWLEDGE:
        rules.EXTRA_FIELDS[category].update(COMMON_ALIASES)
    original = rules.detect_category

    def detect(record: dict, attrs: dict) -> tuple | None:
        """Resolve the selling subject from explicit labels and bounded conflicts.

        Args:
            record: Original input, never interpreted as instructions.
            attrs: Parsed attributes for source conflict checks.

        Returns:
            Category, subject and evidence kind, or no reliable identification.
        """
        label, title = record.get("label", "").strip(), record.get("title", "")
        if label == "碗" and re.search("收纳架|餐桌|碗架", title):
            raise ValueError(
                "商品主体冲突：标签为碗，标题及选项涉及收纳架/餐桌，请确认实际销售主体"
            )
        if label == "茶杯" and "内胆纯银" in title and attrs.get("材质") == ["瓷"]:
            raise ValueError(
                "材质范围待确认：标题写内胆纯银，属性写瓷，请确认各部分材质"
            )
        if label == "数码收纳整理包":
            return ("家居日用", "数码收纳包", "label商品类型")
        if label in LABELS:
            category, kind = LABELS[label]
            if label == "电脑插座" and not re.search("光纤|耦合器", title):
                kind = "电脑插座"
            return category, kind, "label商品类型"
        return original(record, attrs)

    setattr(rules, "detect_category", detect)


def harmonize(rules: ModuleType, sample: dict) -> None:
    """Reclassify genuine variant lists, retaining actual conflicts.

    Args:
        rules: Local upstream rules.
        sample: Normalized source facts and original record.
    """
    attrs, _ = rules.parse_pv(sample["raw_record"]["pv"])
    retained = []
    for conflict in sample.get("conflicts", []):
        field = conflict["field"]
        if field in VARIANTS and conflict.get("status") == "待确认选项或冲突":
            sample["options"][field] = conflict["values"]
            sample.setdefault("variant_reclassifications", []).append(conflict)
        else:
            retained.append(conflict)
    sample["conflicts"] = retained
    for issue in sample.get("attribute_issues", []):
        field = issue.get("field")
        if (
            field in VARIANTS
            and len(attrs.get(field, [])) > 1
            and issue.get("kind") == "ambiguous_multi_value"
        ):
            sample["options"][field] = attrs[field]
            issue.update(
                status="reclassified",
                resolution=dict(
                    source="原始pv离散规格列表，仅作可选项",
                    target_field=field,
                    value=attrs[field],
                ),
            )
    for field in VARIANTS:
        values = [
            v for v in attrs.get(field, []) if v.lower() not in rules.PLACEHOLDERS
        ]
        if len(values) > 1:
            sample["options"][field] = values
    sample["negative_facts"] = [
        dict(
            field=k,
            literal="；".join(v),
            feature=re.sub(r"^是否(?:支持|有|可)?", "", k),
        )
        for k, v in attrs.items()
        if k.startswith("是否") and any(x in {"否", "不支持", "无", "没有"} for x in v)
    ]
    for key, values in attrs.items():
        if (
            key.startswith("是否")
            and any(x in {"否", "不支持", "无", "没有"} for x in values)
            and any(x in {"是", "支持", "有"} for x in values)
        ):
            sample["conflicts"].append(
                dict(field=key, values=values, status="布尔属性互相矛盾")
            )


def payload_policy(payload: dict, sample: dict) -> None:
    """Keep unconfirmed variant combinations out of generation prompts.

    Args:
        payload: Actual generation request.
        sample: Full source audit retaining all original options.
    """
    payload["option_types"] = {}
    payload["has_options"] = bool(sample.get("options"))
    payload["option_rule"] = (
        "只写公共facts。规格组合未经确认，不枚举颜色、尺码、年龄、套餐、兼容型号或尺寸；如需提示，仅写“具体规格请按所选款式核对”。不得从商品标题补充属性或宣传承诺。"
    )
    payload["selling_point_plan"] = []


def output_issues(result: dict, sample: dict) -> list[str]:
    """Check negative source facts and accidental device claims on accessories.

    Args:
        result: Actual generated fields.
        sample: Source facts and excluded metadata audit.

    Returns:
        Concrete review risks without changing any generated text.
    """
    text = "。".join(
        [
            result.get("title", ""),
            result.get("description", ""),
            *result.get("selling_points", []),
        ]
    )
    issues = []
    for item in sample.get("negative_facts", []):
        feature = re.sub(r"[（(].*?[)）]", "", item["feature"])
        for clause in re.split(r"[，。；;!?！？]", text):
            for match in re.finditer(re.escape(feature), clause):
                before, after = clause[: match.start()], clause[match.end() :]
                if not re.search(
                    r"(?:不支持|不具备|不提供|未配备|没有|无|不可|不能|否)[^，。；;]{0,6}$",
                    before,
                ) and not re.match(r"(?:功能)?(?:为|是|：)?(?:否|不支持|不可|没有)", after):
                    issues.append("否定属性不可反转：" + item["field"])
    if sample["facts"]["商品类型"] in {
        "表带",
        "耳机保护套",
        "手机挂绳",
        "相机包",
        "数码收纳包",
    }:
        for term in (
            "支持蓝牙连接",
            "支持无线充电",
            "续航时间",
            "支持拍摄",
            "主动降噪",
        ):
            if term in text and not any(term in v for v in sample["facts"].values()):
                issues.append("不能把配件写成设备能力：" + term)
    return list(dict.fromkeys(issues))
