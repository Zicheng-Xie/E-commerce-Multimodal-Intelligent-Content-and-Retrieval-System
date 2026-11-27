"""Prepare narrowly scoped reporting fixes, install only after frozen v1 exits."""

import hashlib
import json
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def updated_sources(project):
    project = Path(project)
    report = project / "scripts/module3_grounded_report.py"
    entry = project / "scripts/module3_grounded.py"
    old_report = report.read_text(encoding="utf-8")
    old_entry = entry.read_text(encoding="utf-8")
    if (
        "from multimodal_ecommerce.grounded_reporting import backend_state"
        in old_report
    ):
        if "require_end_to_end(protocol)" not in old_entry:
            raise ValueError("Reporting and evaluation updates are inconsistent")
        return {report: (old_report, old_report), entry: (old_entry, old_entry)}
    start = old_report.index("    comparisons = {}\n")
    end = old_report.index("    completed = all(", start)
    new_report = old_report[:start] + """    comparisons = {
        backend: backend_state(root, backend, expected=5000)
        for backend in ["grounded", "legacy"]
    }
""" + old_report[end:]
    new_report = new_report.replace(
        "import argparse\n",
        "import argparse\nfrom datetime import datetime\nfrom multimodal_ecommerce.grounded_reporting import backend_state\n",
        1,
    )
    new_report = new_report.replace(
        '"更新：2026-11-25。本页为本地状态；目标维护分支module3-dev，本轮未上传GitHub。",',
        'f"更新：{datetime.now():%Y-%m-%d}。本页为本地状态；目标维护分支module3-dev，本轮未上传GitHub。",',
    )
    new_report = new_report.replace(
        '"- 74项核心回归通过；实际权重检查见实验目录native_check.json。",',
        '"- 原有74项核心回归通过；新增诊断测试见phase2测试收据，实际权重检查见native_check.json。",',
    )
    new_report = new_report.replace(
        'lines += ["## 正式运行", "", "|链路|已完成图像|评测状态|", "|---|---:|---|"]',
        'lines += ["## 正式运行", "", "|链路|已完成图像|推理状态|评测状态|", "|---|---:|---|---|"]',
    )
    new_report = new_report.replace(
        "lines.append(f\"|{label}|{count}/5000|{v['status']}|\")",
        "lines.append(f\"|{label}|{count}/5000|{v['inference_status']}|{v['evaluation_status']}|\")",
    )
    new_report = new_report.replace(
        "；{value['status']}。",
        "；推理{value['inference_status']}，评测{value['evaluation_status']}。",
    )
    new_report = new_report.replace(
        '"先完成5000张新旧模型推理与独立评测，检查逐类指标、错类、漏框、轮廓和运行成本；再向上级汇报三大类基线。根据检测与分割分阶段证据决定提示词或垂类适配实验，随后推进二级13类。局部语言定位、属性和证据问答继续排在分割基线之后。",',
        '"先以5000张同口径结果建立三大类基线，再完成缓存分阶段诊断及106图检测与分割分离诊断，依据证据提出下一轮单因素优化建议；二级13类、局部语言定位、属性和问答继续排在三大类评审之后。",',
    )
    marker = '    identity = protocol["identity_sha256"]\n'
    if old_entry.count(marker) != 1:
        raise ValueError("Unexpected evaluation source")
    new_entry = old_entry.replace(
        marker,
        "    from multimodal_ecommerce.grounded_diagnostics import require_end_to_end\n\n    require_end_to_end(protocol)\n"
        + marker,
        1,
    )
    changes = {report: (old_report, new_report), entry: (old_entry, new_entry)}
    for path, (_, new) in changes.items():
        compile(new, str(path), "exec")
    return changes


def stage(project, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = {}
    for path, (old, new) in updated_sources(project).items():
        target = output / path.name
        if target.exists() and target.read_text(encoding="utf-8") != new:
            raise ValueError("Existing staged update differs")
        target.write_text(new, encoding="utf-8")
        records[str(path.relative_to(project))] = dict(
            before_sha256=sha(old.encode()),
            after_sha256=sha(new.encode()),
            candidate=path.name,
        )
    (output / "manifest.json").write_text(
        json.dumps(records, indent=2) + "\n", encoding="utf-8"
    )
    return records


def install(project, output):
    # Caller must hold v1's exclusive pipeline lock and verify its completion.
    output = Path(output)
    records = json.loads((output / "manifest.json").read_text())
    for name, record in records.items():
        path = Path(project) / name
        current = sha(path.read_bytes())
        if current not in [record["before_sha256"], record["after_sha256"]]:
            raise ValueError("Source changed since update preparation: " + name)
        if sha((output / record["candidate"]).read_bytes()) != record["after_sha256"]:
            raise ValueError("Staged source checksum mismatch")
    for name, record in records.items():
        path = Path(project) / name
        if sha(path.read_bytes()) == record["after_sha256"]:
            continue
        temp = path.with_suffix(".postrun.tmp")
        temp.write_bytes((output / record["candidate"]).read_bytes())
        temp.replace(path)
    return records
