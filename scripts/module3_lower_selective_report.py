"""Source-backed status/report for lower-only band edits and selective fallback."""

from pathlib import Path
import argparse
import csv
import io


from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.joint_storage import StorageGuard
from multimodal_ecommerce.module3_upper_lower_release import load_release
from multimodal_ecommerce.segmentation import sha256_file

ROOT = Path("artifacts/module3_lower_selective_refinement_v1")


def write(path, text, guard):
    content = text.encode("utf-8")
    guard._save(path, len(content) + 8192, lambda p: p.write_bytes(content))


def table(lines, results, title):
    lines += [
        "",
        f"## {title}",
        "",
        "| 方案 | 下装AP | AP50 | AP75 | 修改数 | 正收益 | 有退步 | 通过条件 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    baseline = next(iter(results.values()))["baseline_curves"]["per_class"]["2"]
    lines.append(
        f"| B0／U2 | {baseline['ap']*100:.4f}% | {baseline['ap50']*100:.4f}% | {baseline['ap75']*100:.4f}% | 0 | — | — | 基线 |"
    )
    for name, row in results.items():
        values = row["curves"]["per_class"]["2"]
        counts = row["counts"]
        lines.append(
            f"| {name} | {values['ap']*100:.4f}% | {values['ap50']*100:.4f}% | {values['ap75']*100:.4f}% | {counts['modified']} | {counts['positive']} | {counts['harmful']} | {row['verdict']['passed']} |"
        )


def report():
    guard = StorageGuard(ROOT / "storage")
    protocol = read(ROOT / "protocol.json")
    execution = read(ROOT / "execution.json")
    progress = read(ROOT / "progress.json")
    for path, checksum in {**protocol["files"], **execution["files"]}.items():
        if sha256_file(Path(path)) != checksum:
            raise ValueError("Frozen identity changed")
    release = load_release()
    lines = [
        "# 模块三下装边界带与收益选择器",
        "",
        "日期：2026-12-15。当前主线仍为已采用U2，本实验不自动替换默认版本。",
        "",
        "## 承接与方法",
        "",
        "上一轮R1统一重分割提升了部分下装覆盖，但普通样本边界下降、上装AP下降。本轮把修改严格隔离到下装：上装与连衣裙全部字段、全部类别和分数、框、实例数及顺序保持U2。没有新增检测，不改主提示词，不做跨类别重新去重。",
        "",
        "B0为U2原掩码；B1使用原生HQ-SAM原框R1候选，仅在原mask边界附近宽度为图像短边0.5%、至少2像素的窄带修改；B2在B1上增加收益选择器，不确定时保留B0。",
        "",
        "选择器输入为冻结G0的2,596维原区域特征，加10维掩码变化和形态证据，共2,606维。它是一层带L2正则的逻辑回归，只使用官方train数据拟合标准化和权重。对IoU或边界F1下降的训练样本加3倍损失权重。修复标签比较同一个下装GT：IoU至少增加0.005且边界F1不下降为正例；GT在真实修复完成后由离线监督侧读取，不进入模型或接受决策。",
        "",
        "L-BFGS最多100轮，L2系数0.01，种子42选型、种子7复验。训练收据中的iterations为包含线搜索的损失调用次数。阈值只在1,024图校准集的0.50／0.70／0.85／0.95选择；不得用回归集继续调参。",
        "",
        "## 96图缓存先导分析",
        "",
        "复用上一轮64张train和32张开发图的真实HQ-SAM输出，新增模型调用为0。边界带32图的下装AP从44.5808%升至45.2810%，AP75从34.9235%升至37.4512%，AP50不变，上装和连衣裙完整曲线精确一致；边界F1从55.4729%降至55.2159%。这些是定向先导成绩，不是500／5,000／1,000图成绩。",
        "",
        "另保留一项GT辅助筛查：只选逐候选IoU增加至少0.005且边界F1不下降者，在32图上AP没有变化。它不是对所有选择规则的AP上限，因为它排除了可能在总体上相互补偿的修改。继续B2的依据为B1已有真实AP收益且64张train中有16个共同改善候选；原筛查未通过记录保持原样，最终采用条件没有降低。",
        "",
        "## 固定数据与真实模型调用",
        "",
        "| 用途 | 固定图片 | 已完成 | 真实HQ编码 | 真实HQ解码 | 复用旧96图 | 下装候选 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for role, n in protocol["config"]["counts"].items():
        path = ROOT / "features" / f"{role}.json"
        if path.exists():
            row = read(path)
            lines.append(
                f"| {role} | {n} | {row['images']} | {row['real_sam_encodes']} | {row['real_sam_decodes']} | {row['reused_pilot_images']} | {row['bottom_candidates']} |"
            )
        else:
            lines.append(f"| {role} | {n} | 未完成／未启动 | — | — | — | — |")
    lines += [
        "",
        "train和calibration沿用官方train的原2,048／1,024图，开发和两批回归沿用原500／5,000／1,000图。原train与校准图像和商品组隔离。复用经哈希核验的原检测、语义和U2评分；新下装HQ-SAM修复真实执行，旧96图同协议结果可复用。无下装候选时如实记录0次编码和解码，不制造模型调用。",
        "",
        "各批旧数据均已曝光，不称独立未见验证。新增1,000图只有在旧两批回归通过后才按冻结候选进入完整主链真实确认；如前序未通过，该步骤不启动。",
        "",
    ]
    cal_path = ROOT / "calibration_selection.json"
    dev_path = ROOT / "development_selection.json"
    if cal_path.exists():
        cal = read(cal_path)
        table(
            lines,
            {"B1": cal["B1"], f"B2 阈值{cal['threshold']}": cal["selected"]},
            "校准集结果",
        )
        lines += [
            "",
            f"B2校准准入通过：{cal['calibration_eligible']}。除AP和几何保护外，校准要求至少5次实际修改，接受修改中至少一项几何退步的比例不超过10%。未通过时所列阈值仅用于开发诊断，不代表合格发布方案。",
            "",
        ]
    if dev_path.exists():
        dev = read(dev_path)
        table(lines, {"B1": dev["B1"], "B2": dev["B2"]}, "原500图开发集")
        lines += [
            "",
            f"校准与开发联合有合格方案：{dev['eligible']}。记录方案：{dev['variant']}；阈值：{dev['threshold']}。若联合条件未通过，此记录只代表最佳诊断方案，不代表采用。",
            "",
        ]
        lines += [
            "| 方案 | 下装IoU变化 | Dice变化 | 边界F1变化 |",
            "|---|---:|---:|---:|",
        ]
        for name, value in (("B1", dev["B1"]), ("B2", dev["B2"])):
            d = value["verdict"]["bottom_geometry_delta"]
            lines.append(
                f"| {name} | {d['best_mask_iou']*100:+.4f} | {d['dice']*100:+.4f} | {d['boundary_f1']*100:+.4f} |"
            )
        lines += [
            "",
            "上述几何变化单位为百分点。正收益指固定GT配对中IoU至少提高0.005且边界F1不下降；有退步指IoU或边界F1至少一项下降。数量是候选修改记账，不是检测精度或独立目标召回。",
            "",
        ]
        if not dev["eligible"]:
            lines += [
                "本次两条方案均未满足完整条件。B1的开发集下装AP／AP75确有提高，但边界F1略降，且校准集AP50下降；B2在开发集只修改4件，AP三项不变，边界F1略降。B2在校准集阈值0.70的汇总指标通过，但16次修改中7次有几何退步，未通过预设10%误修改率条件。不能把校准汇总通过写成开发或发布通过。",
                "",
                "本轮止于原500图开发与种子复验，原5,000／1,000图回归及新增1,000图未启动。当前U2权重、配置和原九项成绩不变。后续若继续，需要能识别边界修改是否可靠的新证据，而不是在相同校准结果上继续追加阈值。",
                "",
            ]
        case_path = ROOT / "cases/index.md"
        if case_path.exists():
            lines += [
                "## 接受与回退案例",
                "",
                "[固定选择规则、原图与四方案对照](cases/index.md)",
                "",
            ]
    repeat = ROOT / "seed_repeat.json"
    if repeat.exists():
        lines += [f"种子7复验的几何和AP条件均通过：{read(repeat)['passed']}。", ""]
    regressions = ROOT / "regression.json"
    if regressions.exists():
        results = read(regressions)
        for role, title in (
            ("formal", "原5,000图回归"),
            ("confirmation", "原1,000图回归"),
        ):
            table(lines, {results[role]["identity"]["variant"]: results[role]}, title)
    lines += [
        "## 阶段状态与验收",
        "",
        f"当前阶段：`{progress['stage']}`。上装和连衣裙三项完整曲线均须与同图U2精确一致；下装AP／AP50／AP75均不得下降，至少一项严格提高；下装IoU、Dice、边界F1均不得下降，且必须存在实际修改。每批独立检查，不能拼接不同方案或不同批次的最高数值。",
        "",
        "只有校准与500图开发均通过，才冻结唯一候选执行旧两批回归。没有合格候选时保留所有实验记录，当前U2主线和原九项成绩保持不变。",
        "",
        f"当前空闲存储约{guard.free()/1e9:.2f}GB。只保存压缩mask和小型ROI特征，25GB写入底线、28GB提前暂停条件保持。官方test未使用，未上传GitHub。",
        "",
        "## 运行与收据",
        "",
        "```bash",
        "PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_lower_selective.py pilot",
        "PYTHONPATH=src:scripts PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-mac/bin/python scripts/module3_lower_selective_pipeline.py run",
        "PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_lower_selective_report.py",
        "```",
        "",
        "[冻结基础协议](protocol.json) · [执行身份](execution.json) · [缓存先导结果](pilot_report.json) · [继续试验依据](continue_decision.json) · [实时进度](progress.json)",
        "",
    ]
    write(ROOT / "report.md", "\n".join(lines), guard)
    if dev_path.exists():
        dev = read(dev_path)
        rows = []
        for name in ("B1", "B2"):
            value = dev[name]
            for cat in ("1", "2", "3"):
                for key in ("ap", "ap50", "ap75"):
                    a = value["baseline_curves"]["per_class"][cat][key]
                    b = value["curves"]["per_class"][cat][key]
                    rows.append(
                        dict(
                            dataset="development_500",
                            variant=name,
                            category=cat,
                            metric=key,
                            U2=a,
                            candidate=b,
                            delta=b - a,
                        )
                    )
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        write(ROOT / "development_metrics.csv", stream.getvalue(), guard)
    return dict(
        stage=progress["stage"],
        report=str(ROOT / "report.md"),
        default=release["selected_candidate"],
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(report())
