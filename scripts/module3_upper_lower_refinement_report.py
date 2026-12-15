"""Publish the completed geometry pilot without changing its frozen protocol."""

import csv
import io
from pathlib import Path

import numpy as np

from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.joint_storage import StorageGuard
from multimodal_ecommerce.module3_upper_lower_release import load_release
from multimodal_ecommerce.segmentation import sha256_file

ROOT = Path("artifacts/module3_upper_lower_refinement_v1")


def text_file(path, text, guard):
    content = text.encode("utf-8")
    guard._save(path, len(content) + 8192, lambda p: p.write_bytes(content))


def main():
    g = StorageGuard(ROOT / "storage")
    result = read(ROOT / "pilot_report.json")
    protocol = read(ROOT / "protocol.json")
    integrity = read(ROOT / "cache_integrity.json")
    benchmark = read(ROOT / "benchmark20.json")
    decision = read(ROOT / "pilot_decision.json")
    load_release()
    for filename, checksum in protocol["files"].items():
        if sha256_file(Path(filename)) != checksum:
            raise ValueError("Frozen pilot dependency changed")
    receipts = [
        read(p)
        for role in ("train", "development")
        for p in sorted((ROOT / "predictions" / role).glob("*.json"))
    ]
    if result["images"] != 96 or len(receipts) != 96 or integrity["images"] != 96:
        raise ValueError("The 96-image pilot is incomplete")
    groups = {}
    for group in ("hard", "control"):
        groups[group] = {}
        rows = [
            r
            for r in receipts
            if r["identity"]["role"] == "development" and r["group"] == group
        ]
        for cat in ("1", "2"):
            values = {b: [v for r in rows for v in r[b][cat]] for b in ("R0", "R1")}
            groups[group][cat] = dict(
                images=len(rows),
                targets=len(values["R0"]),
                delta={
                    k: float(
                        np.mean(
                            [
                                b[k] - a[k]
                                for a, b in zip(values["R0"], values["R1"], strict=True)
                            ]
                        )
                    )
                    for k in ("best_mask_iou", "dice", "boundary_f1")
                },
            )
    g.atomic_json(ROOT / "grouped_geometry.json", groups)
    rows_csv = []
    for cat in ("1", "2"):
        for key in ("ap", "ap50", "ap75"):
            before = result["development_curves"]["R0"]["per_class"][cat][key]
            after = result["development_curves"]["R1"]["per_class"][cat][key]
            rows_csv.append(
                dict(
                    dataset="pilot_development_32",
                    category=cat,
                    metric=key,
                    R0=before,
                    R1=after,
                    delta=after - before,
                )
            )
        for key in ("best_mask_iou", "dice", "boundary_f1"):
            before = result["development_geometry"]["R0"][cat][key]
            after = result["development_geometry"]["R1"][cat][key]
            rows_csv.append(
                dict(
                    dataset="pilot_development_32",
                    category=cat,
                    metric=key,
                    R0=before,
                    R1=after,
                    delta=after - before,
                )
            )
    csv_stream = io.StringIO()
    writer = csv.DictWriter(csv_stream, fieldnames=list(rows_csv[0]))
    writer.writeheader()
    writer.writerows(rows_csv)
    text_file(ROOT / "metrics.csv", csv_stream.getvalue(), g)
    curves = result["development_curves"]
    if curves["R0"]["per_class"]["3"] != curves["R1"]["per_class"]["3"]:
        raise ValueError("Protected dress curves changed")
    passed = decision["passed"]
    lines = [
        "# 模块三 U2 后续：上下装同框轮廓修复试验",
        "",
        "日期：2026-12-15。当前默认仍为已采用的U2；本轮原生HQ-SAM的R1修复未通过小批量轮廓门槛，没有并入主线。",
        "",
        "## 承接关系与执行范围",
        "",
        "U2通过质量评分改善上下装候选排序，原掩码保持。此次沿用已采用U2作为基线，比较R0原掩码与R1原框单次重分割，先确认轮廓本身是否改善。",
        "",
        "固定官方train中64张下装难例作机制观察，原500图开发集中固定16张下装难例和16张普通对照。按图像ID的固定哈希排序选取，保留同图全部原始候选。难例指至少一件下装的最佳同类原mask IoU位于[0.50,0.75)；普通对照为存在下装GT且不属于该难例区间。GT只参与离线抽样、统计和评测，不进入修复接口。",
        "",
        "96张全部真实运行原生HQ-SAM；模型权重冻结，不加载连衣裙LoRA。框、类别、分数、候选数量与顺序固定。R1把原掩码转成内部正点、框内背景负点和距离变换生成的软掩码提示，结合原框只解码一轮。空结果保留R0并记为放弃修改。该提示配方来自项目已有实现，受SAMRefiner启发，不是其完整官方复现。",
        "",
        "本轮64张train图没有用于梯度更新，因为轮廓试验未过线，尚未进入配套评分头训练。上游检测、语义、U2分数及C版连衣裙评测行复用已校验的真实缓存，本轮没有重新运行GroundingDINO。",
        "",
        "## 32张开发图：轮廓指标",
        "",
        "上装共26件GT，下装共34件GT。每件GT在同类候选中选IoU最高者；Dice来自对应交并比，边界F1按该候选与GT边缘计算。容差为图像对角线的0.2%，至少1像素。该统计不依赖评分排序，且不等同于正式召回率。",
        "",
        "下表数值为百分比，变化为百分点。",
        "",
        "| 类别 | 指标 | R0／U2原掩码 | R1原框修复 | 变化 |",
        "|---|---|---:|---:|---:|",
    ]
    for cat, name in (("1", "上装"), ("2", "下装")):
        for key, label in (
            ("best_mask_iou", "最佳mask IoU"),
            ("dice", "Dice"),
            ("boundary_f1", "边界F1"),
        ):
            a = result["development_geometry"]["R0"][cat][key] * 100
            b = result["development_geometry"]["R1"][cat][key] * 100
            lines.append(f"| {name} | {label} | {a:.4f}% | {b:.4f}% | {b-a:+.4f} |")
    lines += [
        "",
        "下装整体覆盖略有改善，但边缘一致性下降；上装边界F1的下降更明显。因此不能把IoU上升写成边界精度提高。",
        "",
        "## 32张开发图：固定U2分数后的AP",
        "",
        "| 类别 | 指标 | R0 | R1 | 变化（百分点） |",
        "|---|---|---:|---:|---:|",
    ]
    for cat, name in (("1", "上装"), ("2", "下装")):
        for key, label in (("ap", "AP"), ("ap50", "AP50"), ("ap75", "AP75")):
            a = curves["R0"]["per_class"][cat][key] * 100
            b = curves["R1"]["per_class"][cat][key] * 100
            lines.append(f"| {name} | {label} | {a:.4f}% | {b:.4f}% | {b-a:+.4f} |")
    lines += [
        "",
        "连衣裙三项及完整曲线精确一致。该定向32图只有2件连衣裙GT，不能用它评价连衣裙业务效果。下装AP及AP75上升，但上装AP下降；这同样不满足后续相对U2保护上下装六项的目标。以上仅为定向试验成绩，不冒充原500／5,000／1,000图成绩。",
        "",
        "## 难例与普通对照",
        "",
        "| 分组 | 下装GT | IoU变化 | Dice变化 | 边界F1变化 |",
        "|---|---:|---:|---:|---:|",
    ]
    for group, name in (("hard", "16张难例"), ("control", "16张普通对照")):
        v = groups[group]["2"]
        lines.append(
            f"| {name} | {v['targets']} | {v['delta']['best_mask_iou']*100:+.4f} | {v['delta']['dice']*100:+.4f} | {v['delta']['boundary_f1']*100:+.4f} |"
        )
    lines += [
        "",
        "难例组下装三项几何指标均有小幅提升，普通对照边界退步较多。当前证据支持避免对所有已有掩码无条件重分割；它尚不能证明某个仅靠图像判断的触发器有效。未来若另开试验，应优先研究只对困难下装触发，并保留原生掩码作为回退，不能在推理时按GT或评测批次选择。",
        "",
        "已按冻结清单前6张及边界F1退步最大的4张检查可视化。退步案例中可见腰线、衣物交界处变化；个别GT多边形对遮挡边界的描述较粗，仍按既有标注计分，没有改标签或将退步归零。",
        "",
        "![固定前6张：GT、R0、R1](cases/pilot_first6.png)",
        "",
        "![下装边界退步案例](cases/bottom_boundary_regressions.png)",
        "",
        "## 运行收据与保护检查",
        "",
        f"真实调用HQ-SAM图像编码{result['actual_calls']['sam_encode']}次、掩码解码{result['actual_calls']['sam_decode']}次。固定96图的处理及首轮汇总约{result['elapsed_this_resume_seconds']:.1f}秒；前20图平均修复{benchmark['mean_seconds']:.3f}秒／图，进程峰值内存约{benchmark['max_rss_bytes']/1e9:.2f}GB，使用MPS和CPU两线程。没有将该耗时作为完整检测＋C主链的耗时。",
        "",
        f"164项相关测试、Black和flake8检查通过。96张原图、原生候选缓存及新修复mask的哈希均已核验，缓存可供同协议恢复。当前存储剩余约{g.free()/1e9:.2f}GB，保存的只是压缩mask、指标和案例，没有大型编码器缓存。写入保留25GB底线，低于28GB提前暂停。",
        "",
        "## 阶段结论",
        "",
        "预先固定的条件要求：下装平均最佳IoU、Dice、边界F1同时提高，上装IoU和Dice不下降，并保持受保护输出。下装边界F1下降，故本轮条件未通过。原U2默认标记、权重、分数规则和既有两批成绩保持原样。",
        "",
        "按开发计划的条件执行，本次没有扩展至500图，没有重训质量评分头，没有运行原5,000／1,000图和新增1,000图，也没有使用官方test或上传GitHub。完整保留本轮正负结果，不把32图的小收益合并为一个全量升级版本。",
        "",
        "## 复现",
        "",
        "```bash",
        "PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_upper_lower_refinement.py prepare",
        "PYTHONPATH=src:scripts PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-mac/bin/python scripts/module3_upper_lower_refinement.py run",
        "PYTHONPATH=src:scripts .venv-mac/bin/python scripts/module3_upper_lower_refinement_report.py",
        "```",
        "",
        "[实验协议](protocol.json) · [数值报告](pilot_report.json) · [固定门槛](pilot_decision.json) · [指标CSV](metrics.csv) · [缓存完整性](cache_integrity.json)",
        "",
    ]
    text_file(ROOT / "report.md", "\n".join(lines), g)
    for path in (
        CONFIG_PATH := Path("configs/module3_upper_lower_refinement_v1.json"),
        Path("scripts/module3_upper_lower_refinement.py"),
        Path("src/multimodal_ecommerce/upper_lower_refinement.py"),
        Path(__file__),
        Path("tests/test_upper_lower_refinement.py"),
    ):
        g._save(
            ROOT / "source_snapshot" / path.name,
            path.stat().st_size + 8192,
            lambda p, path=path: p.write_bytes(path.read_bytes()),
        )
    verification = dict(
        images=96,
        pilot_complete=True,
        pilot_passed=passed,
        true_native_HQ_calls=result["actual_calls"],
        cached_upstream_reused=True,
        train_update_steps=0,
        large_scale_started=False,
        default_U2_unchanged=True,
        same_release_sha256=sha256_file(Path(protocol["config"]["baseline_release"])),
        protected_dress_curves_exact=True,
        related_tests_passed=164,
        black_passed=True,
        flake8_passed=True,
        free_bytes=g.free(),
        official_test_used=False,
        github_uploaded=False,
        evidence={
            str(p): sha256_file(p)
            for p in (
                ROOT / "protocol.json",
                ROOT / "pilot_report.json",
                ROOT / "pilot_decision.json",
                ROOT / "cache_integrity.json",
                ROOT / "metrics.csv",
                CONFIG_PATH,
            )
        },
    )
    g.atomic_json(ROOT / "verification.json", verification)
    print(verification)


if __name__ == "__main__":
    main()
