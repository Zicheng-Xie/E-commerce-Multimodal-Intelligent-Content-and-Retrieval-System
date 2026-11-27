"""Render the data/cost preflight; benchmark weights never become candidates."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from module3_expand_subset import dump
from multimodal_ecommerce.segmentation import polygon_mask


def audit(root, categories):
    source = json.loads((root / "data/subsets.json").read_text())
    lookup = {r["image_id"]: r for r in source["train"]}
    selected = json.loads((root / "data/weak_audit_candidates.json").read_text())
    dest = root / "weak_audit"
    dest.mkdir(exist_ok=True)
    receipts = []
    for category, candidates in selected.items():
        panels = []
        for candidate in candidates:
            row = lookup[candidate["image_id"]]
            raw = json.loads(Path(row["annotation_path"]).read_text())
            objects = [o for o in row["objects"] if o["category_id"] == int(category)]
            raw_objects = [
                v
                for v in raw.values()
                if isinstance(v, dict) and v.get("category_id") == int(category)
            ]
            matched_names = all(
                o["category_name"] == categories[category]
                for o in objects + raw_objects
            )
            if not matched_names or len(objects) != len(raw_objects):
                raise ValueError("Raw category mapping mismatch")
            with Image.open(row["image_path"]) as image:
                original = image.convert("RGB")
            overlay = original.copy()
            union = np.zeros((row["height"], row["width"]), dtype=bool)
            for obj in objects:
                union |= np.asarray(
                    polygon_mask((row["width"], row["height"]), obj["polygons"]),
                    dtype=bool,
                )
            overlay.paste(
                Image.new("RGB", overlay.size, (40, 160, 240)),
                mask=Image.fromarray(union.astype("uint8") * 90),
            )
            panel = Image.new("RGB", (600, 325), "white")
            panel.paste(ImageOps.contain(original, (300, 300)), (0, 0))
            panel.paste(ImageOps.contain(overlay, (300, 300)), (300, 0))
            ImageDraw.Draw(panel).text(
                (5, 305),
                f"{row['image_id']} | {category} {categories[category]} | original / GT",
                fill="black",
            )
            name = f"category_{category}_{row['image_id'].replace('/','_')}.png"
            panel.save(dest / name)
            panels.append(panel)
            receipts.append(
                dict(
                    category_id=int(category),
                    image_id=row["image_id"],
                    raw_names_and_instance_count_match=True,
                    automatic_relabel=False,
                    annotation_path=row["annotation_path"],
                    image=name,
                )
            )
        sheet = Image.new("RGB", (1200, 325 * ((len(panels) + 1) // 2)), "white")
        for index, panel in enumerate(panels):
            sheet.paste(panel, ((index % 2) * 600, (index // 2) * 325))
        sheet.save(dest / f"category_{category}_sheet.png")
    dump(dest / "mapping_checks.json", receipts)


def main(root):
    categories = json.loads(
        Path("data/module3_segmentation_official_v2/categories.json").read_text()
    )
    audit(root, categories)
    dist = json.loads((root / "data/distribution.json").read_text())
    performance = json.loads((root / "benchmark/summary.json").read_text())
    exclusions = json.loads((root / "data/exclusions.json").read_text())
    p = performance
    forecast = p["estimate_9epochs"]
    lines = [
        "# 模块三受控扩样与CPU成本预检",
        "",
        "## 与前几轮的关系",
        "",
        "数据v2与工程链路 → BN冻结修正及四图学习检查 → 三组配置对照 → 双种子固定5/9轮复验 → 本轮1000张清单与成本预检 → 下一轮才开展扩样效果实验。",
        "",
        "上轮两个种子的AP增幅均超过1个百分点且AP50不下降，支持进入扩样设计；本轮不新增扩样效果结论。",
        "",
        "## 固定数据清单",
        "",
        "官方划分不变；保留全部原211张，多目标标注完整保留。先按固定哈希顺序补齐每类50个实例，再按哈希补足1000张。验证继续使用原106张。按图像字节哈希去重，不声称完成近重复或同商品家族审计。",
        "",
        "|类别|原211张实例数|新1000张实例数|106张验证实例数|",
        "|---|---:|---:|---:|",
    ]
    for c in range(1, 14):
        key = str(c)
        lines.append(
            f"|{categories[key]}|{dist['original_train']['categories'].get(key,0)}|{dist['expanded_train']['categories'].get(key,0)}|{dist['validation']['categories'].get(key,0)}|"
        )
    lines += [
        "",
        f"1000张共{dist['expanded_train']['instances']}个实例；本次字节冲突排除记录{len(exclusions['records'])}条。完整扫描191,961条train记录，图像与标注校验共1106对。遮挡、视角、scale/zoom与尺寸分布见[data/distribution.json](data/distribution.json)。",
        "",
        "该清单保留旧的覆盖抽样并增加最低类别覆盖要求，不代表官方train的自然分布。未来扩样实验还会增加更新次数，不能把全部收益归因于数据量。",
        "",
        "## 弱类核对",
        "",
        "背心实例22→77，长袖上衣25→167。各按固定哈希选择6张图，原始标注ID、名称与统一记录的实例数逐项一致；生成12张原图/GT图及2张联系表供语义复核。本轮不自动改标签。",
        "",
        "[背心联系表](weak_audit/category_5_sheet.png) · [长袖上衣联系表](weak_audit/category_2_sheet.png)",
        "",
        "视觉抽查还记录了两张长袖/短袖边界样例及一张背心/连衣裙边界样例，见[视觉复核记录](weak_audit/visual_review.json)。这些是疑问，不是确定错标；本轮未修改标签、排除原记录或改变清单。后续先确认类别口径，再决定是否需要独立数据修订版本。",
        "",
        "## CPU性能与资源",
        "",
        "独立临时模型从官方权重初始化；CPU、2线程、batch=1，256/384，lr=0.001，backbone及BN冻结。先5次预热，再测50次真实训练更新；推理独立预热5张、测50张，再运行完整106张流式评测。训练按图像面积三分位与目标数分层，纳入最大面积及最多目标图片。",
        "",
        "|项目|实测|",
        "|---|---:|",
        f"|训练读取/栅格化均值|{p['training']['data_seconds']['mean']*1000:.2f} ms/图|",
        f"|训练计算均值|{p['training']['compute_seconds']['mean']*1000:.2f} ms/图|",
        f"|训练端到端 p50 / p95|{p['training']['total_seconds']['p50']*1000:.2f} / {p['training']['total_seconds']['p95']*1000:.2f} ms/图|",
        f"|按1000张各层占比加权训练均值|{p['weighted_training_seconds_per_image']:.4f} 秒/图|",
        f"|推理端到端均值 / p95|{p['inference']['total_seconds']['mean']*1000:.2f} / {p['inference']['total_seconds']['p95']*1000:.2f} ms/图|",
        f"|106张流式验证（含GT、压缩落盘、AP计算）|{p['streaming_validation_seconds']:.2f} 秒|",
        f"|进程生命周期RSS高水位|{p['process_max_rss_bytes']/2**30:.2f} GiB|",
        f"|单份模型/优化器状态|{p['checkpoint_bytes']/2**20:.2f} MiB|",
        f"|九轮checkpoint及验证NPZ估算|{p['storage_9epochs_bytes']/2**30:.2f} GiB|",
        f"|1000张×9轮原始耗时估计|{forecast['raw_seconds']/60:.1f} 分钟|",
        f"|增加30%余量后的规划值|{forecast['planning_seconds']/60:.1f} 分钟|",
        "",
        "估计包括9000次更新、每轮106张验证和一次状态保存；不包括重新扫描全量数据及所有额外分析。存储估算不含原始数据、官方权重、额外可视化和备份。RSS是该独立基准进程的生命周期高水位，不是显存、全量训练峰值或全机剩余内存。短基准的缓存、预测数量和后台负载会影响估计，30%不是完成时间保证。",
        "",
        "## 判断与下一步",
        "",
    ]
    if p["fits_30_minute_cpu_training_budget"]:
        lines.append(
            "当前估计适合在单独授权的30分钟CPU预算内尝试1000张九轮训练；仍需保留预算中断恢复，不自动执行。"
        )
    else:
        lines.append(
            "当前1000张九轮预计超出30分钟预算。建议下一轮仍使用本机CPU，单独分配60分钟上限后开展扩样效果实验；这个规模暂不需要先租GPU。当前训练配置仍保留1800秒上限，下一轮如采用60分钟方案应另存3600秒新配置并记录新哈希；本轮未更改训练预算或执行该实验。"
        )
    lines += [
        "",
        "下一轮从官方权重、种子42重新初始化，保持学习率、分辨率及冻结策略，训练九轮并逐轮在相同106张上评测。报告图片数、更新次数、AP/AP50、弱类与耗时；不同时加入类别采样或局部解冻。完整官方validation、正式test、语言定位、属性和问答继续位于后续阶段。",
        "",
        "临时基准只执行55次更新，权重标记benchmark_only，不作候选、不接续扩样训练、不用其AP宣称效果提升。本轮不租服务器、不使用test、不上传GitHub。",
        "",
        "## 工程与复现",
        "",
        "`module3_expand_subset.py`生成清单，`module3_scale_benchmark.py`测量性能，`module3_scale_report.py`生成本报告。通用实验入口支持配置声明规模及证书哈希；未声明时保持旧211/106规则。`--validate-only`会核验全部输入，不初始化模型。",
        "",
        "[清单manifest](data/manifest.json) · [实测原始收据](benchmark/summary.json) · [确定性复核](reproducibility.json) · [扩样配置预检](config_validation.json) · [旧配置兼容预检](legacy_validation.json)",
    ]
    (root / "progress.md").write_text("\n".join(lines) + "\n")
    print("Wrote preflight progress.md and deterministic weak-class audit images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
