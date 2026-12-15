"""Fixed accepted/fallback examples from the completed development diagnosis."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion

from module3_joint_data import load_cache
from module3_semantic_v3_data import Data
from multimodal_ecommerce.dress_inference import read
from multimodal_ecommerce.grounded_segmentation import gt_arrays, mapped_row
from multimodal_ecommerce.joint_storage import StorageGuard

ROOT = Path("artifacts/module3_lower_selective_refinement_v1")


def main():
    g = StorageGuard(ROOT / "storage")
    protocol = read(ROOT / "protocol.json")
    files = [
        p
        for p in (ROOT / "evaluation").glob("development_B2_42_*.json")
        if not p.name.endswith("_decisions.json")
    ]
    if len(files) != 1:
        raise ValueError("A single fixed B2 development result is required")
    info = read(files[0])
    decisions = read(files[0].with_name(files[0].stem + "_decisions.json"))["decisions"]
    accepted = sorted(
        (r for r in decisions if any(r["accept"])), key=lambda r: r["image_id"]
    )[:3]
    fallback = sorted(
        (r for r in decisions if r["indices"] and not any(r["accept"])),
        key=lambda r: r["image_id"],
    )[:3]
    data = Data()
    rows = {r["image_id"]: r for r in data.rows("development")}
    records = {r["image_id"]: r for r in data.records("development")}
    index = [
        "# 下装边界带与收益选择器开发案例",
        "",
        "固定规则：接受修改和全部回退两组分别按图像ID排序，取前3张；均须有下装候选。案例选择不使用GT好坏。GT仅用于离线展示与修改记账。模型输出的probability不是已校准准确率。",
        "",
    ]
    summaries = []
    try:
        for kind, group in (("accepted", accepted), ("fallback", fallback)):
            for choice in group:
                image_id = choice["image_id"]
                row = rows[image_id]
                pool, _ = load_cache(
                    Path(protocol["config"]["source_study"]),
                    "C",
                    "development",
                    records[image_id],
                    protocol["old_C_execution"],
                )
                g0 = pool["branches"] == "G0"
                labels = np.asarray(records[image_id]["labels"])
                original = pool["masks"][g0][labels == 2]
                path = (
                    ROOT
                    / "features/development"
                    / (image_id.replace("/", "_") + ".npz")
                )
                with np.load(path, allow_pickle=False) as z:
                    shape = tuple(z["mask_shape"])
                    masks = np.unpackbits(
                        z["mask_bits"], axis=-1, count=shape[-1]
                    ).astype(bool)
                    if not np.array_equal(z["ids"], choice["indices"]):
                        raise ValueError("Case order mismatch")
                    accept = np.asarray(choice["accept"], bool)
                    selected = np.where(accept[:, None, None], masks, original)
                    counts = dict(
                        modified=int(accept.sum()),
                        positive=int((accept & z["y"]).sum()),
                        harmful=int((accept & z["harm"]).sum()),
                    )
                gl, gm, gb = gt_arrays(mapped_row(row))
                truth = gm[gl == 2]
                with Image.open(row["image_path"]) as im:
                    rgb = np.asarray(im.convert("RGB"))
                detector_boxes = pool["boxes"][g0][labels == 2]
                allboxes = np.concatenate((detector_boxes, gb[gl == 2]), axis=0)
                h, w = rgb.shape[:2]
                x0, y0 = np.floor(allboxes[:, :2].min(0)).astype(int)
                x1, y1 = np.ceil(allboxes[:, 2:].max(0)).astype(int)
                mx, my = max(2, int((x1 - x0) * 0.08)), max(2, int((y1 - y0) * 0.08))
                x0, y0 = max(0, x0 - mx), max(0, y0 - my)
                x1, y1 = min(w, x1 + mx), min(h, y1 + my)
                canvas = Image.new("RGB", (1200, 390), "white")
                draw = ImageDraw.Draw(canvas)
                for col, (name, value) in enumerate(
                    (
                        ("GT", truth),
                        ("U2 / B0", original),
                        ("boundary / B1", masks),
                        ("selective / B2", selected),
                    )
                ):
                    mask = value.any(axis=0) if len(value) else np.zeros((h, w), bool)
                    view = rgb.copy()
                    view[mask] = (
                        0.65 * view[mask] + 0.35 * np.array([245, 125, 40])
                    ).astype(np.uint8)
                    view[mask & ~binary_erosion(mask)] = [215, 65, 10]
                    tile = Image.fromarray(view[y0:y1, x0:x1])
                    tile.thumbnail((294, 330))
                    canvas.paste(
                        tile,
                        (
                            col * 300 + (300 - tile.width) // 2,
                            35 + (330 - tile.height) // 2,
                        ),
                    )
                    draw.text((col * 300 + 8, 10), name, fill="black")
                draw.text(
                    (8, 372),
                    f"{image_id}  {kind}  modified={counts['modified']}  positive={counts['positive']}  harmful={counts['harmful']}",
                    fill="black",
                )
                dest = ROOT / "cases" / (image_id.replace("/", "_") + ".png")
                g._save(dest, 2_000_000, lambda p: canvas.save(p, format="PNG"))
                index += [
                    f"## {image_id} / {kind}",
                    "",
                    f"probability：{choice['probabilities']}；离线记账：{counts}。",
                    "",
                    f"![{image_id}]({dest.name})",
                    "",
                ]
                summaries.append(
                    dict(
                        image_id=image_id,
                        kind=kind,
                        probabilities=choice["probabilities"],
                        counts=counts,
                    )
                )
    finally:
        data.close()
    text = "\n".join(index).encode("utf-8")
    g._save(ROOT / "cases/index.md", len(text) + 8192, lambda p: p.write_bytes(text))
    g.atomic_json(
        ROOT / "cases/manifest.json",
        dict(
            rule="first_three_each_by_image_ID_without_GT_selection",
            identity=info["identity"],
            cases=summaries,
        ),
    )
    print("CASES", len(summaries), ROOT / "cases/index.md")


if __name__ == "__main__":
    main()
