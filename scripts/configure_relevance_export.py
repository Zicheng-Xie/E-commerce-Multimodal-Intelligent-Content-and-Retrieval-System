"""Enable fixed-directory export on existing review pages without changing answers."""

from __future__ import annotations

import json
import re
import secrets
import shutil

import run  # noqa: F401  # pylint: disable=unused-import
from multimodal_ecommerce.human_audit_ui import ASSETS
from multimodal_ecommerce.review_save_server import REVIEW_ROOT as ROOT
from multimodal_ecommerce.safety import PROJECT_ROOT, sha256_file
from multimodal_ecommerce.selected_runtime_io import atomic_json, load


def main() -> None:
    """Patch presentation assets only; preserve task IDs, localStorage keys and CSVs."""
    if (
        sha256_file(ROOT / "packet.private.json")
        != load(ROOT / "manifest.json")["packet_sha256"]
    ):
        raise ValueError("Frozen review packet changed")
    config_path = ROOT / "export_service.json"
    if not config_path.exists():
        atomic_json(config_path, {"token": secrets.token_urlsafe(32), "port": 8792})
    config = load(config_path)
    review = ROOT / "human_review"
    payload = json.dumps(
        {
            "token": config["token"],
            "endpoint": f"http://127.0.0.1:{config['port']}",
            "directory": str(review / "answers"),
        },
        ensure_ascii=False,
    ).replace("<", "\\u003c")
    injection = (
        '<script id="review-export-config" type="application/json">'
        + payload
        + '</script><script src="review_export_save.js"></script>'
    )
    for page in [review / "index.html", *sorted(review.glob("batch_*.html"))]:
        text = page.read_text()
        text = re.sub(
            r'<script id="review-export-config".*?</script>'
            r'<script src="review_export_save.js"></script>',
            "",
            text,
            flags=re.S,
        )
        hook = '<script src="human_audit.js"></script>'
        text = (
            text.replace(hook, injection + hook) if hook in text else text + injection
        )
        text = text.replace("导出本批已完成答案 CSV", "导出并保存到 answers")
        text = text.replace(
            "将导出的文件放入本目录 answers 文件夹；同一批修改后覆盖原文件，不要保留重复副本。",
            "点击导出后自动写入指定目录，看到“已保存”提示后再关闭页面。同批重复导出自动合并，并保留较新判断。",
        )
        text = text.replace(
            "同批再次导出请覆盖旧文件。", "同批再次导出会自动合并，并保留较新判断。"
        )
        text = re.sub(
            r"(?:点击导出后自动)+保存到本目录 answers/ 文件夹",
            "自动保存到本目录 answers/ 文件夹",
            text,
        )
        text = text.replace(
            "完成一批后导出 CSV，保存到本目录 answers/ 文件夹",
            "完成一批后点击导出，CSV 将自动保存到本目录 answers/ 文件夹",
        )
        page.write_text(text)
    for name in ["human_audit.js", "review_export_save.js"]:
        shutil.copyfile(ASSETS / name, review / name)
    launcher = PROJECT_ROOT / "启动相关性审核自动保存.command"
    launcher.write_text(
        '#!/bin/zsh\ncd "$(dirname "$0")" || exit 1\n'
        "exec .venv-mac/bin/python scripts/serve_relevance_export.py --open\n"
    )
    launcher.chmod(0o755)
    print("已启用固定目录导出；原任务、浏览器暂存键及现有 CSV 不变。")


if __name__ == "__main__":
    main()
