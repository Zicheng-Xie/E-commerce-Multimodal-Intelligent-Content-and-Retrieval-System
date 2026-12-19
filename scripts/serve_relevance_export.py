"""Save the current 62-pair relevance review directly into its fixed answers folder."""

from __future__ import annotations

import argparse
import webbrowser

import httpx

import run  # noqa: F401  # pylint: disable=unused-import
from multimodal_ecommerce.review_save_server import REVIEW_ROOT as ROOT
from multimodal_ecommerce.review_save_server import ReviewSaveServer, ReviewStore
from multimodal_ecommerce.safety import sha256_file
from multimodal_ecommerce.selected_runtime_io import load


def main() -> None:
    """Use task identities from the immutable packet; accept no arbitrary path input."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8792)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    manifest = load(ROOT / "manifest.json")
    if not (ROOT / "human_review/answers").resolve().is_relative_to(ROOT):
        raise ValueError("保存路径偏离指定任务目录")
    if sha256_file(ROOT / "packet.private.json") != manifest["packet_sha256"]:
        raise ValueError("审核任务包已改变")
    tasks = load(ROOT / "packet.private.json")["tasks"]
    batches = {
        f"paired_precision_human_batch_{i//30+1:03d}.csv": [
            t["task_id"] for t in tasks[i : i + 30]
        ]
        for i in range(0, len(tasks), 30)
    }
    token = load(ROOT / "export_service.json")["token"]
    try:
        response = httpx.get(
            f"http://127.0.0.1:{args.port}/health",
            headers={"X-Review-Key": token},
            timeout=2,
            trust_env=False,
        )
        if response.status_code == 200 and response.json().get("ready") is True:
            if args.open:
                webbrowser.open((ROOT / "human_review/index.html").as_uri())
            return
    except httpx.HTTPError:
        pass
    store = ReviewStore(ROOT / "human_review/answers", batches)
    server = ReviewSaveServer(("127.0.0.1", args.port), store, token)
    print(f"CSV 自动保存服务已就绪：127.0.0.1:{server.server_port}", flush=True)
    if args.open:
        webbrowser.open((ROOT / "human_review/index.html").as_uri())
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
