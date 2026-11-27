"""Retrieve the minimal unmodified upstream HQ-SAM package at a pinned commit."""

import json, subprocess, base64, hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CACHE = Path(".cache/module3_grounded")
TARGET = Path("vendor/hq_sam")
SHA = "e696978d60352dc9a26b12631cd91781502c6546"


def fetch(row):
    path = TARGET / row["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    out = CACHE / (row["sha"] + ".blob.json")
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--connect-timeout",
            "10",
            "--max-time",
            "60",
            "--retry",
            "2",
            "https://api.github.com/repos/SysCV/sam-hq/git/blobs/" + row["sha"],
            "-o",
            str(out),
        ],
        check=True,
    )
    obj = json.loads(out.read_text())
    content = base64.b64decode(obj["content"])
    assert (
        hashlib.sha1(
            b"blob " + str(len(content)).encode() + b"\0" + content
        ).hexdigest()
        == row["sha"]
    )
    path.write_bytes(content)
    print("UPSTREAM_FILE", row["path"], flush=True)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    if not (CACHE / "hqsam-tree.json").exists():
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--connect-timeout",
                "10",
                "--max-time",
                "120",
                "https://api.github.com/repos/SysCV/sam-hq/git/trees/"
                + SHA
                + "?recursive=1",
                "-o",
                str(CACHE / "hqsam-tree.json"),
            ],
            check=True,
        )
    tree = json.loads((CACHE / "hqsam-tree.json").read_text())["tree"]
    rows = [
        r
        for r in tree
        if r["type"] == "blob"
        and (
            (r["path"].startswith("segment_anything/") and r["path"].endswith(".py"))
            or r["path"] == "LICENSE"
        )
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, rows))
    (TARGET / "upstream.json").write_text(
        json.dumps(
            dict(
                repository="https://github.com/SysCV/sam-hq",
                revision=SHA,
                files={r["path"]: r["sha"] for r in rows},
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
