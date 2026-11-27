"""Finalize verified original HQ-SAM assets, without converted-model substitution."""

import hashlib, json, subprocess
from pathlib import Path

CACHE = Path(".cache/module3_grounded")
SHA = "14a9d662cd6f5a9c2dba6d40ab0058d88d287e4a18fd6fdc6ad5fb1a3fdeaa57"
SIZE = 379335069


def main():
    native = CACHE / "sam_hq_vit_b.pth"
    if not native.exists():
        part = native.with_suffix(".part")
        subprocess.run(
            [
                "curl",
                "-fL",
                "--connect-timeout",
                "10",
                "--max-time",
                "1800",
                "--retry",
                "3",
                "-C",
                "-",
                "https://hf-mirror.com/lkeab/hq-sam/resolve/09b02a333b37772133eff3997bdba997867374b7/sam_hq_vit_b.pth",
                "-o",
                str(part),
            ],
            check=True,
        )
        part.replace(native)
    if (
        native.stat().st_size != SIZE
        or hashlib.sha256(native.read_bytes()).hexdigest() != SHA
    ):
        raise ValueError(
            "Native checkpoint incomplete or does not match published LFS hash"
        )
    source = Path("vendor/hq_sam")
    metadata = json.loads((source / "upstream.json").read_text())
    folder = CACHE / "hqsam_native"
    folder.mkdir(exist_ok=True)
    link = folder / "sam_hq_vit_b.pth"
    if not link.exists():
        link.symlink_to(Path("..") / "sam_hq_vit_b.pth")
    obj = dict(
        repository="https://github.com/SysCV/sam-hq",
        revision=metadata["revision"],
        weight_repository="https://huggingface.co/lkeab/hq-sam",
        weight_revision="09b02a333b37772133eff3997bdba997867374b7",
        published_lfs_sha256=SHA,
        files={"sam_hq_vit_b.pth": SHA},
        source_dir=str(source),
        source_files=metadata["files"],
    )
    (folder / "assets.json").write_text(json.dumps(obj, indent=2) + "\n")
    print("NATIVE_ASSETS_READY", SHA)


if __name__ == "__main__":
    main()
