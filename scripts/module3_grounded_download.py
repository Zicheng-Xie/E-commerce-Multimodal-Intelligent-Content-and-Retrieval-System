"""Fetch pinned, public model assets; transport retries never modify other packages."""

import json, subprocess, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/module3_grounded"
MODELS = {
    "dino": (
        "IDEA-Research/grounding-dino-tiny",
        "a2bb814dd30d776dcf7e30523b00659f4f141c71",
        [
            "config.json",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "vocab.txt",
            "model.safetensors",
        ],
    ),
}
EXPECTED_WEIGHTS = {
    "dino": "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3",
}


def main():
    for key, (repo, revision, files) in MODELS.items():
        folder = CACHE / key
        folder.mkdir(parents=True, exist_ok=True)
        for name in files:
            path = folder / name
            if path.exists():
                if name == "model.safetensors":
                    with path.open("rb") as handle:
                        header_length = int.from_bytes(handle.read(8), "little")
                        header = json.loads(handle.read(header_length))
                    expected_size = (
                        8
                        + header_length
                        + max(
                            v["data_offsets"][1]
                            for k, v in header.items()
                            if k != "__metadata__"
                        )
                    )
                    if path.stat().st_size != expected_size:
                        raise ValueError("Model download is incomplete: " + str(path))
                continue
            temp = folder / (name + ".part")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--connect-timeout",
                    "10",
                    "--max-time",
                    "1800",
                    "--retry",
                    "3",
                    "-C",
                    "-",
                    "https://hf-mirror.com/"
                    + repo
                    + "/resolve/"
                    + revision
                    + "/"
                    + name,
                    "-o",
                    str(temp),
                ],
                check=True,
            )
            temp.replace(path)
        manifest = {
            "repository": repo,
            "revision": revision,
            "origin": "https://huggingface.co/" + repo,
            "transport": "https://hf-mirror.com",
            "files": {
                name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
                for name in files
            },
        }
        if manifest["files"]["model.safetensors"] != EXPECTED_WEIGHTS[key]:
            raise ValueError("Weight differs from published LFS SHA-256")
        manifest["published_lfs_sha256"] = EXPECTED_WEIGHTS[key]
        (folder / "assets.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print("ASSETS_READY", key, flush=True)

    import sys

    subprocess.run(
        [sys.executable, str(ROOT / "scripts/module3_grounded_fetch_native.py")],
        check=True,
        cwd=ROOT,
    )
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/module3_grounded_native_assets.py")],
        check=True,
        cwd=ROOT,
    )


if __name__ == "__main__":
    main()
