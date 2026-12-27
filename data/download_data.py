#!/usr/bin/env python3
"""Fetch JF17K and HotpotQA from public repositories at pinned commits and check their hashes.

Data are not redistributed here. JF17K (Wen et al., 2016) comes from the HypE repository;
HotpotQA (Yang et al., 2018) is the 1,000-question sample from the HippoRAG repository.
"""
import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = {
    "jf17k": ("https://github.com/ServiceNow/HypE", "2fecf70ecc312ded4cc3f2539e34b41436a2a5a0", {
        "data/JF17K/train.txt": "d602fcd7a447e7e94a701b55c4887d83db52f5a6dc7b0946fc543842f453d27e",
        "data/JF17K/valid.txt": "a32edb4e155653767c8b47b2f04453b08e933ce198522ef873ddbe4e2fc18fef",
        "data/JF17K/test.txt": "0d3732305a7cb862a48d00870fdeae83332ab42d505983fb6eb0f931df7714dd"}),
    "hotpotqa": ("https://github.com/OSU-NLP-Group/HippoRAG", "d5c8329422e0a0b834a15874545cb6a74b4f9b26", {
        "reproduce/dataset/hotpotqa.json": "3ad9c0bcbf93f41d7004ca6007049c904d2605046b314a2f7ecfb379c64cba6d"}),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    for name, (url, commit, files) in SOURCES.items():
        out = HERE / name
        if all((out / Path(f).name).exists() and sha256(out / Path(f).name) == h for f, h in files.items()):
            print(f"{name}: already present")
            continue
        out.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            def git(*args):
                subprocess.run(["git", "-C", tmp, *args], check=True)
            git("init", "-q")
            git("fetch", "-q", "--depth", "1", url, commit)
            git("checkout", "-q", "FETCH_HEAD", "--", *files)
            for f, h in files.items():
                if sha256(Path(tmp) / f) != h:
                    print(f"{name}: unexpected content in {f}", file=sys.stderr)
                    return 1
                shutil.copy(Path(tmp) / f, out / Path(f).name)
        print(f"{name}: downloaded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
