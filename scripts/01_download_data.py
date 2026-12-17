"""Fetch the NewsMTSC files this thesis uses into data/raw/NewsMTSC/rw/
(or $BT_DATA_ROOT/rw/ when that variable is set).

Everything comes from Hamborg's own repository, pinned to the commit the
Hugging Face mirror also pins, so the dev/test split is the author's and the
content is immutable:

  train/dev/test  NewsSentiment/experiments/default/datasets/newsmtsc-rw-hf/
  devtest         NewsSentiment/controller_data/datasets/NewsMTSC-dataset/devtest_rw.jsonl

dev (343) + test (803) partition devtest (1,146 instances) exactly. The
published GRU-TSC F1m of 83.1 refers to the full devtest set.

Files already on disk are checksum-verified instead of re-downloaded, so this
doubles as an integrity check. On any failure it prints manual fallbacks and
exits 1. Dataset: Hamborg & Donnay (2021), MIT license; cite the paper.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

COMMIT = "6b838e00f54423c253806327a0ae24dbffa24c9e"
RAW_BASE = f"https://raw.githubusercontent.com/fhamborg/NewsMTSC/{COMMIT}"
HF_DIR = "NewsSentiment/experiments/default/datasets/newsmtsc-rw-hf"
DEVTEST_PATH = "NewsSentiment/controller_data/datasets/NewsMTSC-dataset/devtest_rw.jsonl"
# Same default and override as bt_eval.data.data_root(), so the loaders read
# exactly the folder this script fills.
TARGET = Path(os.environ.get("BT_DATA_ROOT", "data/raw/NewsMTSC")) / "rw"

# name -> (repo path, sha256, expected line count)
FILES: dict[str, tuple[str, str, int]] = {
    "train.jsonl": (
        f"{HF_DIR}/train.jsonl",
        "e78c7964aad1d5b7dbc66cb3a05d5885dbf2e29a2a3171f0d75b497bf18f3621",
        8739,
    ),
    "dev.jsonl": (
        f"{HF_DIR}/dev.jsonl",
        "78b5dde35a97b452035c07c142fac5ecf44dd998217921cff62a1519ed01e952",
        343,
    ),
    "test.jsonl": (
        f"{HF_DIR}/test.jsonl",
        "9bb6bf992bda28dda7eb0508a55964dbdd1b4a4a0dcc66f5c5417943a854eb2b",
        803,
    ),
    "devtest.jsonl": (
        DEVTEST_PATH,
        "c915d6461625cc610a43fd0bac7a25dddfc1252e1331a4bfb7cc30e75b35982a",
        1067,
    ),
}

FALLBACK = f"""
Manual fallbacks, in order of preference:
  1. Open each URL in a browser and save into {TARGET.as_posix()}/ under the
     names train.jsonl, dev.jsonl, test.jsonl, devtest.jsonl:
       {RAW_BASE}/{HF_DIR}/train.jsonl
       {RAW_BASE}/{HF_DIR}/dev.jsonl
       {RAW_BASE}/{HF_DIR}/test.jsonl
       {RAW_BASE}/{DEVTEST_PATH}
  2. Sparse-clone the repo and copy the same four files:
       git clone --depth 1 --filter=blob:none --sparse https://github.com/fhamborg/NewsMTSC
       cd NewsMTSC && git sparse-checkout set {HF_DIR} NewsSentiment/controller_data/datasets/NewsMTSC-dataset
Then rerun this script; it verifies whatever it finds.
"""


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def line_count(path: Path) -> int:
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def fetch(url: str, dest: Path) -> None:
    print(f"Downloading {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "bt-eval/0.1"})
    with urllib.request.urlopen(request, timeout=120) as resp, dest.open("wb") as f:
        f.write(resp.read())


def main() -> int:
    TARGET.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"source_repo": "https://github.com/fhamborg/NewsMTSC", "commit": COMMIT}
    failures = 0

    for name, (repo_path, expected_sha, expected_lines) in FILES.items():
        dest = TARGET / name
        if not dest.exists():
            try:
                fetch(f"{RAW_BASE}/{repo_path}", dest)
            except Exception as e:  # noqa: BLE001  (fail loudly with instructions)
                print(f"ERROR downloading {name}: {e}")
                failures += 1
                continue
        sha, lines = sha256_of(dest), line_count(dest)
        ok = sha == expected_sha and lines == expected_lines
        status = "OK" if ok else "MISMATCH"
        print(f"  {name}: {lines} lines, sha256={sha[:12]}... {status}")
        if not ok:
            print(f"    expected {expected_lines} lines, sha256={expected_sha[:12]}...")
            failures += 1
        manifest[name] = {
            "source": f"{RAW_BASE}/{repo_path}",
            "sha256": sha,
            "lines": lines,
            "verified": ok,
        }

    (TARGET.parent / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if failures:
        print(FALLBACK)
        return 1
    print(
        "\nAll four files verified against the pinned commit. "
        "Next: uv run python scripts/02_eda.py (expect test: 803 instances / 747 sentences)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
