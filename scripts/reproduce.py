"""Rerun the evidence tier in one command and check it against the results on disk.

    uv run python scripts/reproduce.py

Works from any directory. Needs no API keys and no GPU; takes about a minute.
Runs, in order:

    01_download_data.py    fetch the four dataset files, or sha256-verify them
    11_fewshot_draw.py     redraw the few-shot exemplars, compare with prompts/
    12_billing_check.py    compare the runs' tokens and prices with evidence/billing/
    02_eda.py              recount the splits            -> results/eda.json
    99_compile_results.py  recompute every run's metrics -> results/summary.{csv,md}
    06_analysis.py         recompute CIs, differences    -> results/analysis/
    07_figures.py          re-render the three figures   -> results/figures/
    08_error_analysis.py   recount the error analysis    -> results/error_analysis/
    09_latency.py          summarise the latency runs    -> results/latency/
    10_detectable_difference.py  rerun the bootstrap for the detectable differences
                                                         -> results/precision/

Each regenerated file is then compared with the copy that was on disk before
the run (in a clean checkout, the committed copy):

    CSV and Markdown  byte for byte, after normalising line endings
    JSON              as parsed data, ignoring created_utc and git_commit,
                      which record when and from which commit a file was made
    PNG               pixel for pixel; compression bytes vary by platform
    PDF               not compared; PDF bytes vary by platform, and each PDF
                      draws the same data as its PNG twin

If every file matches, the script restores the files it rewrote, so a clean
checkout stays clean, and exits 0. If any file differs, it leaves the
regenerated files in place for `git diff -- results/` and exits 1.
"""

from __future__ import annotations

import json
import subprocess
import sys
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageChops

REPO = Path(__file__).resolve().parents[1]
STEPS = [
    "scripts/01_download_data.py",
    "scripts/11_fewshot_draw.py",
    "scripts/12_billing_check.py",
    "scripts/02_eda.py",
    "scripts/99_compile_results.py",
    "scripts/06_analysis.py",
    "scripts/07_figures.py",
    "scripts/08_error_analysis.py",
    "scripts/09_latency.py",
    "scripts/10_detectable_difference.py",
]
CHECKED_GLOBS = [
    "results/eda.json",
    "results/summary.csv",
    "results/summary.md",
    "results/analysis/*.csv",
    "results/analysis/*.json",
    "results/error_analysis/*.csv",
    "results/latency/*.csv",
    "results/precision/*.csv",
    "results/figures/*.png",
    "results/figures/*.json",
]
RESTORED_GLOBS = ["results/figures/*.pdf"]
VOLATILE_KEYS = {"created_utc", "git_commit"}


def collect(globs: list[str]) -> dict[Path, bytes]:
    return {p: p.read_bytes() for g in globs for p in sorted(REPO.glob(g)) if p.is_file()}


def same_content(path: Path, before: bytes, after: bytes) -> bool:
    if path.suffix == ".json":
        old, new = json.loads(before), json.loads(after)
        for key in VOLATILE_KEYS:
            old.pop(key, None)
            new.pop(key, None)
        return bool(old == new)
    if path.suffix == ".png":
        old_img = Image.open(BytesIO(before)).convert("RGBA")
        new_img = Image.open(BytesIO(after)).convert("RGBA")
        if old_img.size != new_img.size:
            return False
        # getbbox() alone reads only the alpha channel of an RGBA image and misses colour changes.
        return ImageChops.difference(old_img, new_img).getbbox(alpha_only=False) is None
    return before.replace(b"\r\n", b"\n") == after.replace(b"\r\n", b"\n")


def main() -> int:
    expected = collect(CHECKED_GLOBS)
    restorable = {**expected, **collect(RESTORED_GLOBS)}
    if not expected:
        print("No results on disk to compare against. Run this from a checkout of the repo.")
        return 1

    for step in STEPS:
        print(f"\n=== {step} ===", flush=True)
        if subprocess.run([sys.executable, step], cwd=REPO, check=False).returncode != 0:
            print(f"\n{step} failed; stopping. The files under results/ may be partly rewritten.")
            return 1

    regenerated = collect(CHECKED_GLOBS)
    mismatches = [p for p in expected if p not in regenerated
                  or not same_content(p, expected[p], regenerated[p])]
    unexpected = [p for p in regenerated if p not in expected]

    print("\n=== comparison ===")
    if mismatches or unexpected:
        for p in mismatches:
            print(f"  DIFFERS  {p.relative_to(REPO).as_posix()}")
        for p in unexpected:
            print(f"  NEW      {p.relative_to(REPO).as_posix()}")
        print("\nThe regenerated files stay in place; inspect them with `git diff -- results/`.")
        return 1

    for path, content in restorable.items():
        path.write_bytes(content)
    print(f"All {len(expected)} checked files match the results on disk. "
          "Rewritten files restored; the working tree is as it was.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
