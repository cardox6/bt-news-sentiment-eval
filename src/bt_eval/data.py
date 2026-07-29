"""NewsMTSC loading and normalization.

The release ships two line schemas and this loader reads both:
  flat    one instance per line: sentence, mention, from, to, polarity, id
  nested  one sentence per line with a `targets` list

Layout under data/raw/NewsMTSC/ (created by scripts/01_download_data.py):
  rw/train.jsonl    8,739 instances, flat    exemplars + fine-tuning
  rw/dev.jsonl        343 instances, flat    prompt development, FT validation
  rw/test.jsonl       803 instances, flat    the thesis test set
  rw/devtest.jsonl  1,067 sentences, nested  dev + test as published; the set
                                             the GRU-TSC 83.1 was computed on

dev and test are Hamborg's own split of devtest (disjoint, union equals
devtest exactly; the Hugging Face dataset mirrors the same files). Polarity
comes as {-1, 0, 1} in flat files and {2, 4, 6} in nested ones; both
normalize to {-1, 0, 1} here.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

LABEL_MAP = {"positive": 1, "neutral": 0, "negative": -1}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}
_POLARITY_NORM = {-1: -1, 0: 0, 1: 1, 2: -1, 4: 0, 6: 1}
VALID_SUBSETS = ("rw", "mt")
VALID_SPLITS = ("train", "dev", "test", "devtest")


def data_root() -> Path:
    """Dataset location; override with the BT_DATA_ROOT env var."""
    return Path(os.environ.get("BT_DATA_ROOT", "data/raw/NewsMTSC"))


@dataclass(frozen=True)
class Example:
    sentence: str          # full sentence text
    mention: str           # the target's mention text (e.g. a politician's name)
    span: tuple[int, int]  # character offsets (from, to) of the target within sentence
    label: int             # -1 negative, 0 neutral, +1 positive
    sentence_id: str

    @property
    def left(self) -> str:
        return self.sentence[: self.span[0]]

    @property
    def right(self) -> str:
        return self.sentence[self.span[1] :]

    def triple(self) -> tuple[str, str, str]:
        """(left, target, right): the format NewsSentiment expects.

        Built from offsets, not .find(): political news repeats names in one
        sentence, so string search would hit the wrong occurrence.
        """
        return self.left, self.sentence[self.span[0] : self.span[1]], self.right


def _norm_polarity(raw: object) -> int:
    value = int(float(raw))  # some releases store floats
    if value not in _POLARITY_NORM:
        raise ValueError(
            f"Unexpected polarity value {raw!r}; if a release adds encodings, extend _POLARITY_NORM."
        )
    return _POLARITY_NORM[value]


def _from_flat(record: dict) -> Example:
    return Example(
        sentence=record["sentence"],
        mention=record["mention"],
        span=(int(record["from"]), int(record["to"])),
        label=_norm_polarity(record["polarity"]),
        sentence_id=str(record["id"]),
    )


def _from_nested(record: dict) -> list[Example]:
    sentence = record.get("sentence") or record["sentence_normalized"]
    sent_id = str(record.get("id") or record.get("primary_gid") or "")
    out = []
    for t in record["targets"]:
        out.append(
            Example(
                sentence=sentence,
                mention=t["mention"],
                span=(int(t["from"]), int(t["to"])),
                label=_norm_polarity(t["polarity"]),
                sentence_id=str(t.get("Input.gid") or t.get("gid") or sent_id),
            )
        )
    return out


def parse_jsonl(path: Path) -> list[Example]:
    examples: list[Example] = []
    with path.open("r", encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            try:
                if "targets" in record:
                    examples.extend(_from_nested(record))
                else:
                    examples.append(_from_flat(record))
            except KeyError as e:
                raise KeyError(
                    f"{path.name}:{n}: missing key {e}; found keys {sorted(record)}. "
                    "The release schema differs from what data.py expects; adjust the loader."
                ) from e
    return examples


def load_newsmtsc(
    subset: str = "rw", split: str = "test", root: Path | None = None
) -> list[Example]:
    if subset not in VALID_SUBSETS:
        raise ValueError(f"subset must be one of {VALID_SUBSETS}, got {subset!r}")
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")
    root = root or data_root()
    path = root / subset / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `uv run python scripts/01_download_data.py` first, "
            "or point BT_DATA_ROOT at a folder that contains rw/train.jsonl, rw/dev.jsonl, "
            "rw/test.jsonl and rw/devtest.jsonl."
        )
    return parse_jsonl(path)
