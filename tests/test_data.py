from pathlib import Path

import pytest

from bt_eval.data import Example, load_newsmtsc, parse_jsonl

FIXTURES = Path(__file__).parent / "fixtures"


def test_flat_schema_parses() -> None:
    examples = parse_jsonl(FIXTURES / "tiny_flat.jsonl")
    assert len(examples) == 3
    assert [e.label for e in examples] == [1, -1, 0]
    assert examples[0].mention == "Senator Weber"


def test_nested_schema_parses_and_normalizes_7point() -> None:
    examples = parse_jsonl(FIXTURES / "tiny_nested.jsonl")
    assert len(examples) == 2
    assert [e.label for e in examples] == [1, -1]  # 6 -> +1, 2 -> -1
    assert examples[0].sentence_id == "nx1t1"


def test_offsets_reconstruct_sentence() -> None:
    for e in parse_jsonl(FIXTURES / "tiny_flat.jsonl"):
        left, target, right = e.triple()
        assert left + target + right == e.sentence
        assert target == e.sentence[e.span[0] : e.span[1]]


def test_bad_polarity_raises() -> None:
    ex = Example("s", "m", (0, 1), 0, "x")  # construction is fine
    assert ex.label == 0
    from bt_eval.data import _norm_polarity

    with pytest.raises(ValueError):
        _norm_polarity(3)


def test_load_newsmtsc_maps_split_to_file(tmp_path: Path) -> None:
    (tmp_path / "rw").mkdir()
    fixture = (FIXTURES / "tiny_flat.jsonl").read_text(encoding="utf-8")
    (tmp_path / "rw" / "dev.jsonl").write_text(fixture, encoding="utf-8")
    examples = load_newsmtsc(subset="rw", split="dev", root=tmp_path)
    assert len(examples) == 3


def test_unknown_split_rejected() -> None:
    # "validation" was the scaffold-era name; the release calls it dev.
    with pytest.raises(ValueError):
        load_newsmtsc(split="validation")
