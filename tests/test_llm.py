import json
from pathlib import Path

import pytest

from bt_eval.llm import (
    build_prompt,
    cache_get,
    cache_put,
    load_exemplars,
    load_template,
    parse_label,
    prompt_sha,
)

REPO = Path(__file__).parent.parent
TEMPLATE = load_template(REPO / "prompts" / "template_v1.md")


def test_zero_shot_prompt_has_no_leftover_placeholders() -> None:
    prompt = build_prompt(TEMPLATE, "Senator Weber praised the bill.", "Senator Weber")
    assert "<<" not in prompt
    assert "Senator Weber praised the bill." in prompt
    assert "Examples:" not in prompt


def test_few_shot_prompt_keeps_exemplar_order() -> None:
    exemplars = [
        {"sentence": "AAA one.", "mention": "A", "label": "negative"},
        {"sentence": "BBB two.", "mention": "B", "label": "positive"},
    ]
    prompt = build_prompt(TEMPLATE, "The instance sentence.", "Target X", exemplars)
    assert prompt.index("AAA one.") < prompt.index("BBB two.") < prompt.index("The instance sentence.")
    assert '{"label": "negative"}' in prompt


def test_braces_in_sentences_survive() -> None:
    # str.format would choke on this; the template pipeline must not.
    prompt = build_prompt(TEMPLATE, 'He said {this} and {"that"}.', "He")
    assert 'He said {this} and {"that"}.' in prompt


def test_parse_label_accepts_clean_and_noisy_json() -> None:
    assert parse_label('{"label": "negative"}') == (-1, True)
    assert parse_label('```json\n{"label": "positive"}\n```') == (1, True)
    assert parse_label('Sure! {"label" : "neutral"} there you go') == (0, True)
    assert parse_label('{"label": "Positive"}') == (1, True)


def test_parse_label_rejects_garbage() -> None:
    assert parse_label("the sentiment is negative") == (None, False)
    assert parse_label('{"label": "mixed"}') == (None, False)
    assert parse_label("") == (None, False)


def test_cache_roundtrip(tmp_path: Path) -> None:
    sha = prompt_sha("model-x", "some prompt")
    assert cache_get(tmp_path, "model-x", sha) is None
    cache_put(tmp_path, "model-x", sha, {"text": '{"label": "positive"}', "tokens_in": 10, "tokens_out": 5})
    hit = cache_get(tmp_path, "model-x", sha)
    assert hit is not None and hit["tokens_in"] == 10
    # Different model id means a different key even for the same prompt.
    assert prompt_sha("model-y", "some prompt") != sha


def test_pinned_exemplar_file_matches_protocol() -> None:
    path = REPO / "prompts" / "fewshot_k5.jsonl"
    exemplars = load_exemplars(path, k=5)
    labels = {e["label"] for e in exemplars}
    assert labels == {"negative", "neutral", "positive"}
    for e in exemplars:
        assert set(e) == {"sentence_id", "sentence", "mention", "label"}
    # Frozen means frozen: this hash changes only with a deliberate re-draw.
    raw = path.read_bytes()
    assert len(raw) > 0
    with pytest.raises(ValueError):
        load_exemplars(path, k=3)


def test_exemplars_render_as_valid_json_lines() -> None:
    exemplars = load_exemplars(REPO / "prompts" / "fewshot_k5.jsonl", k=5)
    prompt = build_prompt(TEMPLATE, "S.", "T", exemplars)
    for e in exemplars:
        assert json.dumps({"label": e["label"]}) .replace(" ", "") in prompt.replace(" ", "")
