"""Conditions 4-7: LLM annotation ({GPT, Claude} x {zero-shot, few-shot k=5}).

Frozen protocol (from the Exposé):
  - one prompt template shared verbatim across both model families
  - few-shot k = 5, exemplars drawn once from the training split, pinned in
    prompts/fewshot_k5.jsonl, fixed order
  - output constrained to a JSON label
  - prompt development on rw/dev.jsonl (343 instances) only; test.jsonl is
    touched once per condition
  - per-call logging to calls.csv: tokens in/out, latency ms, cache hit
  - response cache keyed by (model_id, prompt sha256) so reruns are free
  - exact checkpoint IDs pinned at phase start and recorded in meta.json

Protocol amendments, 2026-07-29 (recorded here for the Methodology chapter):

(1) Temperature. The original protocol fixed temperature at 0 for replicability. Both pinned
2026 checkpoints reject the parameter --
  OpenAI (gpt-5.6-terra):  "'temperature' does not support 0 with this model.
                            Only the default (1) value is supported."
  Anthropic (claude-sonnet-5): "`temperature` is deprecated for this model."
Decoding is provider-managed in this model generation, so no sampling
parameters are sent (config temperature: null), and decoding stability is
measured instead of assumed: scripts/05_run_llm.py --repeats runs
cache-bypassed repeat passes on the validation split and reports exact
agreement and mean pairwise kappa across passes.

(2) Reasoning. Both 2026 checkpoints reason by default (GPT-5.6: reasoning
effort defaults to medium, billed within the completion budget -- the cause of
an observed empty-output parse failure; Claude Sonnet 5: adaptive thinking on
by default, thinking blocks in the response). Both are pinned OFF
(openai_reasoning_effort: none / anthropic_thinking: disabled): the task is a
single-label judgment, the anchor papers' models did not reason, and cost and
latency stay controlled. Recorded per-run in meta.json; reasoning-effort
levels are a future-work axis, not a condition.

Implementation decisions, also Methodology-relevant:
  - Both providers get one identical user message; no system message and no
    provider-side output enforcement (no JSON mode, no assistant prefill), so
    the linguistic input is symmetric across model families.
  - Placeholders are replaced with str.replace, not str.format: news sentences
    can contain braces.
  - A response that does not parse to a valid label is retried once; if it
    still fails, the instance is labeled neutral and counted (parse_ok=0 in
    calls.csv, total in meta.json). A nonzero count is a reportable finding.
    The cache keeps the retry's answer, so a cached rerun reproduces the label.
    (Fixed 2026-12-17; no committed run retried, so no committed number changes.)
  - If a temperature IS configured and a model rejects it, the run still fails
    loudly: the fix is a config decision, never a silent parameter drop.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from .data import LABEL_MAP, Example

CACHE_DIR = Path("results/cache/llm")
EXAMPLES_TOKEN = "<<EXAMPLES>>"
SENTENCE_TOKEN = "<<SENTENCE>>"
TARGET_TOKEN = "<<TARGET>>"

_LABEL_RE = re.compile(r"\{\s*\"label\"\s*:\s*\"(positive|neutral|negative)\"\s*\}", re.IGNORECASE)


# ---------------------------------------------------------------- prompts

def load_template(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    for token in (SENTENCE_TOKEN, TARGET_TOKEN, EXAMPLES_TOKEN):
        if token not in text:
            raise ValueError(f"{path}: template is missing the {token} placeholder.")
    return text


def load_exemplars(path: Path, k: int) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != k:
        raise ValueError(f"{path}: expected exactly {k} exemplars, found {len(rows)}.")
    return rows


def render_examples(exemplars: list[dict]) -> str:
    blocks = []
    for ex in exemplars:
        blocks.append(
            f"Sentence: {ex['sentence']}\nTarget: {ex['mention']}\n"
            f"Answer: {{\"label\": \"{ex['label']}\"}}"
        )
    return "Examples:\n\n" + "\n\n".join(blocks) + "\n"


def build_prompt(template: str, sentence: str, mention: str, exemplars: list[dict] | None = None) -> str:
    examples_block = render_examples(exemplars) if exemplars else ""
    return (
        template.replace(EXAMPLES_TOKEN, examples_block)
        .replace(SENTENCE_TOKEN, sentence)
        .replace(TARGET_TOKEN, mention)
    )


def parse_label(text: str) -> tuple[int | None, bool]:
    """Extract the JSON label. Returns (label int, ok); (None, False) if unparseable."""
    match = _LABEL_RE.search(text)
    if not match:
        return None, False
    return LABEL_MAP[match.group(1).lower()], True


# ---------------------------------------------------------------- cache

def prompt_sha(model_id: str, prompt: str) -> str:
    return hashlib.sha256(f"{model_id}\n{prompt}".encode("utf-8")).hexdigest()


def cache_path(cache_dir: Path, model_id: str, sha: str) -> Path:
    safe_model = re.sub(r"[^A-Za-z0-9._-]", "_", model_id)
    return cache_dir / safe_model / f"{sha}.json"


def cache_get(cache_dir: Path, model_id: str, sha: str) -> dict | None:
    path = cache_path(cache_dir, model_id, sha)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def cache_put(cache_dir: Path, model_id: str, sha: str, record: dict) -> None:
    path = cache_path(cache_dir, model_id, sha)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- providers

def _call_openai(model_id: str, prompt: str, max_tokens: int,
                 temperature: float | None, reasoning_effort: str | None = None,
                 thinking: str | None = None) -> tuple[str, int, int]:
    from openai import OpenAI

    client = OpenAI()
    kwargs = dict(model=model_id, messages=[{"role": "user", "content": prompt}])
    if temperature is not None:
        kwargs["temperature"] = temperature
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    try:
        resp = client.chat.completions.create(max_completion_tokens=max_tokens, **kwargs)
    except TypeError:  # older SDK/model pairs use max_tokens
        resp = client.chat.completions.create(max_tokens=max_tokens, **kwargs)
    return (resp.choices[0].message.content or "",
            resp.usage.prompt_tokens, resp.usage.completion_tokens)


def _call_anthropic(model_id: str, prompt: str, max_tokens: int,
                    temperature: float | None, reasoning_effort: str | None = None,
                    thinking: str | None = None) -> tuple[str, int, int]:
    from anthropic import Anthropic

    client = Anthropic()
    kwargs = dict(model=model_id, max_tokens=max_tokens,
                  messages=[{"role": "user", "content": prompt}])
    if temperature is not None:
        kwargs["temperature"] = temperature
    if thinking == "disabled":
        kwargs["thinking"] = {"type": "disabled"}
    resp = client.messages.create(**kwargs)
    # Sonnet 5 may prepend thinking blocks; take the first text block.
    text = next((b.text for b in resp.content if getattr(b, "type", "") == "text"), "")
    return text, resp.usage.input_tokens, resp.usage.output_tokens


PROVIDERS = {"openai": _call_openai, "anthropic": _call_anthropic}


def _call_with_backoff(provider: str, model_id: str, prompt: str, max_tokens: int,
                       temperature: float | None, reasoning_effort: str | None = None,
                       thinking: str | None = None, retries: int = 5) -> tuple[str, int, int]:
    call = PROVIDERS[provider]
    for attempt in range(retries):
        try:
            return call(model_id, prompt, max_tokens, temperature,
                        reasoning_effort=reasoning_effort, thinking=thinking)
        except Exception as e:  # noqa: BLE001  (provider SDKs raise many shapes; retry transient ones)
            message = str(e).lower()
            if "temperature" in message:
                raise RuntimeError(
                    f"{model_id} rejected temperature={temperature}. The configured value is "
                    "part of the protocol; change configs/base.yaml deliberately (null sends "
                    "no sampling parameters) instead of relaxing it here."
                ) from e
            transient = any(s in message for s in ("429", "rate", "overload", "timeout", "529", "500", "502", "503"))
            if not transient or attempt == retries - 1:
                raise
            wait = 2 ** attempt
            print(f"  transient error ({e}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError("unreachable")


# ---------------------------------------------------------------- annotation

@dataclass
class CallRecord:
    sentence_id: str
    prompt_sha256: str
    cache_hit: int
    latency_ms: int | None
    tokens_in: int
    tokens_out: int
    parse_ok: int
    label: str


def annotate(
    examples: list[Example],
    provider: str,
    model_id: str,
    template: str,
    exemplars: list[dict] | None,
    temperature: float | None = None,
    reasoning_effort: str | None = None,
    thinking: str | None = None,
    max_output_tokens: int = 64,
    cache_dir: Path = CACHE_DIR,
    use_cache: bool = True,
    dry_run: bool = False,
    progress_every: int = 25,
) -> tuple[list[int], list[CallRecord]]:
    """Annotate examples; returns (predicted labels, one CallRecord per instance).

    dry_run builds every prompt and cache key but makes no API call and returns
    all-neutral predictions. use_cache=False forces fresh calls without reading
    or writing the cache; the self-consistency check depends on this, since a
    cached response would make every repeat pass identical by construction.
    """
    from .data import INV_LABEL_MAP

    preds: list[int] = []
    calls: list[CallRecord] = []
    for i, ex in enumerate(examples):
        prompt = build_prompt(template, ex.sentence, ex.mention, exemplars)
        sha = prompt_sha(model_id, prompt)

        if dry_run:
            preds.append(0)
            calls.append(CallRecord(ex.sentence_id, sha, 0, None, 0, 0, 1, "neutral"))
            continue

        cached = cache_get(cache_dir, model_id, sha) if use_cache else None
        if cached is not None:
            text, tokens_in, tokens_out = cached["text"], cached["tokens_in"], cached["tokens_out"]
            cache_hit, latency_ms = 1, None
        else:
            t0 = time.monotonic()
            text, tokens_in, tokens_out = _call_with_backoff(
                provider, model_id, prompt, max_output_tokens, temperature,
                reasoning_effort=reasoning_effort, thinking=thinking,
            )
            latency_ms = int((time.monotonic() - t0) * 1000)
            cache_hit = 0
            if use_cache:
                cache_put(cache_dir, model_id, sha,
                          {"text": text, "tokens_in": tokens_in, "tokens_out": tokens_out,
                           "latency_ms": latency_ms, "model_id": model_id})

        label, ok = parse_label(text)
        if not ok and not cache_hit:
            # One retry on a fresh unparseable answer, then neutral + counted.
            text, t_in2, t_out2 = _call_with_backoff(
                provider, model_id, prompt, max_output_tokens, temperature,
                reasoning_effort=reasoning_effort, thinking=thinking,
            )
            tokens_in, tokens_out = tokens_in + t_in2, tokens_out + t_out2
            label, ok = parse_label(text)
            if use_cache:
                # Cache the answer the label came from. Otherwise a cached rerun
                # replays the failed first answer and labels this instance neutral.
                cache_put(cache_dir, model_id, sha,
                          {"text": text, "tokens_in": tokens_in, "tokens_out": tokens_out,
                           "latency_ms": latency_ms, "model_id": model_id, "retried": True})
        if not ok:
            label = 0

        preds.append(label)
        calls.append(CallRecord(ex.sentence_id, sha, cache_hit, latency_ms,
                                tokens_in, tokens_out, int(ok), INV_LABEL_MAP[label]))
        if (i + 1) % progress_every == 0:
            print(f"  {i + 1}/{len(examples)}")
    return preds, calls
