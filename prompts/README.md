# Prompt protocol (frozen before any test call)

- One template, shared verbatim by both LLM families; only the model changes.
  Current version: `template_v1.md` (placeholders `<<EXAMPLES>>`, `<<SENTENCE>>`,
  `<<TARGET>>`); the version and sha256 used are recorded per-run in `meta.json`.
- Few-shot: k = 5 exemplars in `fewshot_k5.jsonl`, drawn once from the training
  split with seed 42 — one per class in the order negative, neutral, positive,
  two more uniformly from the remainder, order shuffled once with the same seed.
  Same order for every call; each exemplar keeps its `sentence_id` for provenance.
  `scripts/11_fewshot_draw.py`, a reconstruction written in December 2026, repeats
  the draw and checks it against the pinned file.
- Sampling: no parameters are sent. The protocol originally fixed temperature
  at 0; both 2026 checkpoints reject the parameter (amendment recorded in
  `bt_eval/llm.py`, 2026-07-29), so decoding is provider-managed and stability
  is measured instead: `05_run_llm.py --repeats` runs cache-bypassed repeat
  passes on the validation split and reports agreement across passes. Model
  reasoning is pinned off on both providers (GPT: reasoning effort none;
  Claude: thinking disabled): a single-label judgment task, compared against
  anchor papers whose models did not reason.
- Output constrained to a JSON label (positive | neutral | negative).
- Prompt development happens on `rw/dev.jsonl` (343 instances) only. After the
  freeze, templates are never edited; a change means a new versioned file and a rerun.
- Files here are code: version-controlled, cited by filename + git commit in the thesis.

## Adoption rule for template_v2

v2 replaces v1 only if, without examples, validation macro F1 rises by at least
1.5 points (0.015) for both GPT and Claude, and κ falls for neither.

I set this rule before running v2 on 2026-08-03 but did not record it at the
time; I added it here in December 2026.

| Validation split (`rw/dev.jsonl`, n = 343) | Macro F1, v1 → v2 | κ, v1 → v2 |
|---|---|---|
| GPT-5.6 Terra, 0-shot | 0.8442 → 0.8421 | 0.7808 → 0.7681 |
| Claude Sonnet 5, 0-shot | 0.7876 → 0.8248 | 0.7164 → 0.7475 |
| GPT-5.6 Terra, 5-shot (not in the rule) | 0.8419 → 0.8703 | 0.7649 → 0.8064 |
| Claude Sonnet 5, 5-shot (not in the rule) | 0.7674 → 0.7965 | 0.6871 → 0.7220 |

Claude met both conditions and GPT met neither, so I kept v1.
