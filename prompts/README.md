# Prompt protocol (frozen before any test call)

- One template, shared verbatim by both LLM families; only the model changes.
  Current version: `template_v1.md` (placeholders `<<EXAMPLES>>`, `<<SENTENCE>>`,
  `<<TARGET>>`); the version and sha256 used are recorded per-run in `meta.json`.
- Few-shot: k = 5 exemplars in `fewshot_k5.jsonl`, drawn once from the training
  split with seed 42 — one per class in fixed label order, two more uniformly
  from the remainder, order shuffled once with the same seed. Same order for
  every call; each exemplar keeps its `sentence_id` for provenance.
- Temperature 0. Output constrained to a JSON label (positive | neutral | negative).
- Prompt development happens on `rw/dev.jsonl` (343 instances) only. After the
  freeze, templates are never edited; a change means a new versioned file and a rerun.
- Files here are code: version-controlled, cited by filename + git commit in the thesis.
