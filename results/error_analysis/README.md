# Error analysis

`coding.csv` holds my coding of the 19 test instances that every modern condition labelled wrongly: the two fine-tuned transformers, the GRU-TSC reference and the four LLM conditions. VADER is left out because it ignores the target. I read each instance and gave it one error type, with a short note on why.

The types came from reading these instances, not from a scheme fixed beforehand, so the analysis is exploratory. It was added on 18 December 2026, after the analysis fixed on 4 August 2026.

| Code | Error type |
|---|---|
| `implied_by_event` | The sentence reports something done to or by the target that implies a judgment, without evaluative words about the target. |
| `words_about_others` | The evaluative words describe another actor or thing; the target's sentiment differs from theirs. |
| `framing` | The judgment comes from how the author frames the target or what the target is associated with. |
| `neutral_attribution` | The target only speaks or is mentioned in passing; the positive or negative gold label is hard to justify from the sentence. A candidate for label noise. |
| `extraction` | The sentence text or the target span is damaged: page residue, merged sentences or a wrong target. |

`scripts/08_error_analysis.py` selects the instances from `results/analysis/predictions_grid.csv`, stops if `coding.csv` does not cover exactly those instances, and writes `instances.csv` (the selected instances with every label) and `summary.csv` (the counts reported in the thesis) into this folder. The coding itself is never regenerated.
