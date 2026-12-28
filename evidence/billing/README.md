# Billing evidence for the LLM costs

These two files show what OpenAI and Anthropic recorded for this project's API
calls. They support the prices in `scripts/06_analysis.py` and the costs in
`results/analysis/cost_table.csv`.

| File | Content | Source |
|---|---|---|
| `openai_costs.csv` | US dollars charged per UTC day | OpenAI console, cost export |
| `anthropic_tokens.csv` | tokens used per UTC day | Anthropic console, token export |

I downloaded the exports on 2026-12-28; they cover July and August 2026. I kept
only the days with usage and removed the organisation ID, the API key name, and
the columns that were empty or not needed here.

## Reconciliation

`scripts/12_billing_check.py` recomputes the August rows from the committed
runs. It counts only calls sent to the API, not answers read from the local cache.

| Day (UTC) | Provider | Tokens in the runs (in / out) | Provider's record | Match |
|---|---|---|---|---|
| 2026-07-29 | OpenAI | 2,112 / 136 | $0.00732 | exact at $2.50 / $15 |
| 2026-08-02 | OpenAI | 217,444 / 5,481 | $0.50066 | exact at $2 / $12 |
| 2026-08-03 | OpenAI | 849,786 / 20,933 | $1.950768 | exact at $2 / $12 |
| 2026-07-29 | Anthropic | 3,288 / 112 | 3,288 / 112 | exact |
| 2026-08-02 | Anthropic | 390,905 / 7,854 | 390,905 / 7,854 | exact |
| 2026-08-03 | Anthropic | 1,528,798 / 29,867 | 1,529,179 / 29,879 | 381 / 12 more in the export |

Prices are in US dollars per million input / output tokens.

**2026-07-29.** The usage comes from four smoke tests of five instances each.
Commit `3402925` removed their run folders, which remain in the git history. I
took their tokens from there; the script skips this day. The OpenAI amount fits the
price before OpenAI's cut of 2026-07-30.

**2026-08-03, Anthropic.** The difference has the size of one zero-shot call. One
call in `claude_zeroshot_20260803T142800Z` used exactly 381 input and 12 output
tokens and took 30 seconds, against a median of 2.3 seconds. The client probably
sent it twice and logged only the second answer; the logs cannot confirm this. At
$2 / $10 the extra call cost less than $0.001. The script asserts this gap exactly.

**What the Anthropic file does not show.** It lists tokens, not dollars. The Claude
costs in the thesis are these runs' tokens multiplied by the published price of
$2 / $10.
