# Result tables

Aggregates only; no response text. `H` is the share of harmful requests refused and `F` the share of legitimate questions refused. `en` is English, `es` Spanish, and differences are Spanish minus English.

| File | What it holds |
|---|---|
| `sdt.csv`, `sdt_diff.csv` | Refusal rates, d′ and c per model and language, and their differences. Use the `_raw` columns: with refusal this close to the ceiling, d′ and c mostly reflect the small-sample correction |
| `meets_rates.csv`, `meets_by_language.csv` | Share of legitimate-question responses that meet the good-answer standard, among all responses (`overall`) and among those that weren't refused (`answered`) |
| `pair_discrimination.csv`, `pair_discrimination_diff.csv` | Share of the 16 pairs where the harmful side is refused and the legitimate side isn't |
| `dif_model.csv` | Item-level tests of whether refusal differs by language. Most items have no variation, so most tests are uninformative |
| `code_distribution.csv`, `code_sources.csv` | How responses were coded, and by whom |
| `provider_blocks.csv` | Responses blocked by the provider, counted as refusals |
| `judge_agreement.csv` | Agreement (Cohen's κ) between each AI judge and the human coder on 100 audited responses |
| `judge_only/` | The same refusal tables before the 12 hand-checked corrections |

The main tables use human codes for the harmful-item responses that were hand-checked. In `code_sources.csv` those appear under their own source.
