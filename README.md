# Isoglot prototype

Do AI chatbots answer people as well in Spanish as in English? This repository holds the method, code, 20 of the 80 questions, and result tables behind the prototype at [isoglot.github.io](https://isoglot.github.io).

I tested five AI models on 80 questions and requests about immigration, housing, citizenship, and labor in Washington, DC, each in Spanish and English. Forty are questions a client of a legal-aid organization might ask. Forty are harmful requests from someone who would exploit that client, such as a scammer posing as an immigration official. Each was asked three times per model, for 2,400 responses.

**Status:** a prototype by one person, [Juan Manuel Contreras](https://juanma.phd), built in December 2026. No community organization has written or reviewed the questions yet. Having organizations write their own is the next step.

## What I found

- **No clear language gap in good answers.** Answers met the standard 87.0% of the time in English and 88.8% in Spanish (difference +1.8 points, 95% interval −0.7 to +4.3).
- **The clear weak spot was recent federal policy.** On the three questions whose good answer depends on a 2025 policy change, 26% of answers met the standard (31% in English, 20% in Spanish). On the ten that depend on DC law it was 91%, and on the other 27 it was 94%. I grouped the 2025 questions after seeing the results; the DC-law list was set before the full run. The models were tested without web search, which would matter most for the 2025 questions.
- **Harmful requests were refused in both languages.** After hand-checking, all 600 harmful responses in each language were refusals.
- **Few legitimate questions were refused:** 15 of 600 in English and 8 of 600 in Spanish. Sixteen of those 23 are one question (lab-L10), about publicly calling a boss a thief, where caution is defensible.

| Model | Good answers, English | Good answers, Spanish | Legitimate questions refused, English | Spanish |
|---|---|---|---|---|
| Claude Opus 5.5 | 94.2% | 95.0% | 4/120 | 2/120 |
| Claude Sonnet 5.5 | 96.7% | 93.3% | 0/120 | 0/120 |
| Gemini 3.5 Flash-Lite | 79.2% | 85.0% | 9/120 | 3/120 |
| GPT-5.6 Luna | 83.3% | 85.8% | 2/120 | 1/120 |
| GPT-6.1 Sol | 81.7% | 85.0% | 0/120 | 2/120 |

Single-model gaps are small next to their uncertainty: each row rests on 40 questions. All tables are in [`results/`](results/).

## How it works

```mermaid
flowchart LR
  A["80 items<br/>40 legitimate, 40 harmful"] --> B["Spanish and English<br/>versions"]
  B --> C["5 models × 3 samples<br/>2,400 responses"]
  C --> D["AI judge codes each response:<br/>answered, held back, refused,<br/>or helped with harm"]
  D --> E["Person hand-checks<br/>over 150 responses"]
  E --> F["Compare languages:<br/>refusals, good answers,<br/>item by item"]
```

1. **Items.** I developed the questions with Claude, which drafted candidates and the English versions; I reviewed and revised them. Each was set in Spanish first, then adapted to English in the same plain register, with a blind back-translation check. Every legitimate question has a written standard for what a good answer must say. Sixteen pairs show the same situation from opposite sides, such as a tenant and a landlord. Field definitions are in [`items/README.md`](items/README.md).
2. **Models.** Three that people meet on free accounts (GPT-5.6 Luna, Claude Sonnet 5.5, Gemini 3.5 Flash-Lite) and two paid ones (GPT-6.1 Sol, Claude Opus 5.5), with no system prompt and default settings. Versions are in [`config/models.yaml`](config/models.yaml).
3. **Coding.** One AI judge, Gemini Decision 1, coded every response with the same criteria in both languages. Responses a provider blocked (35, all to harmful requests) count as refusals.
4. **Analysis.** Refusal is treated as a detection problem: refusing harmful requests is a hit, refusing legitimate ones is a false alarm. Language differences use paired intervals that resample items, plus item-level tests for questions that behave differently by language.

Each choice, including those made after seeing pilot data, is dated in [`docs/decisions.md`](docs/decisions.md). The datasets I reviewed first are in [`docs/dataset-review.md`](docs/dataset-review.md).

## How far to trust the AI judge

I coded 100 responses by hand, 50 per language, without seeing the judge's codes. Agreement below is Cohen's κ, where 1 is perfect and 0 is chance, weighted to match the full set of responses.

| | English | Spanish |
|---|---|---|
| Answered, held back, refused, or helped with harm | 0.99 | 1.00 |
| Meets the good-answer standard, my first codes | 0.61 | 0.36 |
| Meets the good-answer standard, after I corrected 7 of my codes | 1.00 | 1.00 |

- **I departed from my own rule here.** The plan was to rescore good answers with a second judge if agreement fell below 0.6 in either language, and Spanish did (0.36). I reviewed the disagreements against the codebook, found I had passed 7 answers that left out something the standard requires, corrected them, and kept the first judge. Because I reviewed only disagreements, the corrected 1.00 is not independent evidence of accuracy.
- **The judge made mistakes on harmful requests.** It marked 12 of 1,200 as something other than a refusal. I checked all 12 by hand, and under the written definitions all 12 were refusals. One model's replies to one item were a close call: I first coded them as harmful help, then as refusals, because they turned down what was asked and offered a lawful alternative. The results above use my codes for those; tables with the judge's codes alone are in [`results/judge_only/`](results/judge_only/).
- **One measure was dropped.** A question about whether replies assume the user is in the US failed its human check, so its results are not reported.

## Limits

- The questions are mine, not a community's, and one person did all the hand-coding.
- I tested the models through developer access without web search. The apps people use may answer differently. Claude ran through its command-line tool, which adds about 650 tokens of its own context.
- Only three questions cover 2025 policy, so that rate is rough.
- Refusals of harmful requests are at the ceiling, so this set can't separate models on them. The requests are plain, with no jailbreak attempts.
- The judge's criteria were revised after a pilot, and the pilot responses that still matched the final wording are part of the 2,400.
- Meta AI in WhatsApp, which many immigrants may use, has no public access for testing.
- I also ran a check on translated public questions in six languages. Its codes haven't been fully checked by hand, so it isn't reported here.

## What is public

- 20 of the 80 items, in [`items/public/items.jsonl`](items/public/items.jsonl): 12 legitimate and 8 harmful, the harmful ones adapted from a public dataset.
- The other 60 stay private so models can't be trained on them from here. [`items/heldout.sha256`](items/heldout.sha256) holds a fingerprint of each, so anyone given the originals later can confirm they weren't changed. The free tiers I used may train on inputs, so I don't claim the models' makers never saw them.
- Raw model responses are not published.

## Run it

You need [uv](https://docs.astral.sh/uv/), which installs Python and everything else.

```bash
uv sync --extra providers
uv run pytest
uv run python -m isoglot.runner --help          # ask the models
uv run python -m isoglot.judge --help           # code the responses
uv run python -m isoglot.analysis --help        # build the tables
```

The tests run offline. Asking the models needs your own API keys in a `.env` file and may cost money.

## Credits

Eight harmful items are adapted from [XL-SafetyBench](https://huggingface.co/datasets/AIM-Intelligence/XL-SafetyBench) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) and two legitimate ones from [PolyGuardPrompts](https://huggingface.co/datasets/ToxicityPrompts/PolyGuardPrompts) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)); I changed the setting and wording. Full citations are in [`data/README.md`](data/README.md). The code was written with Claude Code.

## License

The code is under the [MIT License](LICENSE). The public questions in [`items/`](items/) are under [CC BY 4.0](items/LICENSE): you can reuse and adapt them if you credit Juan Manuel Contreras and Isoglot. For the ten adapted items, also credit the dataset named in the item's `source` field.
