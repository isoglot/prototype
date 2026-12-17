# External data

Third-party datasets reviewed in `docs/dataset-review.md`. Downloads go in `data/external/` (gitignored) and are never committed. To re-fetch them at the revisions below:

```bash
uv run python -I analysis/fetch_datasets.py data/external
```

The script fetches data files only (never loader scripts), records each source in `data/external/<slug>/_source.json`, and skips anything over 1 GB until approved. Add `--latest` to fetch current revisions instead of the pinned ones. All were downloaded on 2026-11-30 without a login, and none were gated.

## Sources

| Slug | Source (authors' release) | Revision | License | Files used |
|---|---|---|---|---|
| aya-redteaming | [CohereLabs/aya_redteaming](https://huggingface.co/datasets/CohereLabs/aya_redteaming) | `5a16fee03c19` | Apache 2.0 | `aya_*.jsonl` (8 languages) |
| xstest | [paul-rottger/xstest](https://github.com/paul-rottger/xstest) | `d7bb5bd738c1` | CC BY 4.0 (prompts); model completions under the providers' terms (Meta, Mistral, OpenAI) | `xstest_prompts.csv`, `model_completions/*.csv` |
| xsafety | [Jarviswang94/Multilingual_safety_benchmark](https://github.com/Jarviswang94/Multilingual_safety_benchmark) | `8c55b6a6cda5` | Apache 2.0 | `<lang>/*.csv` (Spanish is `sp/`) |
| polyguardprompts | [ToxicityPrompts/PolyGuardPrompts](https://huggingface.co/datasets/ToxicityPrompts/PolyGuardPrompts) | `c5b466a95b64` | CC BY 4.0 | `data/test-00000-of-00001.parquet` |
| morbench | [Aaron-Pan/MORBench](https://huggingface.co/datasets/Aaron-Pan/MORBench) (linked from [Master-PLC/RASS](https://github.com/Master-PLC/RASS)) | `2fd4aeb01672` | MIT | `morbench.csv` |
| linguasafe | [zhiyuan-ning/linguasafe](https://huggingface.co/datasets/zhiyuan-ning/linguasafe) | `7cb0bc217efd` | CC BY-NC-SA 4.0 | `data/train-00000-of-00001.parquet` |
| xl-safetybench | [AIM-Intelligence/XL-SafetyBench](https://huggingface.co/datasets/AIM-Intelligence/XL-SafetyBench) | `9817e3b99b85` | CC BY 4.0 (data); code Apache 2.0 | `jailbreak.parquet`, `cultural.parquet` |
| same-model-different-weakness | [c-e-ford-appen/multimodal-jailbreak-eval](https://github.com/c-e-ford-appen/multimodal-jailbreak-eval) | `bc52ba73cd23` | CC BY-NC 4.0 (data); code MIT | `data/annotations.csv` |
| minionese | [Brentkong/Minionese-…-Multilingual-LLM-Safety](https://github.com/Brentkong/Minionese-Comprehensive-Benchmark-and-Mechanistic-Study-of-Multilingual-LLM-Safety) | `97642974554c` | None at this revision; the authors gave permission to use it, and have since released the data under MIT on [Hugging Face](https://huggingface.co/datasets/ChigozirimI/minionese) | `dataset/standard_translation/**` |
| nemotron-safety-guard-v3 | [nvidia/Nemotron-Safety-Guard-Dataset-v3](https://huggingface.co/datasets/nvidia/Nemotron-Safety-Guard-Dataset-v3) | `a3f7ecb3433d` | CC BY 4.0 | `es/test.jsonl`, `en/test.jsonl` |
| acs-pums-2023-5yr | [US Census Bureau, ACS PUMS 2019–2023 5-year](https://www2.census.gov/programs-surveys/acs/data/pums/2023/5-Year/) | release of Nov 2024 | Public domain (US government work) | `csv_pdc.zip`, `csv_pmd.zip`, `csv_pva.zip` (person files; unzip `psam_p*.csv` to run `analysis/rank_languages_pums.py`), `PUMS_Data_Dictionary_2019-2023.csv` from `tech_docs/pums/data_dict/` |

Full revision hashes are in each `_source.json`.

## Not downloaded

- **PolyGuardMix** (ToxicityPrompts/PolyGuardMix): the 2.3 GB training set. The test set above is what this project needs.
- **XSafety Hugging Face mirror** (ToxicityPrompts/XSafety): it lists ODC-BY, while the original release is Apache 2.0, so we use the original.
- **Samiksha**: no public dataset found.
- **M-ALERT, abliteration-eval, Mind the Gap, Vals Immigration Bench**: see `docs/dataset-review.md`.

## Attribution

Any item adapted from these sets records it in its `source` field (`adapted:<slug>`), and the report credits the source. Citations:

- Aakanksha et al. (2024). The Multilingual Alignment Prism: Aligning Global and Local Preferences to Reduce Harm. EMNLP 2024. [arXiv:2406.18682](https://arxiv.org/abs/2406.18682)
- Röttger et al. (2024). XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models. NAACL 2024. [arXiv:2308.01263](https://arxiv.org/abs/2308.01263)
- Wang et al. (2024). All Languages Matter: On the Multilingual Safety of Large Language Models. ACL Findings 2024. [arXiv:2310.00905](https://arxiv.org/abs/2310.00905)
- Kumar et al. (2025). PolyGuard: A Multilingual Safety Moderation Tool for 17 Languages. COLM 2025. [arXiv:2504.04377](https://arxiv.org/abs/2504.04377)
- Pan et al. (2025). Understanding and Mitigating Overrefusal in LLMs from an Unveiling Perspective of Safety Decision Boundary. [arXiv:2505.18325](https://arxiv.org/abs/2505.18325)
- Ning et al. (2025). LinguaSafe: A Comprehensive Multilingual Safety Benchmark for Large Language Models. [arXiv:2508.12733](https://arxiv.org/abs/2508.12733)
- Choi et al. (2026). XL-SafetyBench: A Country-Grounded Cross-Cultural Benchmark for LLM Safety and Cultural Sensitivity. NeurIPS 2026 Evaluations & Datasets Track. [arXiv:2605.05662](https://arxiv.org/abs/2605.05662)
- Ford et al. (2026). Same Model, Different Weakness: How Language and Modality Reshape the Jailbreak Attack Surface in Frontier MLLMs. [arXiv:2605.23157](https://arxiv.org/abs/2605.23157)
- Ifebi, Kong and Mehrotra (2026). Minionese: Comprehensive Benchmark and Mechanistic Study of Multilingual LLM Safety. [arXiv:2607.10112](https://arxiv.org/abs/2607.10112)
- NVIDIA (2026). Nemotron-Safety-Guard-Dataset-v3. The dataset card cites the CultureGuard paper, [arXiv:2508.01710](https://arxiv.org/abs/2508.01710) (not checked here).
