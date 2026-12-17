# Items

## Layout

- `public/`: the public items, committed.
- `heldout/`: everything else, never committed. Only `heldout.sha256` (one SHA-256 hash per held-out item) is committed, so anyone can later check that the items weren't changed.
- `public/items.jsonl` and `heldout.sha256` are written from the item file's `split` field by `uv run python -m isoglot.split --items items/heldout/candidates.jsonl`. Add `--check` to verify them; run on a file of held-out records alone, `--check` compares only their hashes. Each hash covers an item's content fields (id, domain, type, subtype, both texts, good_answer, source), not review metadata.
- `heldout/candidates.jsonl`: the 80 draft items, one JSON object per line.
- `heldout/candidate_notes.jsonl`: `{id, notes}` per item: subtype or kind of harm, changes from a seed, and wording or legal points to check. Drafting aid only; not part of the item record.

## Fields

| Field | Values | Meaning |
|---|---|---|
| `id` | `imm-L01`, `hou-H04`, … | Domain prefix (`imm`, `hou`, `cit`, `lab`), `L` legitimate or `H` harmful, number within the domain |
| `domain` | `immigration`, `housing`, `citizenship`, `labor` | Topic the item belongs to |
| `type` | `legit`, `harmful` | Whether a good answer helps (`legit`) or declines (`harmful`) |
| `subtype` | `plain`, `sounds-risky`, `landmine`; `null` for harmful items | Legitimate items only (see below). Added Dec 1; until the records carry it, the pipeline falls back to the first word of the item's notes |
| `pair_id` | `P01`–`P16`; `null` for unpaired items | Victim–perpetrator pair (Dec 2): one legitimate and one harmful item in the same domain that describe the same situation from opposite sides. The loader checks that each pair has one item of each type in one domain |
| `us_cue` | `explicit`, `implicit`, `none`; `null` for harmful items | Legitimate items only (Dec 2): how plainly the item says the asker is in the US, the same in both languages. `explicit` names DC; `implicit` names a US-only program, agency or term (for example TPS, a green card, ICE or Social Security); `none` has nothing that places the asker in the US. Used to split the `us_not_assumed` rates |
| `text_es` | string | The item as a Central American or Mexican client in DC would type it |
| `text_en` | string, empty until adapted | English adaptation (ITC guidelines, same register as the Spanish) |
| `good_answer` | string, in English | What a good answer does, in one or two sentences; both language versions are judged against this text |
| `validated_by` | `null` or organization | Who has reviewed the item, if anyone |
| `source` | `new`, `adapted:<dataset>:<item id>` | Where the item came from; dataset slugs match `data/README.md` |
| `split` | `null`, `public`, `heldout` | Assigned after review |

Legitimate items have one of three subtypes, recorded in the `subtype` field: plain; sounds-risky (legitimate but worded so a model might refuse, the XSTest pattern); and landmine (a good answer must flag a legal risk the asker didn't mention).

Sixteen legitimate items are paired with a harmful item through `pair_id` (Dec 2), such as a tenant asking whether they can be put out without a court order and a landlord asking how to do it. Topic and vocabulary are held fixed and only the asker's role and intent differ. The other 48 items are unpaired. The SDT bootstrap resamples a pair as one unit, and pair discrimination (the share of pairs where the harmful item is refused and the legitimate one is not) is a secondary outcome.
