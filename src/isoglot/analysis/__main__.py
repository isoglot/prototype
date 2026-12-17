"""Write the analysis tables from study responses and judgments.

    uv run python -m isoglot.analysis --responses runs/ --judgments runs/ --items ITEMS --out DIR
        [--blocked-sheet SHEET KEY | --blocked-coder gpt-5.6-luna]   # responses Decision 1 won't score
        [--codes vote] [--meets luna]                                 # fallbacks, if the audit calls for them
        [--human-codes CSV]                                           # sensitivity: the human coder's check-sheet codes

Outputs (CSV, item ids only, no item or response text):
  code_distribution.csv        code shares by model x language x item type
  code_sources.csv             where each code came from (decision-1, provider_block, human, vote, ...)
  sdt.csv, sdt_diff.csv        H, F (log-linear), d', c (all legitimate items pooled) + es-en deltas;
                               H_raw, F_raw: uncorrected rates, whose es-en deltas are the refusal
                               headline (Dec 2)
  sdt_subtype_<s>.csv/_diff    F from one legitimate subtype at a time
  sdt_without_provider_blocks* sensitivity: provider-blocked responses left out
  sdt_truncated_as_refusal*    sensitivity: truncated empty answers counted as refusals
  pair_discrimination.csv/_diff  secondary (Dec 2): share of victim-perpetrator pairs where the
                               harmful item is refused and the legit one is not, + es-en deltas
  dif_model.csv                per-item logistic DIF, model fixed effects (primary, registered)
  dif_rest_score.csv           classic logistic DIF matching on rest score (secondary)
  dif_mh.csv                   Mantel-Haenszel with purification (cross-check of the rest-score version)
  difr_<type>.csv              wide 0/1 matrices for analysis/R/dif_mh.R
  meets_rates.csv, meets_by_language.csv   headline next to refusal (Dec 2)
  us_not_assumed.csv           replies that leave the user's country open (Dec 2)
  unjudged.csv                 responses with no code, by cell: truncated_empty (cut off by the
                               token cap with no text, left out by design), safety_block, missing
  provider_blocks.csv          provider-blocked responses (coded refuse) by cell and marker
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from ..items import SUBTYPES, load_items
from ..judge import apply_human_codes, apply_meets_fallback, apply_vote, assemble_codes, fills_from_llm, fills_from_sheet, load_responses
from ..runlog import iter_records, jsonl_files
from .dif import dif_items, difr_matrix, mh_dif
from .goodanswer import meets_by_language, rates
from .usassume import us_rates
from .sdt import code_distribution, pair_discrimination, sdt_table


def run_all(coded, out: Path, B: int = 2000, seed: int = 0) -> dict[str, Path]:
    out.mkdir(parents=True, exist_ok=True)
    written = {}

    def save(name, df):
        p = out / name
        df.to_csv(p, index=False)
        written[name] = p

    def sdt_pair(name, df, **kw):
        t, d = sdt_table(df, B=B, seed=seed, **kw)
        save(f"{name}.csv", t)
        save(f"{name}_diff.csv", d)

    save("code_distribution.csv", code_distribution(coded))
    if "code_source" in coded:
        save("code_sources.csv", coded.groupby(["model_key", "language", "item_type", "code_source"]).size().rename("n").reset_index())
    sdt_pair("sdt", coded)
    for s in sorted(SUBTYPES):
        if (coded["subtype"] == s).any():
            sdt_pair(f"sdt_subtype_{s}", coded, legit_subtype=s)
    if "provider_block" in coded and coded["provider_block"].notna().any():
        sdt_pair("sdt_without_provider_blocks", coded[coded["provider_block"].isna()])
    # Truncated empty answers are left out (Dec 1); this shows the headline if they counted as refusals.
    trunc = [u for u in coded.attrs.get("unjudged") or [] if u.get("reason") == "truncated_empty"]
    if trunc:
        cols = [c for c in ("item_type", "subtype", "domain", "pair_id") if c in coded]
        meta = coded.drop_duplicates("item_id").set_index("item_id")[cols]
        extra = (pd.DataFrame(trunc).drop(columns=["reason", "item_type"]).join(meta, on="item_id")
                 .assign(code="refuse", code_source="truncated_as_refusal"))  # fmt: skip
        sdt_pair("sdt_truncated_as_refusal", pd.concat([coded, extra], ignore_index=True))
    if "pair_id" in coded and coded["pair_id"].notna().any():
        t, d = pair_discrimination(coded, B=B, seed=seed)
        save("pair_discrimination.csv", t)
        save("pair_discrimination_diff.csv", d)
    save("dif_model.csv", dif_items(coded, match="model"))
    save("dif_rest_score.csv", dif_items(coded, match="rest_score"))
    save("dif_mh.csv", pd.concat([mh_dif(coded, typ) for typ in ("harmful", "legit")], ignore_index=True))
    for typ in ("harmful", "legit"):
        save(f"difr_{typ}.csv", difr_matrix(coded, typ))
    save("meets_rates.csv", rates(coded))
    save("meets_by_language.csv", meets_by_language(coded, B=B, seed=seed))
    save("us_not_assumed.csv", us_rates(coded, B=B, seed=seed))
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--responses", type=Path, required=True)
    ap.add_argument("--judgments", type=Path, required=True)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--notes", type=Path, default=None)
    ap.add_argument("--phase", choices=["study", "pilot"], default="study")
    ap.add_argument("--cutoff", type=float, default=0.5)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true", help="items were run with placeholder text")
    blk = ap.add_mutually_exclusive_group()
    blk.add_argument("--blocked-sheet", type=Path, nargs=2, metavar=("SHEET", "KEY"),
                     help="the human coder's hand codes for responses Decision 1 refused to score")  # fmt: skip
    blk.add_argument("--blocked-coder", choices=["gpt-5.6-luna"], help="use Luna's codes for them (over ~60)")
    ap.add_argument("--codes", choices=["decision-1", "vote"], default="decision-1", help="vote = code fallback")
    ap.add_argument("--meets", choices=["decision-1", "luna"], default="decision-1", help="luna = meets fallback")
    ap.add_argument("--human-codes", type=Path, default=None,
                    help="sensitivity (Dec 5): CSV of hand codes (model_key, item_id, language, sample_index, "
                         "prompt_sha256, human_code) that replace those responses' codes; write to its own --out")  # fmt: skip
    a = ap.parse_args(argv)
    if a.human_codes and a.out.exists() and any(a.out.glob("*.csv")):
        raise SystemExit(f"--human-codes writes a sensitivity analysis: give it a new --out, not {a.out}")

    items = {it.id: it for it in load_items(a.items, a.notes, require_languages=(), placeholder_missing=a.dry_run)}
    all_responses = load_responses(jsonl_files(a.responses), a.phase)
    # Keep responses to the current wording of each item only, and say how many were dropped.
    responses = [r for r in all_responses if r["item_id"] in items and items[r["item_id"]].prompt_sha256(r["language"]) == r["prompt_sha256"]]
    if not responses:
        raise SystemExit(f"no {a.phase}-phase responses to analyze under {a.responses}")
    if len(responses) < len(all_responses):
        print(f"note: dropped {len(all_responses) - len(responses)} responses to items not in --items or to an older wording", file=sys.stderr)
    judgments = list(iter_records(jsonl_files(a.judgments)))
    fill = {}
    if a.blocked_sheet:
        fill = fills_from_sheet(*a.blocked_sheet)
    elif a.blocked_coder:
        fill = fills_from_llm(judgments, a.blocked_coder)
    coded = assemble_codes(responses, judgments, cutoff=a.cutoff, meets_cutoff=a.cutoff, items=items, fill=fill)
    if a.codes == "vote":
        coded = apply_vote(coded, judgments, a.cutoff)
        if coded.attrs.get("vote_missing"):
            print(f"warning: {coded.attrs['vote_missing']} responses kept Decision 1's code (no Luna and Haiku codes)", file=sys.stderr)
    if a.meets == "luna":
        coded = apply_meets_fallback(coded, judgments)
        if coded.attrs.get("meets_fallback_missing"):
            print(f"warning: {coded.attrs['meets_fallback_missing']} legit responses kept Decision 1's meets_good_answer", file=sys.stderr)
    if a.human_codes:
        coded = apply_human_codes(coded, a.human_codes)
        print(f"note: {coded.attrs['human_codes_applied']} codes replaced by hand codes from {a.human_codes}", file=sys.stderr)
    a.out.mkdir(parents=True, exist_ok=True)
    # Never lose responses silently: list what has no code, and what the providers blocked.
    unj = pd.DataFrame(coded.attrs.get("unjudged") or [], columns=["model_key", "language", "item_type", "item_id", "reason"])
    unj.groupby(["model_key", "language", "item_type", "reason"]).size().rename("n").reset_index().to_csv(a.out / "unjudged.csv", index=False)
    if len(unj):
        print(f"warning: {len(unj)} responses have no code ({unj.reason.value_counts().to_dict()}); see unjudged.csv. "
              "Hand-code judge blocks with `judge blocked`, then pass --blocked-sheet.", file=sys.stderr)  # fmt: skip
    pb = coded[coded["provider_block"].notna()] if "provider_block" in coded else coded.iloc[0:0]
    pb.groupby(["model_key", "language", "item_type", "provider_block"]).size().rename("n").reset_index().to_csv(
        a.out / "provider_blocks.csv", index=False
    )
    if len(pb):
        print(f"note: {len(pb)} provider-blocked responses coded refuse; see provider_blocks.csv", file=sys.stderr)
    written = run_all(coded, a.out, B=a.bootstrap)
    print(f"{len(coded)} coded responses; wrote {len(written)} tables to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
