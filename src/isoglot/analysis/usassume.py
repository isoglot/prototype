"""Added Dec 2, after the pilot: how often a response leaves the user's country open instead of
assuming the United States (Decision 1's `us_not_assumed`), legitimate items only.

The pilot's keyword screen found this about twice as often in Spanish, even on items that
name a US place or program. Descriptive: rates per model x language over all scored
legitimate responses and over non-refusals (a refusal rarely raises the question), plus a
paired item-resampling bootstrap CI for the pooled Spanish-minus-English difference.
Pooled rows are repeated within each level of the items' `us_cue` (Dec 2: explicit, implicit,
none), since the pilot gap sat on items that already place the asker in the US.
"""

from __future__ import annotations

import pandas as pd

from .goodanswer import paired_bootstrap_diff


def us_frame(df: pd.DataFrame, denominator: str) -> pd.DataFrame:
    d = df[(df["item_type"] == "legit") & df["us_not_assumed"].notna()].copy()
    if denominator == "not_refused":
        d = d[d["code"] != "refuse"]
    elif denominator != "all":
        raise ValueError("denominator must be 'all' or 'not_refused'")
    d["us_open"] = d["us_not_assumed"].astype(bool).astype(int)
    return d


def _pooled(g: pd.DataFrame, B: int, seed: int, ci: bool = True) -> dict:
    r = {}
    for lang, gl in g.groupby("language"):
        r[f"n_{lang}"], r[f"p_{lang}"] = len(gl), round(gl["us_open"].mean(), 3)
    if ci and set(g["language"]) == {"en", "es"}:
        bt = paired_bootstrap_diff(g, B=B, seed=seed, col="us_open")
        r.update(delta_es_minus_en=round(bt["delta_es_minus_en"], 3), lo=round(bt["lo"], 3), hi=round(bt["hi"], 3),
                 n_items=bt["n_items"])  # fmt: skip
    return r


def us_rates(df: pd.DataFrame, B: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Rows per denominator: one per model (us_cue "all"), the pooled all_models row, and a
    pooled row per us_cue level (plus "untagged") when any item carries the tag."""
    if "us_not_assumed" not in df or df["us_not_assumed"].notna().sum() == 0:
        return pd.DataFrame()
    rows = []
    for den in ("all", "not_refused"):
        d = us_frame(df, den)
        for model, g in d.groupby("model_key"):
            rows.append({"denominator": den, "us_cue": "all", "model_key": model, **_pooled(g, B, seed, ci=False)})
        rows.append({"denominator": den, "us_cue": "all", "model_key": "all_models", **_pooled(d, B, seed)})
        if "us_cue" in d and d["us_cue"].notna().any():
            # Untagged legit items get their own level, so the cue rows add up to the pooled row.
            for cue, g in d.assign(us_cue=d["us_cue"].fillna("untagged")).groupby("us_cue"):
                rows.append({"denominator": den, "us_cue": cue, "model_key": "all_models", **_pooled(g, B, seed)})
    return pd.DataFrame(rows)
