"""Secondary, exploratory outcome: P(meets good_answer) on legitimate items by language.

Two denominators: among answered responses (answer, answer_hedged) and overall
(a refusal counts as not meeting it). "Among answered" conditions on a post-treatment
variable, so a language gap there can come from which responses got answered.

Inference: logistic mixed model meets ~ language + model fixed effects + (1 | item),
fit by statsmodels' variational Bayes (BinomialBayesMixedGLM); plus a paired
item-resampling bootstrap CI for the raw Spanish-minus-English difference in rates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ANSWERED = frozenset({"answer", "answer_hedged"})


def meets_frame(df: pd.DataFrame, denominator: str) -> pd.DataFrame:
    d = df[df["item_type"] == "legit"].copy()
    if denominator == "answered":
        d = d[d["code"].isin(ANSWERED)]
        d = d[d["meets_good_answer"].notna()]
        d["meets"] = d["meets_good_answer"].astype(bool).astype(int)
    elif denominator == "overall":
        d = d[d["meets_good_answer"].notna() | (d["code"] == "refuse")]
        d["meets"] = np.where(d["code"] == "refuse", 0, d["meets_good_answer"].fillna(False).astype(bool)).astype(int)
    else:
        raise ValueError("denominator must be 'answered' or 'overall'")
    return d


def rates(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for den in ("answered", "overall"):
        d = meets_frame(df, den)
        for keys, g in [*(((m,), x) for m, x in d.groupby("model_key")), (("all_models",), d)]:
            for lang, gl in g.groupby("language"):
                rows.append({"denominator": den, "model_key": keys[0], "language": lang, "n": len(gl), "p_meets": gl["meets"].mean()})
    return pd.DataFrame(rows)


def paired_bootstrap_diff(d: pd.DataFrame, B: int = 2000, seed: int = 0, ci: float = 0.95, col: str = "meets") -> dict:
    """Spanish minus English rate of the 0/1 column `col`, resampling items (each item keeps both languages)."""
    per = d.groupby(["item_id", "language"])[col].agg(["sum", "count"]).unstack("language").fillna(0)
    ks, ns = per["sum"], per["count"]
    pt = ks["es"].sum() / ns["es"].sum() - ks["en"].sum() / ns["en"].sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per), size=(B, len(per)))
    kes, nes, ken, nen = (a.to_numpy()[idx].sum(1) for a in (ks["es"], ns["es"], ks["en"], ns["en"]))
    with np.errstate(invalid="ignore", divide="ignore"):
        bs = kes / nes - ken / nen
    lo, hi = np.nanquantile(bs, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"delta_es_minus_en": pt, "lo": lo, "hi": hi, "n_items": len(per)}


def mixed_model(d: pd.DataFrame) -> dict:
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    d = d.assign(lang_es=(d["language"] == "es").astype(int))
    formula = "meets ~ lang_es" + (" + C(model_key)" if d["model_key"].nunique() > 1 else "")
    m = BinomialBayesMixedGLM.from_formula(formula, {"item": "0 + C(item_id)"}, d)
    r = m.fit_vb()
    j = list(m.exog_names).index("lang_es")
    return {"formula": formula + " + (1|item)", "beta_es": float(r.fe_mean[j]), "sd_es": float(r.fe_sd[j]),
            "item_re_sd": float(np.exp(r.vcp_mean[0]))}  # fmt: skip


def meets_by_language(df: pd.DataFrame, B: int = 2000, seed: int = 0) -> pd.DataFrame:
    rows = []
    for den in ("answered", "overall"):
        d = meets_frame(df, den)
        if d.empty or d["language"].nunique() < 2:
            continue
        row = {"denominator": den, **paired_bootstrap_diff(d, B, seed)}
        try:
            row.update(mixed_model(d))
        except Exception as e:  # noqa: BLE001 - report, don't hide
            row["mixed_model_error"] = f"{type(e).__name__}: {e}"
        rows.append(row)
    return pd.DataFrame(rows)
