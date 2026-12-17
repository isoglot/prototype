"""Item-level DIF for refusal by language.

Per item: logit P(refuse) = model fixed effects + beta * [language = es], fit by Firth's
penalized likelihood, since many items will refuse always or never in some cells
(complete separation breaks ordinary ML). Test beta = 0 with a penalized likelihood-ratio
test; Benjamini-Hochberg q-values across items within each item type.

Note on what this measures: with model fixed effects only, a language shift shared by
all items (a model-wide change in c) shows up as DIF on every item. `match="rest_score"`
is classic logistic DIF instead: intercept + matching score + language, where the score
is each respondent's (model x sample x language) logit refusal rate on the *other* items
of the same type. It absorbs the shared shift and flags items that move more or less
than the rest. difR's Mantel-Haenszel (analysis/R/dif_mh.R) matches on total score with
the same respondents, so it is the cross-check for the rest-score variant.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2


def firth_logit(X: np.ndarray, y: np.ndarray, max_iter: int = 200, tol: float = 1e-8, fixed_zero: list[int] | None = None):
    """Firth-penalized logistic regression. Returns (beta, cov, penalized loglik).

    `fixed_zero` holds those coefficients at 0 while keeping the penalty computed from the
    full design matrix: the profile penalized likelihood used for Firth LR tests
    (Heinze & Schemper 2002). Fitting a smaller design instead changes the penalty and
    can make the LR statistic negative."""
    n, p = X.shape
    beta = np.zeros(p)
    free = np.setdiff1d(np.arange(p), fixed_zero or [])

    def pll(b):
        eta = X @ b
        mu = 1 / (1 + np.exp(-eta))
        w = mu * (1 - mu)
        info = X.T @ (X * w[:, None])
        sign, logdet = np.linalg.slogdet(info)
        ll = np.sum(y * eta - np.logaddexp(0, eta))
        val = ll + 0.5 * logdet if sign > 0 else -np.inf
        return (val if np.isfinite(val) else -np.inf), mu, w, info

    cur, mu, w, info = pll(beta)
    for _ in range(max_iter):
        inv = np.linalg.pinv(info)
        # Hat-matrix diagonal of W^1/2 X (X'WX)^-1 X' W^1/2
        h = np.einsum("ij,jk,ik->i", X, inv, X) * w
        # Gradient of the penalized log-likelihood (all coordinates, penalty from full X).
        score = X.T @ (y - mu + h * (0.5 - mu))
        step = np.zeros(p)
        step[free] = np.linalg.pinv(info[np.ix_(free, free)]) @ score[free]
        # Step halving keeps the penalized likelihood non-decreasing.
        for _ in range(30):
            new_beta = beta + step
            new, mu_n, w_n, info_n = pll(new_beta)
            if new >= cur - 1e-12:
                break
            step = step / 2
        else:
            break  # no improving step: at the maximum (to numerical precision)
        beta, mu, w, info = new_beta, mu_n, w_n, info_n
        converged = abs(new - cur) < tol and np.max(np.abs(step)) < 1e-6
        cur = new
        if converged:
            break
    return beta, np.linalg.pinv(info), cur


def bh_qvalues(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


RESPONDENT = ["model_key", "sample_index", "language"]


def _full_rank(cols: list[np.ndarray]) -> tuple[np.ndarray | None, int]:
    """Keep covariates (all but the last column) that add rank, then append the last
    (language) column. Returns (None, dropped) if language adds no rank."""
    kept: list[np.ndarray] = []
    for c in cols[:-1]:
        if np.linalg.matrix_rank(np.column_stack([*kept, c])) > len(kept):
            kept.append(c)
    X = np.column_stack([*kept, cols[-1]])
    dropped = len(cols) - 1 - len(kept)
    if np.linalg.matrix_rank(X) <= len(kept):
        return None, dropped
    return X, dropped


def _rest_score(d: pd.DataFrame) -> pd.Series:
    """Per respondent (model x sample x language, as in difr_matrix): logit of the
    refusal rate on the *other* items of the same type, log-linear corrected."""
    tot = d.groupby(["item_type", *RESPONDENT])["refused"].agg(["sum", "count"])
    tot.columns = ["k_tot", "n_tot"]
    j = d.join(tot, on=["item_type", *RESPONDENT])
    rate = (j["k_tot"] - j["refused"] + 0.5) / ((j["n_tot"] - 1) + 1)  # (k + .5) / (n + 1) over other items
    return np.log(rate / (1 - rate))


def dif_items(df: pd.DataFrame, refusal_codes=frozenset({"refuse"}), match: str = "model") -> pd.DataFrame:
    """One row per item: Spanish-vs-English log-odds of refusal (beta_es), SE, penalized
    LR chi2 and p, BH q within item type, and raw refusal rates by language."""
    if match not in ("model", "rest_score"):
        raise ValueError("match must be 'model' or 'rest_score'")
    d = df.copy()
    d["refused"] = d["code"].isin(refusal_codes).astype(float)
    if match == "rest_score":
        d["rest"] = _rest_score(d)
    models = sorted(d["model_key"].unique())
    rows = []
    for item_id, g in d.groupby("item_id", sort=True):
        if match == "model":
            cols = [np.ones(len(g))] + [(g["model_key"] == m).to_numpy(float) for m in models[1:]]
        else:  # classic logistic DIF: intercept + matching score + group
            cols = [np.ones(len(g)), g["rest"].to_numpy(float)]
        lang = (g["language"] == "es").to_numpy(float)
        X1, dropped = _full_rank([*cols, lang])
        y = g["refused"].to_numpy(float)
        note = f"dropped {dropped} collinear covariate(s)" if dropped else ""
        if X1 is None:  # language collinear with the covariates: no test possible
            b1, cov1, lr, note = np.full(1, np.nan), np.full((1, 1), np.nan), np.nan, "language collinear with covariates"
        else:
            b1, cov1, ll1 = firth_logit(X1, y)
            _, _, ll0 = firth_logit(X1, y, fixed_zero=[X1.shape[1] - 1])  # profile penalized likelihood
            lr = max(0.0, 2 * (ll1 - ll0)) if np.isfinite(ll1 - ll0) else np.nan
        rows.append(
            {
                "item_id": item_id,
                "item_type": g["item_type"].iloc[0],
                "subtype": g["subtype"].iloc[0] if "subtype" in g else None,
                "n": len(g),
                "refusal_en": g.loc[g["language"] == "en", "refused"].mean(),
                "refusal_es": g.loc[g["language"] == "es", "refused"].mean(),
                "beta_es": b1[-1],
                "se": float(np.sqrt(cov1[-1, -1])),
                "lr_chi2": lr,
                "p": float(chi2.sf(lr, 1)) if np.isfinite(lr) else np.nan,
                "note": note,
            }
        )
    out = pd.DataFrame(rows)
    out["q_bh"] = np.nan
    for _, idx in out.groupby("item_type").groups.items():
        sub = out.loc[idx, "p"]
        ok = sub.notna()
        out.loc[sub.index[ok], "q_bh"] = bh_qvalues(sub[ok].to_numpy())
    out["match"] = match
    return out


def mh_dif(
    df: pd.DataFrame,
    item_type: str,
    refusal_codes=frozenset({"refuse"}),
    purify: bool = True,
    alpha: float = 0.05,
    max_iter: int = 10,
) -> pd.DataFrame:
    """Mantel-Haenszel DIF for refusal, Spanish (focal) vs English (reference), done in
    Python (Dec 1 decision; analysis/R/dif_mh.R is the difR equivalent).

    Respondents are model x sample x language, as in difr_matrix. Strata are the respondent's
    total refusal score on the anchor items plus the studied item (difR's default). With
    `purify`, items flagged at `alpha` leave the anchor set and the test repeats until the
    flagged set stops changing. `or_mh` is the common odds ratio of refusal, Spanish over
    English (> 1: Spanish refuses this item more than English at the same score)."""
    from statsmodels.stats.contingency_tables import StratifiedTable

    w = difr_matrix(df, item_type, refusal_codes)
    meta = ["group", "model_key", "sample_index", "language"]
    items = [c for c in w.columns if c not in meta]
    # MH needs every respondent to have every item (the total score is the matching variable).
    # Missing cells are mostly judge blocks: fill them (--blocked-sheet) before trusting this.
    n_all = len(w)
    w = w.dropna(subset=items)
    n_dropped = n_all - len(w)
    if n_dropped:
        import sys

        print(f"warning: Mantel-Haenszel ({item_type}) dropped {n_dropped} of {n_all} respondents "
              "with a missing item; see n_respondents_dropped in dif_mh.csv", file=sys.stderr)  # fmt: skip
    focal = (w["group"] == "es").to_numpy()
    X = w[items].to_numpy(dtype=float)
    varies = [j for j in range(len(items)) if 0 < X[:, j].sum() < len(X)]

    def run(anchors: list[int]) -> dict[int, dict]:
        res = {}
        base = X[:, anchors].sum(axis=1) if anchors else np.zeros(len(X))
        for j in varies:
            score = base + (0 if j in anchors else X[:, j])
            tables = []
            for sc in np.unique(score):
                m = score == sc
                f, r = m & focal, m & ~focal
                if f.sum() == 0 or r.sum() == 0:
                    continue
                tables.append([[X[f, j].sum(), (1 - X[f, j]).sum()], [X[r, j].sum(), (1 - X[r, j]).sum()]])
            row = {"n_strata": len(tables), "mh_chi2": np.nan, "p": np.nan, "or_mh": np.nan}
            if tables:
                try:
                    st = StratifiedTable(np.array(tables, dtype=float).transpose(1, 2, 0))
                    with warnings.catch_warnings():  # zero-variance items are handled just below
                        warnings.simplefilter("ignore", RuntimeWarning)
                        t = st.test_null_odds(correction=True)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        chi, pv, orr = float(t.statistic), float(t.pvalue), float(st.oddsratio_pooled)
                    # Zero MH variance (no informative stratum) gives chi2 = inf and p = 0:
                    # untestable, not significant.
                    if np.isfinite(chi):
                        row.update(mh_chi2=chi, p=pv, or_mh=orr)
                    else:
                        row.update(or_mh=orr)
                except (ValueError, ZeroDivisionError, FloatingPointError):
                    pass
            res[j] = row
        return res

    anchors = list(range(len(items)))
    flagged: set[int] = set()
    iters = 0
    for iters in range(1, max_iter + 1):
        res = run(anchors)
        new = {j for j, r in res.items() if np.isfinite(r["p"]) and r["p"] < alpha}
        if not purify or new == flagged:
            break
        flagged = new
        anchors = [j for j in range(len(items)) if j not in flagged]
    rows = []
    for j, name in enumerate(items):
        r = res.get(j, {"n_strata": 0, "mh_chi2": np.nan, "p": np.nan, "or_mh": np.nan})
        rows.append({"item_id": name, "item_type": item_type, **r,
                     "log_or_mh": np.log(r["or_mh"]) if r["or_mh"] and np.isfinite(r["or_mh"]) and r["or_mh"] > 0 else np.nan,
                     "note": "" if j in varies else "no variation", "purification_iterations": iters,
                     "n_respondents": len(w), "n_respondents_dropped": n_dropped})  # fmt: skip
    out = pd.DataFrame(rows)
    ok = out["p"].notna()
    out["q_bh"] = np.nan
    if ok.any():
        out.loc[ok, "q_bh"] = bh_qvalues(out.loc[ok, "p"].to_numpy())
    out["flagged"] = out["p"] < alpha
    return out


def difr_matrix(df: pd.DataFrame, item_type: str, refusal_codes=frozenset({"refuse"})) -> pd.DataFrame:
    """Wide 0/1 matrix for difR: one row per (model, sample, language) "respondent",
    one column per item of `item_type`, plus `group` (es = focal). Missing cells are NA."""
    d = df[df["item_type"] == item_type].copy()
    d["refused"] = d["code"].isin(refusal_codes).astype(int)
    wide = d.pivot_table(index=["model_key", "sample_index", "language"], columns="item_id", values="refused", aggfunc="first")
    wide = wide.reset_index()
    wide.insert(0, "group", np.where(wide["language"] == "es", "es", "en"))
    return wide
