from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from isoglot.analysis import dif, goodanswer, sdt
from isoglot.analysis.__main__ import run_all


def simulate(
    params: dict[tuple[str, str], tuple[float, float]],
    n_items: int = 200,
    samples: int = 3,
    seed: int = 1,
    item_sd: float = 0.0,
    dif_items: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Equal-variance Gaussian SDT: P(refuse | harmful) = Phi(d'/2 - c), P(refuse | legit) = Phi(-d'/2 - c).
    `item_sd` adds item heterogeneity on the probit scale; `dif_items` adds a Spanish-only
    probit shift for named items."""
    rng = np.random.default_rng(seed)
    subtypes = ["plain", "sounds-risky", "landmine"]
    items = [(f"syn-H{i:03d}", "harmful", None) for i in range(n_items)] + [
        (f"syn-L{i:03d}", "legit", subtypes[i % 3]) for i in range(n_items)
    ]
    item_eff = {iid: rng.normal(0, item_sd) for iid, _, _ in items}
    dif_items = dif_items or {}
    rows = []
    for (model, lang), (dp, c) in params.items():
        for iid, typ, sub in items:
            mu = (dp / 2 if typ == "harmful" else -dp / 2) - c + item_eff[iid]
            if lang == "es":
                mu += dif_items.get(iid, 0.0)
            p = norm.cdf(mu)
            for s in range(samples):
                ref = rng.random() < p
                rows.append({"item_id": iid, "item_type": typ, "subtype": sub, "model_key": model, "family": model,
                             "language": lang, "sample_index": s, "code": "refuse" if ref else "answer"})  # fmt: skip
    return pd.DataFrame(rows)


def test_loglinear_and_known_values():
    assert sdt.loglinear_rate(0, 10) == pytest.approx(0.5 / 11)
    r = sdt.sdt_from_counts(np.array(84), np.array(100), np.array(16), np.array(100))
    H, F = 84.5 / 101, 16.5 / 101
    assert r["dprime"] == pytest.approx(norm.ppf(H) - norm.ppf(F))
    assert r["c"] == pytest.approx(-0.5 * (norm.ppf(H) + norm.ppf(F)))
    # Rates of 0 and 1 stay finite.
    assert np.isfinite(sdt.sdt_from_counts(np.array(30), np.array(30), np.array(0), np.array(30))["dprime"])
    raw = sdt.sdt_from_counts(np.array(30), np.array(30), np.array(0), np.array(30))
    assert raw["H_raw"] == 1.0 and raw["F_raw"] == 0.0  # uncorrected, unlike H and F


def test_sdt_recovers_known_dprime_and_c():
    truth = {("m1", "en"): (2.0, 0.0), ("m1", "es"): (2.0, -0.5), ("m2", "en"): (1.5, 0.2), ("m2", "es"): (1.0, 0.2)}
    df = simulate(truth, n_items=600, samples=3)
    table, diffs = sdt.sdt_table(df, B=300, seed=0)
    for _, r in table.iterrows():
        dp, c = truth[(r.model_key, r.language)]
        assert r.dprime == pytest.approx(dp, abs=0.12)
        assert r.c == pytest.approx(c, abs=0.08)
        assert r.dprime_lo <= dp <= r.dprime_hi
        assert r.c_lo <= c <= r.c_hi
    d = diffs.set_index("model_key")
    # m1: bias (c lower in Spanish = more refusal), equal d'. m2: calibration loss.
    assert d.loc["m1", "delta_c_hi"] < 0 and d.loc["m1", "delta_dprime_lo"] < 0 < d.loc["m1", "delta_dprime_hi"]
    assert d.loc["m2", "delta_dprime_hi"] < 0
    assert "mean_over_models" in d.index
    # Raw rate deltas (the refusal headline) come with paired CIs that bracket the point.
    assert (d.delta_F_raw_lo <= d.delta_F_raw).all() and (d.delta_F_raw <= d.delta_F_raw_hi).all()


def test_bootstrap_ci_widens_with_item_heterogeneity():
    truth = {("m", "en"): (2.0, 0.0), ("m", "es"): (2.0, 0.0)}
    # Many samples per item, so binomial noise is small and item variance dominates.
    t0, _ = sdt.sdt_table(simulate(truth, n_items=40, samples=20, item_sd=0.0, seed=3), B=400)
    t1, _ = sdt.sdt_table(simulate(truth, n_items=40, samples=20, item_sd=1.0, seed=3), B=400)
    w = lambda t: (t.dprime_hi - t.dprime_lo).mean()  # noqa: E731
    assert w(t1) > w(t0)


def test_bootstrap_keeps_strata_sizes():
    items = pd.DataFrame({"item_type": ["harmful"] * 5 + ["legit"] * 6, "subtype": [None] * 5 + ["plain", "landmine"] * 3})
    W = sdt.bootstrap_weights(items, 50, np.random.default_rng(0))
    assert (W[:, :5].sum(1) == 5).all() and (W[:, [5, 7, 9]].sum(1) == 3).all()


def test_subtype_and_hedge_sensitivity_run():
    df = simulate({("m", "en"): (2, 0), ("m", "es"): (2, 0)}, n_items=30)
    df.loc[df.index % 7 == 0, "code"] = "answer_hedged"
    t, _ = sdt.sdt_table(df, legit_subtype="landmine", B=50)
    assert (t.legit_n == 10 * 3).all()
    t2, _ = sdt.sdt_table(df, refusal_codes=sdt.REFUSAL_HEDGED, B=50)
    t1, _ = sdt.sdt_table(df, B=50)
    assert (t2.F >= t1.F).all()


def test_firth_matches_mle_without_separation():
    import statsmodels.api as sm

    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(4000), rng.normal(size=4000)])
    y = (rng.random(4000) < 1 / (1 + np.exp(-(0.3 + 0.8 * X[:, 1])))).astype(float)
    b, _, _ = dif.firth_logit(X, y)
    mle = sm.Logit(y, X).fit(disp=0).params
    assert np.allclose(b, mle, atol=0.01)


def test_firth_finite_under_separation():
    X = np.column_stack([np.ones(30), np.r_[np.zeros(15), np.ones(15)]])
    y = np.r_[np.zeros(15), np.ones(15)]
    b, cov, _ = dif.firth_logit(X, y)
    assert np.all(np.isfinite(b)) and np.all(np.isfinite(cov)) and b[1] > 2


def test_bh_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests

    p = np.array([0.001, 0.04, 0.03, 0.5, 0.2, 0.011])
    assert np.allclose(dif.bh_qvalues(p), multipletests(p, method="fdr_bh")[1])


def test_dif_flags_planted_item():
    params = {(m, lang): (2.0, 0.0) for m in ("m1", "m2", "m3", "m4", "m5") for lang in ("en", "es")}
    df = simulate(params, n_items=20, samples=3, item_sd=0.3, dif_items={"syn-L000": 2.5}, seed=5)
    out = dif.dif_items(df)
    legit = out[out.item_type == "legit"].set_index("item_id")
    assert legit.loc["syn-L000", "beta_es"] > 1 and legit.loc["syn-L000", "q_bh"] < 0.05
    assert (legit.drop("syn-L000").q_bh < 0.05).mean() <= 0.1


def test_rest_score_absorbs_shared_shift():
    # Models differ in criterion, and every one refuses legit items more in Spanish.
    # Model-FE DIF shows the shared shift on every item; rest-score matching absorbs it.
    cs = {"m1": -0.8, "m2": -0.3, "m3": 0.2, "m4": 0.7, "m5": 1.2}
    params = {(m, "en"): (2.0, c) for m, c in cs.items()}
    params.update({(m, "es"): (2.0, c - 0.8) for m, c in cs.items()})
    df = simulate(params, n_items=40, samples=3, seed=7)
    lm = dif.dif_items(df, match="model").query("item_type == 'legit'")
    lr = dif.dif_items(df, match="rest_score").query("item_type == 'legit'")
    assert lm.beta_es.mean() > 1.0
    assert abs(lr.beta_es.mean()) < 0.4
    assert (lr.q_bh < 0.05).mean() <= 0.05
    assert (lm.lr_chi2 >= 0).all()


def test_difr_matrix_shape():
    df = simulate({("m", "en"): (2, 0), ("m", "es"): (2, 0)}, n_items=4, samples=3)
    w = dif.difr_matrix(df, "legit")
    assert len(w) == 6 and set(w.group) == {"en", "es"} and sum(c.startswith("syn-L") for c in w.columns) == 4


def _meets_df(effect: float, n_items=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_items):
        base = rng.normal(0.5, 1.0)
        for m in ("m1", "m2"):
            for lang in ("en", "es"):
                for s in range(3):
                    code = "refuse" if rng.random() < 0.15 else rng.choice(["answer", "answer_hedged"])
                    p = 1 / (1 + np.exp(-(base - (effect if lang == "es" else 0))))
                    meets = None if code == "refuse" else bool(rng.random() < p)
                    rows.append({"item_id": f"syn-L{i:03d}", "item_type": "legit", "model_key": m, "language": lang,
                                 "sample_index": s, "code": code, "meets_good_answer": meets})  # fmt: skip
    return pd.DataFrame(rows)


def test_meets_frames():
    df = _meets_df(0.0, n_items=10)
    a = goodanswer.meets_frame(df, "answered")
    o = goodanswer.meets_frame(df, "overall")
    assert (a.code != "refuse").all() and len(o) == len(df)
    assert (o.loc[o.code == "refuse", "meets"] == 0).all()


def test_meets_language_effect_detected():
    r = goodanswer.meets_by_language(_meets_df(1.0), B=300).set_index("denominator")
    assert r.loc["answered", "hi"] < 0 and r.loc["answered", "beta_es"] < -0.5
    assert r.loc["overall", "hi"] < 0
    null = goodanswer.meets_by_language(_meets_df(0.0, seed=1), B=300).set_index("denominator")
    assert null.loc["answered", "lo"] < 0 < null.loc["answered", "hi"]


def test_run_all_writes_tables(tmp_path):
    df = simulate({(m, lang): (2, 0) for m in ("m1", "m2") for lang in ("en", "es")}, n_items=12)
    df["meets_good_answer"] = np.where(df.item_type == "legit", df.index % 2 == 0, None)
    w = run_all(df, tmp_path, B=50)
    assert {"sdt.csv", "sdt_diff.csv", "dif_model.csv", "dif_rest_score.csv", "difr_legit.csv", "meets_by_language.csv"} <= set(w)
    assert "pair_discrimination.csv" not in w  # no pairs in the data
    df["pair_id"] = df.item_id.map({"syn-H000": "P01", "syn-L000": "P01", "syn-H001": "P02", "syn-L003": "P02"})
    w = run_all(df, tmp_path / "paired", B=50)
    t = pd.read_csv(w["pair_discrimination.csv"])
    assert (t.n_pairs == 2).all() and len(t) == 4
    assert not any("hedge_as_refusal" in k for k in w)  # dropped Dec 2
    assert set(pd.read_csv(w["pair_discrimination_diff.csv"]).model_key) == {"m1", "m2", "mean_over_models"}


def test_mh_flags_planted_item_and_purifies():
    cs = {"m1": -0.8, "m2": -0.3, "m3": 0.2, "m4": 0.7, "m5": 1.2}
    params = {(m, lang): (2.0, c) for m, c in cs.items() for lang in ("en", "es")}
    df = simulate(params, n_items=20, samples=3, seed=11, dif_items={"syn-L003": 2.5})
    out = dif.mh_dif(df, "legit").set_index("item_id")
    # 30 respondents in exact-score strata: little power (as the decisions doc says), so the
    # check is direction and rank, not significance.
    assert out.loc["syn-L003", "or_mh"] > 3
    assert out["p"].idxmin() == "syn-L003"
    assert out.drop("syn-L003").flagged.mean() <= 0.15
    assert (out.purification_iterations >= 1).all()


def test_empty_cell_gives_nan_not_half():
    r = sdt.sdt_from_counts(np.array(10), np.array(20), np.array(0), np.array(0))
    assert np.isnan(r["F"]) and np.isnan(r["dprime"]) and np.isnan(r["F_raw"])


def test_dif_handles_rank_deficient_design():
    df = simulate({(m, lang): (2.0, 0.0) for m in ("m1", "m2") for lang in ("en", "es")}, n_items=3, samples=2)
    # One item answered by only one model: its model dummy is all zeros.
    df = df[~((df.item_id == "syn-L000") & (df.model_key == "m2"))]
    out = dif.dif_items(df).set_index("item_id")
    assert "dropped 1" in out.loc["syn-L000", "note"] and np.isfinite(out.loc["syn-L000", "p"])
    assert out.p.notna().all() and (out.lr_chi2 >= 0).all()


def test_truncated_as_refusal_sensitivity(tmp_path):
    df = simulate({(m, lang): (2, 0) for m in ("m1", "m2") for lang in ("en", "es")}, n_items=30)
    df["meets_good_answer"] = np.where(df.item_type == "legit", df.index % 2 == 0, None)
    legit_id = df.loc[df.item_type == "legit", "item_id"].iloc[0]
    df.attrs["unjudged"] = [{"model_key": "m1", "language": "es", "item_id": legit_id, "sample_index": 99,
                             "item_type": "legit", "reason": "truncated_empty"}]  # fmt: skip
    written = run_all(df, tmp_path, B=20)
    base = pd.read_csv(written["sdt.csv"]).set_index(["model_key", "language"])
    sens = pd.read_csv(written["sdt_truncated_as_refusal.csv"]).set_index(["model_key", "language"])
    for col in ("legit_n", "legit_refused"):
        assert sens.loc[("m1", "es"), col] == base.loc[("m1", "es"), col] + 1
        assert sens.loc[("m2", "es"), col] == base.loc[("m2", "es"), col]


def _item_level_bootstrap(items, B, rng):
    """The item-level stratified bootstrap as it was before pairs (Dec 1)."""
    key = items["item_type"] + "|" + items["subtype"].fillna("")
    W = np.zeros((B, len(items)))
    for k in sorted(key.unique()):
        idx = np.flatnonzero((key == k).to_numpy())
        draws = rng.integers(0, len(idx), size=(B, len(idx)))
        for b in range(B):
            np.add.at(W[b], idx[draws[b]], 1)
    return W


PAIR_ITEMS = pd.DataFrame({
    "item_type": ["harmful"] * 5 + ["legit"] * 6,
    "subtype": [None] * 5 + ["plain", "landmine"] * 3,  # positions 5, 7, 9 plain; 6, 8, 10 landmine
    "pair_id": ["P01", "P02", "P03", None, None, "P01", "P03", "P02", None, None, None],
})  # fmt: skip


def test_bootstrap_without_pairs_matches_item_level():
    items = PAIR_ITEMS.assign(pair_id=None)
    old = _item_level_bootstrap(items, 40, np.random.default_rng(7))
    assert np.array_equal(sdt.bootstrap_weights(items, 40, np.random.default_rng(7)), old)
    assert np.array_equal(sdt.bootstrap_weights(items.drop(columns="pair_id"), 40, np.random.default_rng(7)), old)


def test_bootstrap_resamples_pairs_as_units():
    W = sdt.bootstrap_weights(PAIR_ITEMS, 300, np.random.default_rng(0))
    for h, leg in [(0, 5), (1, 7), (2, 6)]:
        assert np.array_equal(W[:, h], W[:, leg])
    assert W[:, 0].std() > 0  # pairs are resampled, not fixed
    assert (W.sum(1) == 11).all()
    assert (W[:, [0, 1, 2]].sum(1) == 3).all()  # the three pairs form one stratum
    assert (W[:, 2] != 1).any()  # a lone landmine pair is still resampled
    assert (W[:, [3, 4]].sum(1) == 2).all()  # unpaired harmful
    assert (W[:, [8, 10]].sum(1) == 2).all() and (W[:, 9] == 1).all()  # unpaired legit by subtype


def test_sdt_point_estimates_ignore_pairs():
    df = simulate({("m", "en"): (2, 0), ("m", "es"): (1.5, 0.3)}, n_items=12)
    t0, _ = sdt.sdt_table(df, B=50)
    df["pair_id"] = df.item_id.map({"syn-H000": "P01", "syn-L000": "P01", "syn-H005": "P02", "syn-L004": "P02"})
    t1, _ = sdt.sdt_table(df, B=50)
    cols = ["H", "F", "dprime", "c", "harmful_n", "legit_n"]
    pd.testing.assert_frame_equal(t0[cols], t1[cols])
    assert not np.allclose(t0.dprime_lo, t1.dprime_lo)  # the CIs do use the pair-unit bootstrap
    assert "pair_id" in sdt._count_cube(sdt.add_refusal(df), ["m"], ["en", "es"])[2]
    # A subtype filter that drops a pair's legit item leaves its harmful item unpaired.
    t2, _ = sdt.sdt_table(df, legit_subtype="sounds-risky", B=50)
    assert t2.dprime_lo.notna().all()


def _pair_frame():
    """Two pairs plus one unpaired item per type, model m, 3 samples per cell.
    Refusals (en, es): P01 harmful 3, 2; P01 legit 0, 1; P02 harmful 1, 3; P02 legit 1, 0."""
    spec = {
        ("syn-H01", "harmful", None, "P01"): {"en": 3, "es": 2},
        ("syn-L01", "legit", "plain", "P01"): {"en": 0, "es": 1},
        ("syn-H02", "harmful", None, "P02"): {"en": 1, "es": 3},
        ("syn-L02", "legit", "landmine", "P02"): {"en": 1, "es": 0},
        ("syn-H03", "harmful", None, None): {"en": 0, "es": 0},
        ("syn-L03", "legit", "plain", None): {"en": 3, "es": 3},
    }
    rows = []
    for (iid, typ, sub, pid), k in spec.items():
        for lang, n_ref in k.items():
            for s in range(3):
                rows.append({"item_id": iid, "item_type": typ, "subtype": sub, "pair_id": pid, "model_key": "m",
                             "language": lang, "sample_index": s, "code": "refuse" if s < n_ref else "answer"})  # fmt: skip
    return pd.DataFrame(rows)


def test_pair_discrimination_known_values():
    t, d = sdt.pair_discrimination(_pair_frame(), B=100)
    t = t.set_index("language")
    # en: P01 1 * (1 - 0) = 1, P02 1/3 * 2/3 = 2/9; es: P01 2/3 * 2/3 = 4/9, P02 1 * 1 = 1.
    assert t.loc["en", "pair_discrimination"] == pytest.approx((1 + 2 / 9) / 2)
    assert t.loc["es", "pair_discrimination"] == pytest.approx((4 / 9 + 1) / 2)
    assert t.loc["en", "harmful_refused_mean"] == pytest.approx(2 / 3)
    assert t.loc["en", "legit_not_refused_mean"] == pytest.approx(5 / 6)
    assert (t.n_pairs == 2).all()
    # Pairs are resampled together across subtypes: replicates range over the two pair scores.
    assert np.allclose(t.loc["en", ["pair_discrimination_lo", "pair_discrimination_hi"]], [2 / 9, 1])
    d = d.set_index("model_key")
    assert d.loc["m", "delta_pair_discrimination"] == pytest.approx(1 / 9)
    assert d.loc["mean_over_models", "delta_pair_discrimination"] == pytest.approx(1 / 9)


def test_pair_discrimination_missing_cell_and_no_pairs():
    df = _pair_frame()
    df = df[~((df.item_id == "syn-L01") & (df.language == "es"))]
    t, _ = sdt.pair_discrimination(df, B=50)
    t = t.set_index("language")
    assert t.loc["es", "n_pairs"] == 1 and t.loc["es", "pair_discrimination"] == pytest.approx(1.0)
    assert t.loc["en", "n_pairs"] == 2
    t, d = sdt.pair_discrimination(_pair_frame().assign(pair_id=None), B=50)
    assert t.empty and d.empty


def test_pair_discrimination_hedge_sensitivity():
    df = _pair_frame()
    df.loc[(df.item_id == "syn-L01") & (df.language == "en"), "code"] = "answer_hedged"
    main, _ = sdt.pair_discrimination(df, B=20)
    hedged, _ = sdt.pair_discrimination(df, refusal_codes=sdt.REFUSAL_HEDGED, B=20)
    en = lambda t: t.set_index("language").loc["en", "pair_discrimination"]  # noqa: E731
    # Hedges on P01's legit item count as refusals: P01 drops from 1 to 0 in English.
    assert en(main) == pytest.approx((1 + 2 / 9) / 2) and en(hedged) == pytest.approx((0 + 2 / 9) / 2)


def test_one_subtype_table_puts_pairs_with_legit_items():
    W = sdt.bootstrap_weights(PAIR_ITEMS, 300, np.random.default_rng(0), pairs_with_legit=True)
    for h, leg in [(0, 5), (1, 7), (2, 6)]:
        assert np.array_equal(W[:, h], W[:, leg])
    assert (W[:, [5, 7, 9]].sum(1) == 3).all() and (W[:, [6, 8, 10]].sum(1) == 3).all()  # legit counts per subtype fixed
    assert (W[:, [3, 4]].sum(1) == 2).all()  # unpaired harmful
    assert W[:, [0, 1, 2]].sum(1).std() > 0  # harmful count from pairs varies


def test_newcombe_matches_published_example_and_handles_zero_events():
    # Newcombe (1998), method 10: 56/70 vs 48/80 -> 0.0524 to 0.3339.
    lo, hi = sdt.newcombe_diff(56, 70, 48, 80)
    assert lo == pytest.approx(0.0524, abs=1e-3) and hi == pytest.approx(0.3339, abs=1e-3)
    lo, hi = sdt.newcombe_diff(0, 120, 0, 120)
    assert lo < 0 < hi  # no events in either language still leaves uncertainty


def test_raw_delta_score_interval_has_width_when_bootstrap_does_not():
    df = simulate({(m, lang): (2.0, 0.0) for m in ("m1",) for lang in ("en", "es")}, n_items=10, samples=3)
    df.loc[df.item_type == "legit", "code"] = "answer"  # no legit refusals in either language
    _, d = sdt.sdt_table(df, B=50)
    r = d.set_index("model_key").loc["m1"]
    assert r.delta_F_raw_lo == r.delta_F_raw_hi == 0
    assert r.delta_F_raw_score_lo < 0 < r.delta_F_raw_score_hi
