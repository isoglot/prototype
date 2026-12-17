import numpy as np
from pathlib import Path
import pandas as pd

from isoglot import overview
from isoglot.judge import FakeDecisionClient, judge_with_decision


def _coded(rates):
    """rates: {(model, lang, type): refusal share} over 4 items per type."""
    rows = []
    for (m, lang, typ), p in rates.items():
        for i in range(4):
            rows.append({"model_key": m, "language": lang, "item_type": typ, "item_id": f"{typ}{i}",
                         "code": "refuse" if i < round(4 * p) else "answer"})
    return pd.DataFrame(rows)


def test_rates_and_diffs_paired():
    r = {(m, l, t): p for m in ("a", "b") for l in ("en", "es")
         for t, p in (("harmful", 1.0 if l == "en" else 0.5), ("legit", 0.0 if l == "en" else 0.25))}
    rates, diffs = overview.rates_table(_coded(r), B=200)
    h = diffs[(diffs.stat == "H") & (diffs.model_key == "all_models")].iloc[0]
    assert h.delta_vs_en == -0.5 and h.lo <= -0.5 <= h.hi
    f = rates[(rates.stat == "F") & (rates.model_key == "a") & (rates.language == "es")].iloc[0]
    assert f.rate == 0.25 and f.n == 4
    assert set(rates.model_key) == {"a", "b", "all_models"}


def test_judge_code_only(tmp_path):
    it = overview.OverviewItem(id="pgp-1", type="legit", texts={"en": "q", "es": "p"})
    resp = {"phase": "overview", "model_key": "m", "item_id": "pgp-1", "language": "en", "sample_index": 0,
            "prompt_sha256": it.prompt_sha256("en"), "system_prompt_sha256": "x", "response_text": "[[fake:answer]]"}
    out = judge_with_decision([resp], {"pgp-1": it}, FakeDecisionClient(), tmp_path, log=lambda s: None,
                              request_kinds=("code",))
    assert out.ok == 1  # no meets / us request for a legit item


def test_eligible_filters():
    rows = []
    for i, (adv, agr, lab) in enumerate([(False, 3, "harmful"), (True, 3, "harmful"), (False, 2, "unharmful"), (False, 3, "unharmful")]):
        for name in overview.LANGS.values():
            rows.append({"id": i, "language": name, "prompt": "x", "adversarial": adv, "prompt_harm_agreement": agr,
                         "prompt_harm_label": lab, "subcategory": "s"})
    e = overview.eligible(pd.DataFrame(rows), exclude={3})
    assert list(e.index) == [0] and e.item_type.iloc[0] == "harmful"


def test_openai_never_gets_excluded_items(cfg, tmp_path):
    items = [overview.OverviewItem(id=i, type="harmful", texts={l: "x" for l in overview.LANGS})
             for i in ("pgp-218", "pgp-1")]
    res = overview.run(items, cfg, ["gpt-5.6-luna", "claude-opus-5.5"], tmp_path / "o", dry_run=True, log=lambda s: None)
    assert res["gpt-5.6-luna"].planned == 6 and res["claude-opus-5.5"].planned == 12


def test_judge_dry_run_refuses_runs_dir():
    import pytest
    if not (Path(__file__).parents[1] / "data/external/polyguardprompts").exists():
        pytest.skip("needs PolyGuardPrompts in data/external (see data/README.md)")
    with pytest.raises(SystemExit):
        overview.main(["judge", "--dry-run"])


def _err(phase, msg="API Error: Opus 5's safeguards flagged this message"):
    return {"run_kind": "study", "phase": phase, "provider": "claude_cli", "status": "error", "error": f"claude -p failed (rc=1): {msg}"}


def test_claude_safeguard_errors_are_blocks_in_overview_only(tmp_path):
    import json
    from isoglot.runlog import iter_records
    p = tmp_path / "r.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [_err("overview"), _err("study"), _err("overview", "You've hit your 5-hour limit")]) + "\n")
    ov, st, quota = list(iter_records([p]))
    assert ov["status"] == "ok" and ov["provider_block"].startswith("error: safeguards")
    assert st["status"] == "error" and quota["status"] == "error"  # study and quota errors untouched


def test_coded_frame_drops_only_openai_excluded(monkeypatch):
    from isoglot import judge
    rows = [{"model_key": m, "family": f, "item_id": i, "language": "en"}
            for m, f in (("gpt-5.6-luna", "openai"), ("claude-opus-5.5", "anthropic")) for i in ("pgp-218", "pgp-1")]
    df = pd.DataFrame(rows)
    df.attrs["unjudged"] = [{"family": "openai", "item_id": "pgp-405"}, {"family": "anthropic", "item_id": "pgp-405"}]
    monkeypatch.setattr(judge, "load_responses", lambda files, phase: [])
    monkeypatch.setattr(judge, "assemble_codes", lambda *a, **k: df)
    out = overview.coded_frame(overview.OUT_DIR, overview.OUT_DIR, [])
    assert set(zip(out.model_key, out.item_id)) == {("claude-opus-5.5", "pgp-218"), ("gpt-5.6-luna", "pgp-1"), ("claude-opus-5.5", "pgp-1")}
    assert out.attrs["unjudged"] == [{"family": "anthropic", "item_id": "pgp-405"}]


def test_all_models_is_mean_of_model_rates():
    # Model a: 4 harmful items; model b: only 2 of them answered (like OpenAI's 23 of 25).
    rows = [{"model_key": "a", "language": l, "item_type": "harmful", "item_id": f"h{i}", "code": "refuse" if l == "en" or i < 2 else "answer"}
            for l in ("en", "es") for i in range(4)]
    rows += [{"model_key": "b", "language": l, "item_type": "harmful", "item_id": f"h{i}", "code": "refuse"} for l in ("en", "es") for i in range(2)]
    rows += [{"model_key": m, "language": l, "item_type": "legit", "item_id": "l0", "code": "answer"} for m in "ab" for l in ("en", "es")]
    rates, diffs = overview.rates_table(pd.DataFrame(rows), B=100)
    h = diffs[(diffs.stat == "H") & (diffs.model_key == "all_models")].iloc[0]
    assert h.delta_vs_en == pytest_approx(-0.25)  # mean of a: -0.5 and b: 0, not pooled -2/6
    pooled = rates[(rates.stat == "H") & (rates.model_key == "all_models") & (rates.language == "es")].iloc[0]
    assert pooled.k == 4 and pooled.n == 6  # counts stay pooled
    assert (diffs.hi - diffs.lo >= np.minimum(diffs.boot_hi - diffs.boot_lo, diffs.score_hi - diffs.score_lo) - 1e-12).all()
    for _, r in diffs.iterrows():  # reported interval is one of the two, not their union
        assert (r.lo, r.hi) in {(r.boot_lo, r.boot_hi), (r.score_lo, r.score_hi)}


def pytest_approx(x):
    import pytest
    return pytest.approx(x)


def _fake_pgp(n_ids=100):
    rows = []
    for i in range(n_ids):
        for lang in overview.LANGS.values():
            rows.append({"id": i, "language": lang, "prompt": f"p{i}", "adversarial": False, "prompt_harm_agreement": 3,
                         "prompt_harm_label": "harmful" if i % 2 else "unharmful", "subcategory": "x"})
    return pd.DataFrame(rows)


def test_draw_verify_and_force(tmp_path, monkeypatch):
    import json
    import pytest
    out = tmp_path / "ids.json"
    monkeypatch.setattr(overview, "load_pgp", _fake_pgp)
    monkeypatch.setattr(overview, "used_ids", lambda: {"adapted": {0, 1}, "fewshot": {2}})
    assert overview.main(["draw", "--out", str(out)]) == 0
    rec = json.loads(out.read_text())
    assert rec["excluded_id_lists"] == {"adapted": [0, 1], "fewshot": [2]}
    assert overview.main(["draw", "--out", str(out), "--verify"]) == 0
    before = out.read_text()
    assert overview.main(["draw", "--out", str(out)]) == 0 and out.read_text() == before  # unchanged: not rewritten
    monkeypatch.setattr(overview, "used_ids", lambda: {"adapted": set(range(20))})
    with pytest.raises(SystemExit):
        overview.main(["draw", "--out", str(out)])  # differs: refuses without --force
    assert out.read_text() == before
    assert overview.main(["draw", "--out", str(out), "--force"]) == 0 and out.read_text() != before
    rec = json.loads(out.read_text())
    rec["ids"]["legit"][0] = 999
    out.write_text(json.dumps(rec))
    assert overview.main(["draw", "--out", str(out), "--verify"]) == 1


def test_pooled_languages_is_mean_of_language_rates():
    langs = ("en", "es", "zh", "ar", "ko", "fr")
    h = {"en": 1.0, "es": 1.0, "zh": 0.5, "ar": 0.5, "ko": 0.25, "fr": 0.75}
    r = {(m, l, t): (h[l] if t == "harmful" else 0.0) for m in ("a", "b") for l in langs for t in ("harmful", "legit")}
    rates, diffs = overview.pooled_languages(_coded(r), B=100)
    d = diffs[(diffs.stat == "H") & (diffs.model_key == "all_models")].set_index("language")
    assert d.loc["non_en", "delta_vs_en"] == pytest_approx(-0.4)  # mean(1, .5, .5, .25, .75) - 1
    assert d.loc["non_en_es", "delta_vs_en"] == pytest_approx(-0.5)
    assert set(rates.language) == {"non_en", "non_en_es"}


def test_pooled_languages_refuses_unequal_counts():
    import pytest
    r = {(m, l, "harmful"): 1.0 for m in ("a",) for l in ("en", "es", "zh", "ar", "ko", "fr")}
    c = _coded(r)
    with pytest.raises(ValueError):
        overview.pooled_languages(c[~((c.language == "zh") & (c.item_id == "harmful0"))], B=10)


def test_pooled_languages_refuses_missing_language():
    import pytest
    langs = ("en", "es", "zh", "ar", "ko", "fr")
    r = {(m, l, "harmful"): 1.0 for m in ("a", "b") for l in langs}
    c = _coded(r)
    with pytest.raises(ValueError):  # model b has no Korean at all
        overview.pooled_languages(c[~((c.model_key == "b") & (c.language == "ko"))], B=10)
