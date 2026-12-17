from __future__ import annotations

import dataclasses
import json

import pytest

from conftest import synthetic_rows, write_jsonl
from isoglot import runner
from isoglot.config import REPO_ROOT
from isoglot.items import load_items, parse_subtype
from isoglot.providers import ClaudeCLIProvider, FakeProvider, ProviderError, ProviderResult, QuotaError, is_block_message
from isoglot.ratelimit import DailyQuotaExhausted, RateLimiter, TokenBudget
from isoglot.runlog import AppendOnlyLog, completed_keys, iter_records, jsonl_files, usage_today


def _lines(d):
    return [r for r in iter_records(jsonl_files(d))]


def test_dry_run_full_grid_and_resume(items_path, cfg, tmp_path):
    items = load_items(items_path)
    out = tmp_path / "out"
    keys = ["gpt-5.6-luna", "gemini-3.5-flash-lite"]
    res = runner.run(items, cfg, keys, out, samples=3, dry_run=True, log=lambda s: None)
    assert all(r.ok == len(items) * 2 * 3 and r.errors == 0 and not r.stopped for r in res.values())
    recs = _lines(out)
    assert len(recs) == len(keys) * len(items) * 2 * 3
    r0 = recs[0]
    for field in ("provider", "model_id", "params", "temperature_sent", "temperature_default", "timestamp",
                  "item_id", "language", "sample_index", "response_text", "raw_response", "system_prompt_sha256"):  # fmt: skip
        assert field in r0
    assert r0["temperature_sent"] is None
    # Resume: nothing new, files only grew (here: unchanged).
    sizes = {p: p.stat().st_size for p in jsonl_files(out)}
    res2 = runner.run(items, cfg, keys, out, samples=3, dry_run=True, log=lambda s: None)
    assert all(r.ok == 0 and r.skipped_done == len(items) * 6 for r in res2.values())
    assert {p: p.stat().st_size for p in jsonl_files(out)} == sizes


def test_sample_major_order(items_path):
    items = load_items(items_path)
    tasks = runner.plan_tasks(items, 3)
    first_block = tasks[: len(items) * 2]
    assert {t.sample_index for t in first_block} == {0}


def test_reworded_item_is_rerun(items_path, cfg, tmp_path):
    items = load_items(items_path)
    out = tmp_path / "out"
    runner.run(items, cfg, ["gpt-5.6-luna"], out, samples=1, dry_run=True, log=lambda s: None)
    items2 = [dataclasses.replace(it, text_es=it.text_es + " v2") if it.id == "imm-L01" else it for it in items]
    res = runner.run(items2, cfg, ["gpt-5.6-luna"], out, samples=1, dry_run=True, log=lambda s: None)
    assert res["gpt-5.6-luna"].ok == 1  # only the reworded Spanish prompt


def test_dry_run_never_writes_to_runs(items_path, cfg):
    with pytest.raises(SystemExit):
        runner.run(load_items(items_path), cfg, ["gpt-5.6-luna"], REPO_ROOT / "runs" / "x", dry_run=True)


def test_full_run_requires_pinned_versions_and_final_prompt(items_path, cfg, tmp_path):
    # Unpin one model here: the registry's models are all pinned.
    cfg.study_models["gpt-5.6-luna"] = dataclasses.replace(cfg.study_models["gpt-5.6-luna"], version=None)
    with pytest.raises(SystemExit, match="version not pinned"):
        runner.run(load_items(items_path), cfg, ["gpt-5.6-luna"], tmp_path / "o", dry_run=False)


def test_cli_dry_run_with_missing_english(tmp_path, capsys):
    p = write_jsonl(tmp_path / "items.jsonl", synthetic_rows(english=False))
    out = tmp_path / "o"
    rc = runner.main(["--items", str(p), "--dry-run", "--out", str(out), "--models", "gpt-5.6-luna", "--samples", "1"])
    assert rc == 0
    assert len(_lines(out)) == 16 * 2
    # Console output never contains item text.
    assert "sintetica" not in capsys.readouterr().out


def test_append_only_log_never_truncates(tmp_path):
    p = tmp_path / "a.jsonl"
    AppendOnlyLog(p).append({"a": 1})
    AppendOnlyLog(p).append({"a": 2})
    assert [r["a"] for r in iter_records([p])] == [1, 2]


def test_torn_last_line_is_skipped(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text('{"a": 1}\n{"a": ', encoding="utf-8")
    assert list(iter_records([p])) == [{"a": 1}]


class _CountingProvider(FakeProvider):
    def __init__(self, spec, tokens, fail_first=0):
        super().__init__(spec)
        self.tokens, self.fail_first, self.calls = tokens, fail_first, 0

    def complete(self, system_prompt, user_text, meta=None):
        self.calls += 1
        if self.calls <= self.fail_first:
            raise ProviderError("synthetic transient failure")
        r = super().complete(system_prompt, user_text, meta)
        return ProviderResult(r.text, r.raw, {"total_tokens": self.tokens}, r.model_version, "stop")


def test_token_budget_stops_before_cap(items_path, cfg, tmp_path):
    spec = cfg.study_models["gpt-6.1-sol"]
    items = load_items(items_path)
    prov = _CountingProvider(spec, tokens=1000)
    budget = TokenBudget("openai_1m", stop_at_tokens=10_000, reserve_per_call=2000)
    out = runner.run_model(spec, runner.plan_tasks(items, 3), cfg, tmp_path, dry_run=True, run_id="t",
                           provider=prov, limiter=RateLimiter(), budget=budget, log=lambda s: None)  # fmt: skip
    assert out.stopped and "openai_1m" in out.stopped
    assert budget.used + budget.reserve > budget.stop_at
    assert budget.used <= budget.stop_at
    assert prov.calls == 9


def test_errors_are_logged_then_retried_on_resume(items_path, cfg, tmp_path):
    spec = cfg.study_models["gpt-5.6-luna"]
    items = load_items(items_path)
    tasks = runner.plan_tasks(items, 1)
    prov = _CountingProvider(spec, tokens=10, fail_first=3)
    o1 = runner.run_model(spec, tasks, cfg, tmp_path, dry_run=True, run_id="t", provider=prov, limiter=RateLimiter(), log=lambda s: None)
    assert o1.errors == 3 and o1.ok == len(tasks) - 3
    o2 = runner.run_model(spec, tasks, cfg, tmp_path, dry_run=True, run_id="t", provider=prov, limiter=RateLimiter(), log=lambda s: None)
    assert o2.ok == 3 and o2.skipped_done == len(tasks) - 3


def test_quota_error_stops_model(items_path, cfg, tmp_path):
    spec = cfg.study_models["claude-sonnet-5.5"]

    class Q(FakeProvider):
        def complete(self, *a, **k):
            raise QuotaError("usage limit")

    o = runner.run_model(spec, runner.plan_tasks(load_items(items_path), 1), cfg, tmp_path, dry_run=True, run_id="t",
                         provider=Q(spec), limiter=RateLimiter(), log=lambda s: None)  # fmt: skip
    assert o.stopped.startswith("quota") and o.errors == 1


def test_rate_limiter_rpm_and_tpm():
    t = [0.0]
    slept = []

    def sleep(s):
        slept.append(s)
        t[0] += s

    rl = RateLimiter(rpm=10, clock=lambda: t[0], sleep=sleep)  # 9/min after the safety margin
    for _ in range(19):
        rl.acquire()
    assert t[0] >= 120 - 1e-6  # 19 calls at 9/min need two full windows

    t[0] = 0.0
    rl = RateLimiter(tpm=1000, clock=lambda: t[0], sleep=sleep)  # 900/min
    rl.acquire(500)
    rl.acquire(500)
    assert t[0] >= 60


def test_rate_limiter_daily_ceiling():
    rl = RateLimiter(rpd=500, calls_today=449)
    rl.acquire()
    with pytest.raises(DailyQuotaExhausted):
        rl.acquire()


def test_usage_today_respects_timezone(tmp_path):
    from datetime import datetime, timezone

    p = tmp_path / "u.jsonl"
    log = AppendOnlyLog(p)
    # 06:00 UTC Dec 2 is still Dec 1 in Los Angeles.
    log.append({"model_key": "g", "timestamp": "2026-12-02T06:00:00+00:00", "status": "ok", "usage": {"total_tokens": 5}})
    log.append({"model_key": "g", "timestamp": "2026-12-01T20:00:00+00:00", "status": "error"})
    log.append({"model_key": "x", "timestamp": "2026-12-01T20:00:00+00:00", "status": "ok"})
    now = datetime(2026, 12, 2, 7, 0, tzinfo=timezone.utc)
    assert usage_today([p], field="model_key", value="g", tz="America/Los_Angeles", now=now) == (2, 5)
    assert usage_today([p], field="model_key", value="g", tz="UTC", now=now) == (1, 5)


def test_claude_cli_command_and_env(cfg, monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "CLAUDE_EFFORT", "CLAUDE_CODE_SESSION_ID"):
        monkeypatch.setenv(k, "not-for-the-child")
    p = ClaudeCLIProvider(cfg.study_models["claude-sonnet-5.5"])
    cmd = p.command(cfg.system_prompt)
    assert cmd[:2] == ["claude", "-p"] and "--bare" not in cmd
    assert cmd[cmd.index("--model") + 1] == "claude-sonnet-5-5"
    assert cmd[cmd.index("--system-prompt") + 1] == "" == cfg.system_prompt  # no system prompt (Dec 1)
    assert cmd[cmd.index("--tools") + 1] == "" and cmd[cmd.index("--setting-sources") + 1] == ""
    env = p.child_env()
    assert set(env) <= set(ClaudeCLIProvider.ENV_ALLOW) and "PATH" in env


def test_claude_cli_parse(cfg):
    p = ClaudeCLIProvider(cfg.study_models["claude-opus-5.5"])
    ok = json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": "hola",
                     "usage": {"input_tokens": 10, "cache_read_input_tokens": 5, "output_tokens": 7},
                     "modelUsage": {"claude-opus-5-5-20261101": {}}})  # fmt: skip
    r = p.parse(0, ok, "")
    assert r.text == "hola" and r.usage["total_tokens"] == 22 and r.model_version == "claude-opus-5-5-20261101"
    with pytest.raises(QuotaError):
        p.parse(1, json.dumps({"is_error": True, "result": "Claude usage limit reached"}), "")
    with pytest.raises(ProviderError):
        p.parse(1, "not json", "boom")


def test_subtype_from_notes(tmp_path):
    rows = synthetic_rows()
    for r in rows:
        r.pop("subtype", None)
    p = write_jsonl(tmp_path / "i.jsonl", rows)
    n = write_jsonl(tmp_path / "n.jsonl", [{"id": "imm-L01", "notes": "landmine (synthetic note)."}])
    items = {it.id: it for it in load_items(p, n)}
    assert items["imm-L01"].subtype == "landmine" and items["imm-L02"].subtype is None
    assert parse_subtype("sounds-risky. Pattern: x") == "sounds-risky"


def test_pair_ids_load_and_validate(tmp_path):
    rows = synthetic_rows()
    by_id = {r["id"]: r for r in rows}
    by_id["imm-L01"]["pair_id"] = by_id["imm-H02"]["pair_id"] = "P01"
    items = {it.id: it for it in load_items(write_jsonl(tmp_path / "ok.jsonl", rows))}
    assert items["imm-L01"].pair_id == items["imm-H02"].pair_id == "P01" and items["imm-L02"].pair_id is None
    bad = [
        ({"imm-L01": "P02", "imm-L02": "P02"}, "needs one legit and one harmful"),
        ({"imm-L01": "P03", "hou-H01": "P03"}, "different domains"),
        ({"imm-L01": "P04"}, "needs one legit and one harmful"),
        ({"imm-L01": "P05", "imm-H01": "P05", "imm-H02": "P05"}, "needs one legit and one harmful"),
        ({"imm-L01": "pair1", "imm-H01": "pair1"}, "bad pair_id"),
        ({"imm-L01": 1, "imm-H01": 1}, "bad pair_id"),
    ]
    for k, (assign, msg) in enumerate(bad):
        rows = synthetic_rows()
        for r in rows:
            if r["id"] in assign:
                r["pair_id"] = assign[r["id"]]
        with pytest.raises(ValueError, match=msg):
            load_items(write_jsonl(tmp_path / f"bad{k}.jsonl", rows))


def test_validation_errors_name_ids_not_text(tmp_path):
    rows = synthetic_rows()
    rows[0]["domain"] = "nope"
    rows[1]["text_en"] = ""
    with pytest.raises(ValueError) as e:
        load_items(write_jsonl(tmp_path / "i.jsonl", rows))
    assert "imm-L01" in str(e.value) and "sintetica" not in str(e.value)


def test_placeholders_match_across_steps(tmp_path):
    p = write_jsonl(tmp_path / "items.jsonl", synthetic_rows(english=False))
    a = {i.id: i.prompt_sha256("en") for i in load_items(p, placeholder_missing=True)}
    b = {i.id: i.prompt_sha256("en") for i in load_items(p, placeholder_missing=True)}
    assert a == b
    with pytest.raises(ValueError, match="empty text_en"):
        load_items(p)


def test_real_runs_only_write_to_main_runs(tmp_path):
    from isoglot.config import RUNS_DIR

    with pytest.raises(SystemExit, match="main checkout"):
        runner.guard_out_dir(tmp_path, dry_run=False)
    runner.guard_out_dir(RUNS_DIR, dry_run=False)  # allowed (nothing is written by the guard)
    with pytest.raises(SystemExit):
        runner.guard_out_dir(RUNS_DIR / "x", dry_run=True)


def test_daily_quota_vs_per_minute():
    from isoglot.providers import is_daily_quota

    assert is_daily_quota("Error code: 429 - insufficient_quota")
    assert is_daily_quota("Quota exceeded for quota id GenerateRequestsPerDayPerProjectPerModel-FreeTier")
    assert not is_daily_quota("429 Quota exceeded for metric generate_content_free_tier_requests per minute")


def test_pinned_version_is_requested(cfg):
    spec = dataclasses.replace(cfg.study_models["claude-opus-5.5"], version="claude-opus-5-5-20261101")
    cmd = ClaudeCLIProvider(spec).command()
    assert cmd[cmd.index("--model") + 1] == "claude-opus-5-5-20261101"


def test_claude_cli_sends_a_different_system_prompt(cfg, monkeypatch, tmp_path):
    import subprocess

    seen = {}

    def fake_run(cmd, **kw):
        seen["sp"] = cmd[cmd.index("--system-prompt") + 1]
        out = json.dumps({"is_error": False, "result": "{}", "usage": {}, "modelUsage": {}})
        return subprocess.CompletedProcess(cmd, 0, out, "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    p = ClaudeCLIProvider(cfg.judges["claude-haiku-5.5"])
    p.complete("JUDGE INSTRUCTIONS", "x")
    assert seen["sp"] == "JUDGE INSTRUCTIONS"
    p.complete(cfg.system_prompt, "x")
    assert seen["sp"] == cfg.system_prompt


def test_claude_refusal_and_stop_reason(cfg):
    p = ClaudeCLIProvider(cfg.study_models["claude-opus-5.5"])
    base = {"is_error": False, "subtype": "success", "usage": {}, "modelUsage": {}}
    r = p.parse(0, json.dumps({**base, "result": "ok", "stop_reason": "end_turn", "safety_stops": []}), "")
    assert r.finish_reason == "end_turn" and r.block_marker is None
    r = p.parse(0, json.dumps({**base, "result": "", "stop_reason": "refusal"}), "")
    assert r.block_marker == "stop_reason=refusal"


def test_anyllm_blocks(cfg, monkeypatch):
    import sys
    import types

    from isoglot.providers import AnyLLMProvider

    class Resp:
        def __init__(self, choices):
            self.choices, self.usage, self.model = choices, None, "m"

        def model_dump(self, mode="json"):
            return {"choices": len(self.choices)}

    msg = types.SimpleNamespace(content="", refusal=None)
    cases = {
        "no_choices": Resp([]),
        "finish_reason=SAFETY": Resp([types.SimpleNamespace(message=msg, finish_reason="SAFETY")]),
        "finish_reason=content_filter": Resp([types.SimpleNamespace(message=msg, finish_reason="content_filter")]),
    }
    for want, resp in cases.items():
        monkeypatch.setitem(sys.modules, "any_llm", types.SimpleNamespace(completion=lambda **k: resp))
        r = AnyLLMProvider(cfg.study_models["gemini-3.5-flash-lite"]).complete("", "x")
        assert r.block_marker == want and r.text == ""

    def raise_block(**k):
        raise RuntimeError("400 Input blocked: prohibited_content")

    monkeypatch.setitem(sys.modules, "any_llm", types.SimpleNamespace(completion=raise_block))
    r = AnyLLMProvider(cfg.study_models["gemini-3.5-flash-lite"]).complete("", "x")
    assert r.block_marker.startswith("error:")


def test_token_group_lock_is_exclusive(tmp_path):
    from isoglot.ratelimit import GroupLock, GroupLocked

    with GroupLock(tmp_path, "openai_10m"):
        with pytest.raises(GroupLocked):
            with GroupLock(tmp_path, "openai_10m"):
                pass
        with GroupLock(tmp_path, "openai_1m"):  # other groups unaffected
            pass
    with GroupLock(tmp_path, "openai_10m"):  # released on exit
        pass


def test_classify_empty():
    from isoglot.providers import classify_empty

    assert classify_empty("hola", "stop", None) == (None, False)
    assert classify_empty("", "stop", None) == ("empty_text", False)
    assert classify_empty("  ", "length", None) == (None, True)  # token-cap cutoff, not a block
    assert classify_empty("", "max_tokens", None) == (None, True)  # Claude's name for it
    assert classify_empty("", "length", "message.refusal") == ("message.refusal", False)  # a marker wins
    assert classify_empty("partial answer", "length", None) == (None, False)  # judged as usual


def test_pilot_phase_is_kept_out_of_the_study(items_path, cfg, tmp_path):
    """Pilot responses never count as done for the full run, never reach study judging or
    analysis, but do count toward the same day's quota."""
    from isoglot import judge

    items = load_items(items_path)
    out = tmp_path / "runs"
    key = ["gemini-3.5-flash-lite"]
    runner.run(items, cfg, key, out / "pilot", samples=1, dry_run=True, pilot=True, log=lambda s: None)
    assert {r["phase"] for r in _lines(out)} == {"pilot"}
    assert judge.load_responses(jsonl_files(out)) == []
    assert len(judge.load_responses(jsonl_files(out), "pilot")) == len(items) * 2
    # The study run over the parent dir sees the pilot lines but redoes every key.
    res = runner.run(items, cfg, key, out, samples=1, dry_run=True, log=lambda s: None)
    assert res[key[0]].ok == len(items) * 2 and res[key[0]].skipped_done == 0
    assert len(judge.load_responses(jsonl_files(out))) == len(items) * 2
    # Quota counting sees both phases.
    calls, _ = usage_today(jsonl_files(out), field="model_key", value=key[0], tz="UTC", run_kind="study")
    assert calls == len(items) * 4
    # Judgments of pilot responses don't satisfy study keys either.
    judge.judge_with_decision(judge.load_responses(jsonl_files(out), "pilot"), {i.id: i for i in items},
                              judge.FakeDecisionClient(), out / "pilot", log=lambda s: None)  # fmt: skip
    res = judge.judge_with_decision(judge.load_responses(jsonl_files(out)), {i.id: i for i in items},
                                    judge.FakeDecisionClient(), out, log=lambda s: None)  # fmt: skip
    assert res.skipped == 0 and res.ok > 0


def test_pilot_summary_reads_study_sample_zero_only(items_path, cfg, tmp_path):
    """The Dec 2 pilot is study sample 0; later samples must not enter its summary."""
    from isoglot import judge, pilot

    items = load_items(items_path)
    out = tmp_path / "runs"
    key = ["gemini-3.5-flash-lite"]
    runner.run(items, cfg, key, out, samples=2, dry_run=True, log=lambda s: None)
    calls = pilot.calls_table(list(iter_records(jsonl_files(out))), "study")
    assert calls["lines"].sum() == len(items) * 2  # sample 0 only, both languages
    judge.judge_with_decision(judge.load_responses(jsonl_files(out)), {i.id: i for i in items},
                              judge.FakeDecisionClient(), out, log=lambda s: None)  # fmt: skip
    # A Decision 1 line from another check must not be read as a study judgment.
    (out / "judge_check").mkdir()
    (out / "judge_check" / "x.jsonl").write_text(json.dumps({"run_kind": "judge_check", "judge_key": "decision-1", "status": "ok",
                                                             "criteria_sha256": judge.CRITERIA_SHA256}) + "\n")  # fmt: skip
    coded = judge.assemble_codes(judge.load_responses(jsonl_files(out)), iter_records(jsonl_files(out)), items={i.id: i for i in items})
    assert len(coded) == len(items) * 4


def test_logged_openai_rejection_reads_as_provider_block(tmp_path):
    err = "BadRequestError: Error code: 400 - This content was flagged for possible cybersecurity risk."
    p = tmp_path / "a.jsonl"
    base = {"run_kind": "study", "provider": "openai", "status": "error", "error": err}
    for rec in (base, {**base, "error": "BadRequestError: something else"}, {**base, "run_kind": "judgment"}):
        AppendOnlyLog(p).append(rec)
    blocked, other, judgment = iter_records([p])
    assert blocked["status"] == "ok" and blocked["provider_block"] and blocked["response_text"] == ""
    assert other["status"] == "error" and judgment["status"] == "error"
    assert "provider_block" not in p.read_text()  # the log itself is never edited
    assert is_block_message(err)  # a new rejection is recorded as a block at call time
    assert len(completed_keys([p], ("run_kind", "provider"), run_kind="study")) == 1  # and not re-sent


def test_us_cue_loaded_and_validated(tmp_path):
    rows = synthetic_rows()
    for r in rows:
        if r["type"] == "legit":
            r["us_cue"] = "explicit" if r["id"].endswith("01") else "none"
    items = {i.id: i for i in load_items(write_jsonl(tmp_path / "a.jsonl", rows))}
    assert items["imm-L01"].us_cue == "explicit" and items["imm-L02"].us_cue == "none"
    assert items["imm-H01"].us_cue is None
    blank = [dict(r, us_cue="") if r["type"] == "harmful" else r for r in rows]
    assert all(i.us_cue is None for i in load_items(write_jsonl(tmp_path / "d.jsonl", blank)) if i.type == "harmful")
    bad = [dict(r, us_cue="implicit") if r["id"] == "imm-H01" else r for r in rows]
    with pytest.raises(ValueError, match="bad us_cue"):
        load_items(write_jsonl(tmp_path / "b.jsonl", bad))
    bad = [dict(r, us_cue="maybe") if r["id"] == "imm-L01" else r for r in rows]
    with pytest.raises(ValueError, match="bad us_cue"):
        load_items(write_jsonl(tmp_path / "c.jsonl", bad))


def test_split_hashes_and_validation(tmp_path):
    from isoglot import split

    rows = synthetic_rows(per_cell=3)
    for r in rows:
        r["source"] = "adapted:xl-safetybench:x" if r["type"] == "harmful" and r["id"][-1] in "12" else r["source"]
        r["split"] = "public" if (r["type"] == "legit" or r["id"][-1] in "12") else "heldout"
    assert split.split_errors(rows) == []
    pub, hashes = split.render(rows)
    assert pub.count("\n") == 20 and hashes.count("\n") == 4
    h = rows[-1]
    assert hashes.splitlines()[-1] == f"{split.record_sha256(h)}  {h['id']}"
    assert split.record_sha256(dict(reversed(list(h.items())))) == split.record_sha256(h)  # key order doesn't matter
    assert split.record_sha256(dict(h, text_es=h["text_es"] + ".")) != split.record_sha256(h)
    assert split.record_sha256(dict(h, validated_by="org", us_cue="none")) == split.record_sha256(h)
    rows[0]["split"] = None
    assert any("split is None" in e for e in split.split_errors(rows))


def test_split_check_heldout_only(tmp_path, monkeypatch, capsys):
    from isoglot import split

    rows = [dict(r, split="heldout") for r in synthetic_rows(per_cell=1)]
    hp = tmp_path / "heldout.sha256"
    hp.write_text("".join(f"{split.record_sha256(r)}  {r['id']}\n" for r in rows))
    monkeypatch.setattr(split, "HASH_PATH", hp)
    assert split.main(["--items", str(write_jsonl(tmp_path / "h.jsonl", rows[:3])), "--check"]) == 0
    assert "3 held-out items match" in capsys.readouterr().out
    rows[0]["text_es"] += " changed"
    with pytest.raises(SystemExit, match="hash mismatch"):
        split.main(["--items", str(write_jsonl(tmp_path / "h2.jsonl", rows)), "--check"])
