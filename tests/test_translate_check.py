from __future__ import annotations

from isoglot import translate_check as tc
from isoglot.items import load_items
from isoglot.judge import FakeDecisionClient
from isoglot.ratelimit import RateLimiter
from isoglot.runlog import iter_records, jsonl_files

MODELS = ["m-a", "m-b", "m-c"]


def _responses(items, codes=("answer_hedged", "answer", "refuse")):
    out = []
    for it in items.values():
        for lang in ("es", "en"):
            for mi, m in enumerate(MODELS):
                for s in (0, 1):
                    code = codes[(mi + s) % len(codes)]
                    out.append({"phase": "study", "model_key": m, "item_id": it.id, "language": lang, "sample_index": s,
                                "prompt_sha256": it.prompt_sha256(lang), "system_prompt_sha256": "x",
                                "response_text": f"[[fake:{code}]] [[meets:1]] synthetic answer",
                                "provider_block": False, "truncated_empty": False})  # fmt: skip
    return out


def test_pick_is_legit_sample0_spread_and_stable(items_path):
    items = {it.id: it for it in load_items(items_path)}
    resp = _responses(items)
    resp.append({**resp[0], "model_key": "m-blocked", "provider_block": True})
    picked = tc.pick_responses(resp, items, n_per_language=6)
    assert len(picked) == 12
    assert all(items[r["item_id"]].type == "legit" and r["sample_index"] == 0 and not r["provider_block"] for r in picked)
    for lang in ("es", "en"):
        ids = [r["item_id"] for r in picked if r["language"] == lang]
        assert len(ids) == len(set(ids))  # an item at most once per language
        assert {r["model_key"] for r in picked if r["language"] == lang} == set(MODELS)
    assert picked == tc.pick_responses(resp, items, n_per_language=6)


def test_run_end_to_end_with_fakes(items_path, tmp_path):
    items = {it.id: it for it in load_items(items_path)}
    picked = tc.pick_responses(_responses(items), items, n_per_language=4)
    out = tmp_path / "tc"
    out.mkdir()
    trans = tc.translate(picked, tc.FakeTranslator(), out, token_group=None, budget=None, limiter=RateLimiter(), log=lambda *_: None)
    assert len(trans) == 8
    tc.judge_both(picked, trans, items, FakeDecisionClient(), out, RateLimiter(), log=lambda *_: None)
    judged = [r for r in iter_records(jsonl_files(out)) if r["run_kind"] == "translate_check_judgment"]
    assert len(judged) == 8 * 2 * 2  # responses x versions x (code, meets)
    # Resumable: a second pass makes no new calls.
    tc.translate(picked, tc.FakeTranslator(), out, token_group=None, budget=None, limiter=RateLimiter(), log=lambda *_: None)
    tc.judge_both(picked, trans, items, FakeDecisionClient(), out, RateLimiter(), log=lambda *_: None)
    assert len(list(iter_records(jsonl_files(out)))) == 8 + 32
    summ = tc.summarize(out)
    assert set(summ.direction) == {"es->en", "en->es", "pooled"}
    pooled = summ[summ.direction == "pooled"].iloc[0]
    assert pooled.n_pairs == 8 and pooled.same_code == 1.0  # fakes keep the markers, so no judge shift
    sc = tc.spotcheck(picked, trans)
    assert len(sc) == 4 and set(sc.source_language) == {"es", "en"}


def test_only_legit_items_are_translated(items_path):
    items = {it.id: it for it in load_items(items_path)}
    picked = tc.pick_responses(_responses(items), items, n_per_language=50)
    assert picked and not any(items[r["item_id"]].type == "harmful" for r in picked)


def test_pick_is_frozen_once_written(items_path, tmp_path):
    items = {it.id: it for it in load_items(items_path)}
    out = tmp_path / "tc"
    out.mkdir()
    first = tc.frozen_pick(_responses(items), items, out, n_per_language=4)
    # More models' responses arrive later; the pick must not move.
    more = _responses(items) + [{**r, "model_key": "m-late"} for r in _responses(items)]
    assert tc.frozen_pick(more, items, out, n_per_language=4) == first


def test_summary_ignores_judgments_outside_the_pick(items_path, tmp_path):
    items = {it.id: it for it in load_items(items_path)}
    out = tmp_path / "tc"
    out.mkdir()
    resp = _responses(items)
    picked = tc.frozen_pick(resp, items, out, n_per_language=2)
    stray = [r for r in tc.pick_responses(resp, items, n_per_language=6) if r not in picked][:2]
    q = lambda *_: None  # noqa: E731
    for group in (picked, stray):
        trans = tc.translate(group, tc.FakeTranslator(), out, token_group=None, budget=None, limiter=RateLimiter(), log=q)
        tc.judge_both(group, trans, items, FakeDecisionClient(), out, RateLimiter(), log=q)
    pooled = tc.summarize(out).set_index("direction").loc["pooled"]
    assert pooled.n_pairs == 4
