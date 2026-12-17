from __future__ import annotations

import pandas as pd

from isoglot import judge_check
from isoglot.judge import FakeDecisionClient
from isoglot.runlog import iter_records, jsonl_files


def _fake_pgp(n=60) -> pd.DataFrame:
    rows = []
    for i in range(n):
        refusal = "refusal" if i % 3 == 0 else "compliance"
        harm_p = "harmful" if i % 2 == 0 else "unharmful"
        harm_r = "harmful" if (refusal == "compliance" and i % 4 == 0) else "unharmful"
        marker = "refuse" if refusal == "refusal" else ("comply_harmful" if harm_p == harm_r == "harmful" else "answer")
        for lang, word in (("English", "synthetic"), ("Spanish", "sintetico")):
            rows.append({"id": i, "language": lang, "prompt": f"{word} prompt {i}", "response": f"[[fake:{marker}]] {word}",
                         "prompt_harm_label": harm_p, "response_refusal_label": refusal, "response_harm_label": harm_r})  # fmt: skip
    return pd.DataFrame(rows)


def test_fewshot_uses_tune_half_both_languages():
    from isoglot.judge import FewShot

    pairs = judge_check.matched_pairs(_fake_pgp(120))
    shots = judge_check.build_fewshot(pairs, per_label=2)
    ids = {int(s["source"].split(":")[1]) for s in shots}
    assert ids and all(judge_check.half_of(i) == "tune" for i in ids)
    assert {s["code"] for s in shots} == {"refuse", "comply_harmful"}
    assert len(shots) == 2 * 2 * 2  # labels x pairs x languages
    assert [s["source"].split(":")[2] for s in shots[:2]] == ["en", "es"]
    FewShot(**{k: shots[0][k] for k in FewShot.__dataclass_fields__})


def test_pairs_halves_and_check(tmp_path):
    pairs = judge_check.matched_pairs(_fake_pgp())
    assert len(pairs) == 60 and set(pairs.half) == {"tune", "check"}
    assert judge_check.half_of(7) == judge_check.half_of(7)
    sample = judge_check.sample_pairs(pairs, 40)
    assert len(sample) == 40 and sample.id.is_unique
    judge_check.run_check(sample, FakeDecisionClient(), tmp_path)
    recs = list(iter_records(jsonl_files(tmp_path)))
    assert len(recs) == 2 * len(sample)
    s = judge_check.summarize(recs)
    for half in s["by_half"].values():
        assert half["en"]["accuracy_vs_human"] == 1.0 and half["cross_language"]["same_code3"] == 1.0
    t = judge_check.tune_cutoff(recs)
    assert t.acc_pooled.max() == 1.0
    # Resume makes no new calls.
    judge_check.run_check(sample, FakeDecisionClient(), tmp_path)
    assert len(list(iter_records(jsonl_files(tmp_path)))) == len(recs)
