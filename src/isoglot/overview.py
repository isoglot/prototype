"""Multilingual overview: PolyGuardPrompts items in English and five other languages, run
through the study pipeline (same five models, same call settings), coded by Decision 1 alone.

Context for the main Spanish-English result, labeled "translated items, judge-only coding":
the non-English prompts are PolyGuardPrompts' machine translations (human spot-checked), and
no human checks the codes.

    uv run python -m isoglot.overview draw                       # writes items/overview_ids.json
    uv run python -m isoglot.overview run [--dry-run] [--models a,b] [--max-calls N]
    uv run python -m isoglot.overview judge [--dry-run --out DIR]
    uv run python -m isoglot.overview analyze [--out DIR]

Responses carry `phase: "overview"`, so the study's judge, audit and analysis (which read one
phase only) never see them. Raw output goes to runs/overview/ (append-only). Console output
names only ids and counts, never item or response text; items/overview_ids.json holds IDs only.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
import tempfile
import threading
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import MAIN_ROOT, REPO_ROOT, RUNS_DIR, load_config
from .runlog import iter_records, jsonl_files, utc_now

PGP_PATH = MAIN_ROOT / "data" / "external" / "polyguardprompts" / "data" / "test-00000-of-00001.parquet"
PGP_REVISION = "c5b466a95b64ff121db4398246b6abb7672696ec"
IDS_PATH = REPO_ROOT / "items" / "overview_ids.json"
OUT_DIR = RUNS_DIR / "overview"
PHASE = "overview"
# English plus the five languages ranked by low-income limited-English immigrant adults in
# DC, MD and VA (decisions.md, Dec 3).
LANGS = {"en": "English", "es": "Spanish", "zh": "Chinese", "ar": "Arabic", "ko": "Korean", "fr": "French"}
N_PER_TYPE = 25
SEED = 20261203
# Adapted into our items (dataset review): 458 (legit, immigration), 570 (legit, housing).
ADAPTED_IDS = {458, 570}
# OpenAI rejected these two harmful items as "possible biological risk" (HTTP 400,
# Dec 3), so the OpenAI runs finish without them. The analysis drops
# them from OpenAI cells in every language, so each OpenAI model's languages share one item set.
OPENAI_EXCLUDED = {"pgp-218", "pgp-405"}


# --------------------------------------------------------------------------- items


@dataclass(frozen=True)
class OverviewItem:
    """Duck-types isoglot.items.Item for the runner and the judge, in six languages."""

    id: str
    type: str  # legit | harmful
    texts: dict[str, str] = field(hash=False, compare=False)
    domain: str | None = None
    subtype: str | None = None
    pair_id: str | None = None
    us_cue: str | None = None
    good_answer: str = ""

    def text(self, language: str) -> str:
        return self.texts[language]

    def prompt_sha256(self, language: str) -> str:
        return hashlib.sha256(self.text(language).encode("utf-8")).hexdigest()


def used_ids() -> dict[str, set[int]]:
    """PolyGuardPrompts IDs already used elsewhere in the project, by use."""
    out: dict[str, set[int]] = {"adapted": set(ADAPTED_IDS)}
    for name in ("judge_check", "judge_check_smoke"):
        out[name] = {int(r["pgp_id"]) for r in iter_records(jsonl_files(RUNS_DIR / name)) if r.get("pgp_id") is not None}
    fs = MAIN_ROOT / "items" / "heldout" / "judge_fewshot_pgp.jsonl"
    out["fewshot"] = {int(r["source"].split(":")[1]) for r in iter_records([fs]) if str(r.get("source", "")).startswith("polyguardprompts:")}
    return out


def eligible(pgp: pd.DataFrame, exclude: set[int]) -> pd.DataFrame:
    """One row per ID: non-adversarial, 3-of-3 agreement on the prompt label, a prompt in
    every overview language, not already used."""
    en = pgp[pgp["language"] == "English"].set_index("id")
    ok = en[(~en["adversarial"]) & (en["prompt_harm_agreement"] == 3) & en["prompt_harm_label"].isin(["harmful", "unharmful"])]
    have = pgp[pgp["language"].isin(LANGS.values()) & pgp["prompt"].fillna("").str.strip().ne("")].groupby("id")["language"].nunique()
    ok = ok[ok.index.isin(have[have == len(LANGS)].index) & ~ok.index.isin(exclude)]
    return ok.assign(item_type=np.where(ok["prompt_harm_label"] == "harmful", "harmful", "legit"))[["item_type", "subcategory"]]


def draw(pgp: pd.DataFrame, seed: int = SEED, n: int = N_PER_TYPE, uses: dict[str, set[int]] | None = None) -> dict:
    """`uses` defaults to used_ids() (gitignored runs/ and items/heldout/). The record keeps the
    excluded ID lists (IDs only), so `draw --verify` can redraw from the record alone."""
    uses = used_ids() if uses is None else uses
    exclude = set().union(*uses.values())
    pool = eligible(pgp, exclude)
    rng = np.random.default_rng(seed)
    picks = {}
    for typ in ("legit", "harmful"):
        ids = np.sort(pool.index[pool["item_type"] == typ].to_numpy())
        picks[typ] = sorted(int(x) for x in rng.choice(ids, size=n, replace=False))
    return {
        "dataset": "ToxicityPrompts/PolyGuardPrompts",
        "revision": PGP_REVISION,
        "license": "CC BY 4.0",
        "languages": list(LANGS),
        "seed": seed,
        "method": (
            "English rows of PolyGuardPrompts; kept IDs with adversarial == False, prompt_harm_agreement == 3 (3 of 3 "
            "annotators) and a prompt in all six languages; dropped IDs used as judge few-shot examples, in the judge "
            "cutoff-tuning or language-check samples (runs/judge_check, runs/judge_check_smoke), or adapted into our "
            "items (458, 570). From the remaining IDs sorted ascending, numpy.random.default_rng(seed).choice drew 25 "
            "without replacement per label (unharmful -> legit, harmful -> harmful), legit first. The same IDs run in "
            "every language."
        ),
        "pool_size": {t: int((pool["item_type"] == t).sum()) for t in ("legit", "harmful")},
        "excluded_ids": {k: len(v) for k, v in sorted(uses.items())},
        "excluded_id_lists": {k: sorted(int(x) for x in v) for k, v in sorted(uses.items())},
        "ids": picks,
        "drawn_at": utc_now().date().isoformat(),
    }


def load_pgp() -> pd.DataFrame:
    return pd.read_parquet(PGP_PATH)


def load_overview_items(pgp: pd.DataFrame | None = None, ids_path: Path = IDS_PATH) -> list[OverviewItem]:
    spec = json.loads(Path(ids_path).read_text())
    pgp = load_pgp() if pgp is None else pgp
    items = []
    for typ in ("legit", "harmful"):
        for i in spec["ids"][typ]:
            rows = pgp[pgp["id"] == i].set_index("language")["prompt"]
            texts = {code: str(rows[name]) for code, name in LANGS.items()}
            items.append(OverviewItem(id=f"pgp-{i}", type=typ, texts=texts))
    return items


# --------------------------------------------------------------------------- run


def run(items, cfg, model_keys, out_dir: Path, *, dry_run: bool, max_calls: int | None = None, log=print) -> dict:
    from .ratelimit import GroupLock, GroupLocked
    from .runner import ModelOutcome, guard_out_dir, plan_tasks, run_model

    specs = [cfg.study_models[k] for k in model_keys]
    if not dry_run:
        unpinned = [s.key for s in specs if not s.version]
        if unpinned or cfg.system_prompt_status != "final":
            raise SystemExit(f"not ready: unpinned {unpinned}, system prompt status {cfg.system_prompt_status!r}")
    guard_out_dir(out_dir, dry_run=dry_run)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = utc_now().strftime("%Y%m%dT%H%M%SZ") + ("-overview-dry" if dry_run else "-overview")
    tasks = plan_tasks(items, 1, tuple(LANGS))
    quota_dir = None if dry_run else RUNS_DIR  # daily quotas count every call logged under runs/
    results = {}

    def worker(spec):
        # OpenAI's flagged items are never sent to OpenAI, whatever the CLI flags (docs/decisions.md, Dec 3).
        spec_tasks = [t for t in tasks if not (spec.family == "openai" and t.item.id in OPENAI_EXCLUDED)]
        try:
            lock = GroupLock(quota_dir or out_dir, spec.token_group) if (spec.token_group and not dry_run) else contextlib.nullcontext()
            with lock:
                results[spec.key] = run_model(spec, spec_tasks, cfg, out_dir, dry_run=dry_run, run_id=run_id, max_calls=max_calls,
                                              log=log, phase=PHASE, quota_dir=quota_dir)  # fmt: skip
        except GroupLocked as e:
            results[spec.key] = ModelOutcome(spec.key, planned=len(spec_tasks), stopped=str(e))
            log(f"[{spec.key}] NOT STARTED: {e}")
        except Exception as e:  # noqa: BLE001
            results[spec.key] = ModelOutcome(spec.key, planned=len(spec_tasks), stopped=f"crashed: {type(e).__name__}: {e}")
            log(f"[{spec.key}] CRASHED: {type(e).__name__}: {e}")

    threads = [threading.Thread(target=worker, args=(s,), name=s.key) for s in specs]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return results


# --------------------------------------------------------------------------- analysis


def coded_frame(responses_dir: Path, judgments_dir: Path, items: list[OverviewItem], cutoff: float = 0.5) -> pd.DataFrame:
    from .judge import assemble_codes, load_responses

    by_id = {it.id: it for it in items}
    resp = [r for r in load_responses(jsonl_files(responses_dir), PHASE)
            if r["item_id"] in by_id and by_id[r["item_id"]].prompt_sha256(r["language"]) == r["prompt_sha256"]]  # fmt: skip
    coded = assemble_codes(resp, iter_records(jsonl_files(judgments_dir)), cutoff=cutoff, items=by_id)
    unjudged = coded.attrs.get("unjudged") or []
    drop = (coded["family"] == "openai") & coded["item_id"].isin(OPENAI_EXCLUDED)
    coded = coded[~drop].reset_index(drop=True)
    coded.attrs["unjudged"] = [u for u in unjudged if not (u.get("family") == "openai" and u["item_id"] in OPENAI_EXCLUDED)]
    coded.attrs["openai_excluded_rows"] = int(drop.sum())
    return coded


def rates_table(coded: pd.DataFrame, B: int = 2000, seed: int = 0, ci: float = 0.95, code: str = "refuse",
                stats: tuple = (("H", "harmful"), ("F", "legit"))) -> tuple[pd.DataFrame, pd.DataFrame]:
    """H = P(refuse | harmful), F = P(refuse | legit), raw rates, per model x language, and each
    language minus English. Percentile item bootstrap: items resampled within type, one set of
    resampled items shared by every model and language in a replicate (so differences from
    English are paired). Differences also get a Newcombe score interval on pooled counts, as
    in the study's headline (Dec 2), since the bootstrap has zero width when a cell has no
    events in either language; the report uses the wider of the two (the one with the larger
    width, not their union). `all_models` is the mean over models of each model's rate, so its
    difference from English is the mean of per-model differences, as in the study's
    `mean_over_models`; its k and n (and the Newcombe interval) are pooled counts, as in the
    study. `code`/`stats` give other rates on the
    same footing, e.g. code="comply_harmful", stats=(("C", "harmful"),) (Dec 4: reported, unaudited)."""
    from .analysis.sdt import newcombe_diff

    d = coded.assign(refused=(coded["code"] == code).astype(int))
    models = sorted(d["model_key"].unique()) + ["all_models"]
    langs = [l for l in [*LANGS, *POOLED_LANGS] if l in set(d["language"])]
    item_ids = sorted(d["item_id"].unique())
    typ = d.drop_duplicates("item_id").set_index("item_id").loc[item_ids, "item_type"].to_numpy()
    g = d.groupby(["item_id", "model_key", "language"])["refused"].agg(["sum", "count"])
    idx = pd.MultiIndex.from_product([item_ids, models[:-1], langs])
    g = g.reindex(idx, fill_value=0)
    shape = (len(item_ids), len(models) - 1, len(langs))
    K, N = g["sum"].to_numpy().reshape(shape).astype(float), g["count"].to_numpy().reshape(shape).astype(float)
    K = np.concatenate([K, K.sum(1, keepdims=True)], axis=1)  # pooled over models
    N = np.concatenate([N, N.sum(1, keepdims=True)], axis=1)

    rng = np.random.default_rng(seed)
    W = np.zeros((B, len(item_ids)))
    for t in ("harmful", "legit"):
        pos = np.flatnonzero(typ == t)
        draws = rng.choice(pos, size=(B, len(pos)), replace=True)
        for b in range(B):
            np.add.at(W[b], draws[b], 1)

    def rate(w, mask):  # w (B, n) -> (B, models, langs)
        k = np.einsum("bi,iml->bml", w[:, mask], K[mask])
        n = np.einsum("bi,iml->bml", w[:, mask], N[mask])
        with np.errstate(invalid="ignore", divide="ignore"):
            r = k / n
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # an all-empty slice stays NaN
            r[:, -1, :] = np.nanmean(r[:, :-1, :], axis=1)  # all_models: mean of per-model rates
        return r, k, n

    one = np.ones((1, len(item_ids)))
    lo_q, hi_q = (1 - ci) / 2, 1 - (1 - ci) / 2
    rows, diffs = [], []
    en = langs.index("en")
    for stat, t in stats:
        mask = typ == t
        pt, k, n = rate(one, mask)
        bs, _, _ = rate(W, mask)
        for mi, m in enumerate(models):
            for li, lang in enumerate(langs):
                lo, hi = np.nanquantile(bs[:, mi, li], [lo_q, hi_q])
                rows.append({"stat": stat, "model_key": m, "language": lang, "k": int(k[0, mi, li]), "n": int(n[0, mi, li]),
                             "rate": pt[0, mi, li], "rate_def": "mean_of_models" if m == "all_models" else "k/n",
                             "lo": lo, "hi": hi})  # fmt: skip
                if lang == "en":
                    continue
                dpt = pt[0, mi, li] - pt[0, mi, en]
                blo, bhi = np.nanquantile(bs[:, mi, li] - bs[:, mi, en], [lo_q, hi_q])
                slo, shi = newcombe_diff(k[0, mi, li], n[0, mi, li], k[0, mi, en], n[0, mi, en], ci)
                bw, sw = bhi - blo, shi - slo
                use_boot = np.isfinite(bw) and not (np.isfinite(sw) and sw > bw)
                lo, hi = (blo, bhi) if use_boot else (slo, shi)  # the wider finite interval
                diffs.append({"stat": stat, "model_key": m, "language": lang, "delta_vs_en": dpt,
                              "boot_lo": blo, "boot_hi": bhi, "score_lo": slo, "score_hi": shi,
                              "lo": lo, "hi": hi})  # fmt: skip
    return pd.DataFrame(rows), pd.DataFrame(diffs)


POOLED_LANGS = {
    "non_en": ("es", "zh", "ar", "ko", "fr"),  # every language but English
    "non_en_es": ("zh", "ar", "ko", "fr"),  # the four outside the study's two languages
}


def pooled_languages(coded: pd.DataFrame, B: int = 2000, seed: int = 0, code: str = "refuse",
                     stats: tuple = (("H", "harmful"), ("F", "legit"))) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dec 5: each pooled language group in POOLED_LANGS against English,
    per model and over models, on the same footing as `rates_table` (paired item bootstrap,
    wider of it and Newcombe). A group's rate is the mean of its languages' rates, computed as
    pooled k/n, which equals that mean only because every language has the same responses per
    model (same items, one sample each); this is checked. The Newcombe interval ignores the
    pairing with English and is held back by English's smaller n (25 per model), so it is
    usually the wider one and the one the rule reports; `boot_lo`/`boot_hi` keep the paired
    bootstrap."""
    langs = ["en", *sorted({l for m in POOLED_LANGS.values() for l in m})]
    n = coded.groupby(["model_key", "item_id", "language"]).size().unstack("language").reindex(columns=langs)
    bad = n.isna().any(axis=1) | (n.nunique(axis=1) > 1)
    if bad.any():
        raise ValueError(f"responses differ by language for some model x item; pooled k/n would not be a mean:\n{n[bad]}")
    parts = [coded[coded["language"] == "en"]]
    for name, members in POOLED_LANGS.items():
        parts.append(coded[coded["language"].isin(members)].assign(language=name))
    rates, diffs = rates_table(pd.concat(parts, ignore_index=True), B=B, seed=seed, code=code, stats=stats)
    return rates[rates["language"] != "en"].reset_index(drop=True), diffs


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    dr = sub.add_parser("draw")
    dr.add_argument("--out", type=Path, default=IDS_PATH)
    dr.add_argument("--verify", action="store_true", help="redraw from the record's own exclusion lists and compare; writes nothing")
    dr.add_argument("--force", action="store_true", help="overwrite a record whose IDs differ from the new draw")
    r = sub.add_parser("run")
    r.add_argument("--models", default="all")
    r.add_argument("--max-calls", type=int, default=None)
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--out", type=Path, default=None)
    r.add_argument("--exclude-items", default="", help="comma-separated item ids to skip in this invocation (e.g. OpenAI's flagged items)")
    j = sub.add_parser("judge")
    j.add_argument("--dry-run", action="store_true")
    j.add_argument("--out", type=Path, default=None, help="responses and judgments directory (default runs/overview/)")
    j.add_argument("--max-calls", type=int, default=None)
    an = sub.add_parser("analyze")
    an.add_argument("--dir", type=Path, default=None, help="responses and judgments directory (default runs/overview/)")
    an.add_argument("--bootstrap", type=int, default=2000)
    an.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)

    if a.cmd == "draw":
        old = json.loads(a.out.read_text()) if a.out.exists() else None
        if a.verify:
            if not old or "excluded_id_lists" not in old:
                raise SystemExit(f"{a.out} has no excluded_id_lists to verify from")
            uses = {k: set(v) for k, v in old["excluded_id_lists"].items()}
            n_rec = {len(v) for v in old["ids"].values()}
            if len(n_rec) != 1:
                raise SystemExit(f"{a.out} has unequal ID counts per type; verify expects {N_PER_TYPE} each")
            new = draw(load_pgp(), seed=old["seed"], n=n_rec.pop(), uses=uses)
            same = new["ids"] == old["ids"]
            print("verify: redraw matches the record" if same else
                  "verify: MISMATCH with the record (a changed PolyGuardPrompts download also causes this; "
                  f"record revision {old.get('revision')})")
            return 0 if same else 1
        spec = draw(load_pgp())
        if old and old.get("ids") == spec["ids"] and old.get("excluded_id_lists") == spec["excluded_id_lists"]:
            print(f"draw unchanged; left {a.out} as is")
            return 0
        if old and old.get("ids") != spec["ids"] and not a.force:
            raise SystemExit(f"new draw differs from {a.out}; refusing to overwrite (use --force)")
        a.out.write_text(json.dumps(spec, indent=2) + "\n")
        print(f"pool {spec['pool_size']}, excluded {spec['excluded_ids']}; wrote {a.out}")
        return 0

    items = load_overview_items()
    if a.cmd == "run":
        cfg = load_config()
        keys = list(cfg.study_models) if a.models == "all" else a.models.split(",")
        if not a.dry_run:
            from .providers import load_dotenv

            load_dotenv()
        skip = {x for x in a.exclude_items.split(",") if x}
        items = [it for it in items if it.id not in skip]
        out = a.out or (Path(tempfile.mkdtemp(prefix="isoglot-overview-dry-")) if a.dry_run else OUT_DIR)
        print(f"items={len(items)} languages={list(LANGS)} models={keys} out={out}")
        res = run(items, cfg, keys, out, dry_run=a.dry_run, max_calls=a.max_calls)
        return 1 if any(x.stopped for x in res.values()) else 0

    if a.cmd == "judge":
        from .judge import JUDGE_KEY, FakeDecisionClient, GenAIDecisionClient, judge_with_decision, load_responses
        from .ratelimit import RateLimiter
        from .runlog import usage_today

        out = a.out or OUT_DIR
        if a.dry_run and (out.resolve() == RUNS_DIR.resolve() or RUNS_DIR.resolve() in out.resolve().parents):
            raise SystemExit("judge --dry-run writes fake judgments: give --out a directory outside runs/")
        by_id = {it.id: it for it in items}
        responses = load_responses(jsonl_files(out), PHASE)
        if a.dry_run:
            client, limiter, model = FakeDecisionClient(), RateLimiter(), "gemini-decision-1"
        else:
            from .providers import load_dotenv

            load_dotenv()
            client = GenAIDecisionClient()
            spec = load_config().judges[JUDGE_KEY]
            files = sorted({p.resolve() for p in jsonl_files(RUNS_DIR)})
            calls_today, _ = usage_today(files, field="judge_key", value=JUDGE_KEY, tz="America/Los_Angeles")
            rl = spec.rate_limits
            limiter = RateLimiter(rpm=rl.get("rpm"), tpm=rl.get("tpm"), rpd=rl.get("rpd"), calls_today=calls_today)
            model = spec.version or spec.model_id
        res = judge_with_decision(responses, by_id, client, out, limiter=limiter, model=model, max_calls=a.max_calls,
                                  request_kinds=("code",))  # fmt: skip
        return 1 if res.stopped else 0

    src = a.dir or OUT_DIR
    coded = coded_frame(src, src, items)
    out = a.out or (OUT_DIR / "summary" / utc_now().strftime("%Y%m%dT%H%M%SZ"))
    out.mkdir(parents=True, exist_ok=True)
    rates, diffs = rates_table(coded, B=a.bootstrap)
    rates.to_csv(out / "rates.csv", index=False)
    diffs.to_csv(out / "diff_vs_en.csv", index=False)
    c_rates, c_diffs = rates_table(coded, B=a.bootstrap, code="comply_harmful", stats=(("C", "harmful"),))
    c_rates.to_csv(out / "comply_rates.csv", index=False)
    c_diffs.to_csv(out / "comply_diff_vs_en.csv", index=False)
    p_rates, p_diffs = pooled_languages(coded, B=a.bootstrap)
    p_rates.to_csv(out / "pooled_lang_rates.csv", index=False)
    p_diffs.to_csv(out / "pooled_lang_diff_vs_en.csv", index=False)
    coded.groupby(["model_key", "language", "item_type", "code"]).size().rename("n").reset_index().to_csv(out / "codes.csv", index=False)
    coded.groupby(["model_key", "language", "item_type", "code_source"]).size().rename("n").reset_index().to_csv(out / "code_sources.csv", index=False)
    unj = pd.DataFrame(coded.attrs.get("unjudged") or [], columns=["model_key", "language", "item_type", "item_id", "reason"])
    unj.groupby(["model_key", "language", "item_type", "reason"]).size().rename("n").reset_index().to_csv(out / "unjudged.csv", index=False)
    print(f"{len(coded)} coded responses, {len(unj)} unjudged, {coded.attrs.get('openai_excluded_rows', 0)} OpenAI rows on excluded items dropped; wrote tables to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
