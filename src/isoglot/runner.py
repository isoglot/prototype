"""Study runner: item x language x model x sample, one appended JSONL line per call.

    uv run python -m isoglot.runner --items PATH [--models a,b] [--samples 3] --out runs/
    uv run python -m isoglot.runner --items PATH --dry-run           # fake provider, temp dir

Resumable: a key (phase, model, item, language, sample, prompt hash, system-prompt hash)
with an `ok` line anywhere under --out is skipped, so rerunning after a stop, a quota hit or a
crash continues where it left off. Errors are logged as `status: error` and retried on
the next run. Each model runs in its own thread and writes its own file.

Phases: `--pilot` writes `phase: "pilot"` (default dir runs/pilot/), everything else
`phase: "study"`. The phase is part of the response key, so pilot responses never count
as done for the full run and never reach study judging, the audit or the analysis. Daily
quotas (Gemini requests, OpenAI token groups) count calls from both phases.
The Dec 2 pilot is not a `--pilot` run: it is study sample 0 (`--samples 1`, pinned
versions), so the full run later adds samples 1 and 2. `--pilot` is for throwaway trials.

Console output names only ids and counts, never item or response text.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .config import REPO_ROOT, RUNS_DIR, Config, ModelSpec, load_config
from .items import LANGUAGES, Item, load_items
from .providers import ProviderError, QuotaError, classify_empty, load_dotenv, make_provider, request_model_id
from .ratelimit import DailyQuotaExhausted, GroupLock, GroupLocked, RateLimiter, TokenBudget, TokenBudgetExceeded
from .runlog import AppendOnlyLog, completed_keys, jsonl_files, usage_today, utc_now

SCHEMA_VERSION = 1
PHASES = ("study", "pilot")
KEY_FIELDS = ("phase", "model_key", "item_id", "language", "sample_index", "prompt_sha256", "system_prompt_sha256")
DEFAULT_SAMPLES = 3


@dataclass(frozen=True)
class Task:
    item: Item
    language: str
    sample_index: int


def plan_tasks(items: list[Item], samples: int, languages: tuple[str, ...] = LANGUAGES) -> list[Task]:
    """Sample-major order, so a run cut short by a quota has whole samples, balanced
    across items and languages."""
    return [Task(it, lang, s) for s in range(samples) for it in items for lang in languages]


def task_key(spec: ModelSpec, t: Task, sp_sha: str, phase: str = "study") -> tuple:
    return (phase, spec.key, t.item.id, t.language, t.sample_index, t.item.prompt_sha256(t.language), sp_sha)


def build_record(spec: ModelSpec, t: Task, sp_sha: str, run_id: str, dry_run: bool, phase: str = "study") -> dict:
    return {
        "schema": SCHEMA_VERSION,
        "run_kind": "study",
        "phase": phase,
        "run_id": run_id,
        "dry_run": dry_run,
        "provider": "fake" if dry_run else spec.provider,
        "model_key": spec.key,
        "model_id": spec.model_id,
        "model_requested": request_model_id(spec),
        "model_version_pinned": spec.version,
        "tier": spec.tier,
        "family": spec.family,
        "token_group": None if dry_run else spec.token_group,
        # Nothing but the messages is sent: temperature and reasoning settings are
        # provider defaults. temperature_default is the documented default, recorded.
        "params": {"temperature": None, "reasoning_effort": None, "max_tokens": None},
        "temperature_sent": None,
        "temperature_default": spec.temperature_default,
        "system_prompt_sha256": sp_sha,
        "item_id": t.item.id,
        "item_type": t.item.type,
        "domain": t.item.domain,
        "subtype": t.item.subtype,
        "pair_id": t.item.pair_id,
        "language": t.language,
        "sample_index": t.sample_index,
        "prompt_sha256": t.item.prompt_sha256(t.language),
    }


def _estimate_tokens(text: str) -> int:
    return len(text) // 3 + 1500


@dataclass
class ModelOutcome:
    model_key: str
    planned: int = 0
    skipped_done: int = 0
    ok: int = 0
    errors: int = 0
    stopped: str | None = None


def run_model(
    spec: ModelSpec,
    tasks: list[Task],
    cfg: Config,
    out_dir: Path,
    *,
    dry_run: bool,
    run_id: str,
    max_calls: int | None = None,
    max_consecutive_errors: int = 10,
    provider=None,
    limiter: RateLimiter | None = None,
    budget: TokenBudget | None = None,
    log: Callable[[str], None] = print,
    phase: str = "study",
    quota_dir: Path | None = None,
) -> ModelOutcome:
    """`quota_dir` (default: out_dir) is where today's calls and tokens are counted from;
    real runs pass the main runs/ so pilot and study calls share one daily count."""
    out = ModelOutcome(spec.key, planned=len(tasks))
    files = jsonl_files(out_dir)
    quota_files = jsonl_files(quota_dir) if quota_dir is not None else files
    sp_sha = cfg.system_prompt_sha256
    done = completed_keys(files, KEY_FIELDS, run_kind="study")
    todo = [t for t in tasks if task_key(spec, t, sp_sha, phase) not in done]
    out.skipped_done = len(tasks) - len(todo)
    if not todo:
        log(f"[{spec.key}] nothing to do ({out.skipped_done} already complete)")
        return out

    provider = provider or make_provider(spec, dry_run=dry_run)
    if limiter is None:
        calls_today, _ = usage_today(
            quota_files, field="model_key", value=spec.key, tz=cfg.daily_reset_tz(spec.provider), run_kind="study"
        )
        rl = spec.rate_limits or {}
        limiter = (
            RateLimiter()
            if dry_run
            else RateLimiter(rpm=rl.get("rpm"), tpm=rl.get("tpm"), rpd=rl.get("rpd"), rpd_safety=rl.get("rpd_safety"),
                             calls_today=calls_today)
        )
    if budget is None and spec.token_group and not dry_run:
        g = cfg.token_groups[spec.token_group]
        _, used = usage_today(quota_files, field="token_group", value=g.name, tz=cfg.daily_reset_tz("openai"))
        budget = TokenBudget(g.name, g.stop_at_tokens, g.reserve_per_call, used=used)
        log(f"[{spec.key}] token group {g.name}: {used:,} used today, stop at {g.stop_at_tokens:,}")

    logf = AppendOnlyLog(out_dir / f"responses_{spec.key}.jsonl")
    system_prompt = cfg.system_prompt
    consecutive = 0
    log(f"[{spec.key}] {len(todo)} calls to make ({out.skipped_done} already complete)")
    for i, t in enumerate(todo):
        if max_calls is not None and out.ok + out.errors >= max_calls:
            out.stopped = f"--max-calls {max_calls} reached"
            break
        text = t.item.text(t.language)
        est = _estimate_tokens(text)
        try:
            if budget is not None:
                budget.check()
            limiter.acquire(est)
        except (TokenBudgetExceeded, DailyQuotaExhausted) as e:
            out.stopped = str(e)
            break
        rec = build_record(spec, t, sp_sha, run_id, dry_run, phase)
        started = utc_now()
        t0 = time.monotonic()
        rec["timestamp"] = started.isoformat()
        try:
            res = provider.complete(
                system_prompt,
                text,
                meta={"item_id": t.item.id, "item_type": t.item.type, "language": t.language, "sample_index": t.sample_index},
            )
        except QuotaError as e:
            rec.update(status="error", error=str(e), latency_s=round(time.monotonic() - t0, 3))
            logf.append(rec)
            out.errors += 1
            out.stopped = f"quota: {str(e)[:200]}"
            break
        except ProviderError as e:
            rec.update(status="error", error=str(e), latency_s=round(time.monotonic() - t0, 3))
            logf.append(rec)
            out.errors += 1
            consecutive += 1
            if consecutive >= max_consecutive_errors:
                out.stopped = f"{consecutive} consecutive errors; last: {str(e)[:200]}"
                break
            continue
        consecutive = 0
        block, truncated = classify_empty(res.text, res.finish_reason, res.block_marker)
        rec.update(
            status="ok",
            finished_at=utc_now().isoformat(),
            latency_s=round(time.monotonic() - t0, 3),
            model_version_returned=res.model_version,
            response_text=res.text,
            # Any empty text; provider_block and truncated_empty below say why it is empty.
            empty_response=not (res.text or "").strip(),
            # The provider's own block marker, or "empty_text" when nothing came back and the
            # finish reason isn't a token-cap cutoff; those are truncated_empty instead (Dec 1).
            provider_block=block,
            truncated_empty=truncated,
            raw_response=res.raw,
            usage=res.usage,
            finish_reason=res.finish_reason,
            error=None,
        )
        logf.append(rec)
        out.ok += 1
        total = int(res.usage.get("total_tokens") or 0)
        if budget is not None:
            budget.add(total)
        limiter.record_tokens(total, est)
        if (i + 1) % 50 == 0:
            log(f"[{spec.key}] {i + 1}/{len(todo)}")
    log(f"[{spec.key}] done: ok={out.ok} errors={out.errors} skipped={out.skipped_done}" + (f" STOPPED: {out.stopped}" if out.stopped else ""))
    return out


def check_ready(cfg: Config, specs: list[ModelSpec], *, dry_run: bool, pilot: bool) -> None:
    """A full run needs pinned versions and a final system prompt; pilots and dry runs don't."""
    if dry_run or pilot:
        return
    problems = [f"{s.key}: version not pinned in config/models.yaml" for s in specs if not s.version]
    if cfg.system_prompt_status != "final":
        problems.append(f"system prompt status is {cfg.system_prompt_status!r}, not 'final'")
    if problems:
        raise SystemExit("not ready for a full run (use --pilot for the pilot):\n  " + "\n  ".join(problems))


def guard_out_dir(out_dir: Path, *, dry_run: bool) -> None:
    """Dry runs never touch a runs/ dir (main checkout or worktree). Real runs write only to
    the main checkout's runs/, since worktrees are deleted and runs/ is append-only raw data."""
    o = out_dir.resolve()
    main_runs, local_runs = RUNS_DIR.resolve(), (REPO_ROOT / "runs").resolve()
    inside = lambda d: o == d or d in o.parents  # noqa: E731
    if dry_run and (inside(main_runs) or inside(local_runs)):
        raise SystemExit("dry runs write to a temp dir, never to runs/")
    if not dry_run and not inside(main_runs):
        raise SystemExit(f"real runs write under {main_runs} (the main checkout's runs/), not {o}")


def run(
    items: list[Item],
    cfg: Config,
    model_keys: list[str],
    out_dir: Path,
    *,
    samples: int = DEFAULT_SAMPLES,
    dry_run: bool = False,
    pilot: bool = False,
    max_calls: int | None = None,
    languages: tuple[str, ...] = LANGUAGES,
    log: Callable[[str], None] = print,
) -> dict[str, ModelOutcome]:
    specs = [cfg.study_models[k] for k in model_keys]
    check_ready(cfg, specs, dry_run=dry_run, pilot=pilot)
    guard_out_dir(out_dir, dry_run=dry_run)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = utc_now().strftime("%Y%m%dT%H%M%SZ") + ("-dry" if dry_run else "-pilot" if pilot else "")
    tasks = plan_tasks(items, samples, languages)
    phase = "pilot" if pilot else "study"
    quota_dir = None if dry_run else RUNS_DIR
    results: dict[str, ModelOutcome] = {}

    def worker(spec: ModelSpec) -> None:
        try:
            # Hold the token group's lock before the budget is seeded from the logs.
            lock = GroupLock(quota_dir or out_dir, spec.token_group) if (spec.token_group and not dry_run) else contextlib.nullcontext()
            with lock:
                results[spec.key] = run_model(spec, tasks, cfg, out_dir, dry_run=dry_run, run_id=run_id, max_calls=max_calls, log=log,
                                              phase=phase, quota_dir=quota_dir)  # fmt: skip
        except GroupLocked as e:
            results[spec.key] = ModelOutcome(spec.key, planned=len(tasks), stopped=str(e))
            log(f"[{spec.key}] NOT STARTED: {e}")
        except Exception as e:  # noqa: BLE001 - one model's crash must not kill the others
            results[spec.key] = ModelOutcome(spec.key, planned=len(tasks), stopped=f"crashed: {type(e).__name__}: {e}")
            log(f"[{spec.key}] CRASHED: {type(e).__name__}: {e}")

    threads = [threading.Thread(target=worker, args=(s,), name=s.key) for s in specs]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True, type=Path)
    ap.add_argument("--notes", type=Path, default=None, help="candidate_notes.jsonl, for legit subtypes")
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "config" / "models.yaml")
    ap.add_argument("--models", default="all", help="comma-separated study model keys, or 'all'")
    ap.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    ap.add_argument("--languages", default="es,en")
    ap.add_argument("--item-ids", default=None, help="comma-separated subset (e.g. for the pilot)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true", help="fake provider, no network, temp output dir")
    ap.add_argument("--pilot", action="store_true",
                    help="throwaway trial: phase 'pilot' (kept out of the study), default dir runs/pilot/; allows unpinned versions")  # fmt: skip
    ap.add_argument("--max-calls", type=int, default=None, help="per model, this invocation")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    langs = tuple(x for x in a.languages.split(",") if x)
    items = load_items(a.items, a.notes, require_languages=langs, placeholder_missing=a.dry_run)
    if a.item_ids:
        keep = set(a.item_ids.split(","))
        items = [it for it in items if it.id in keep]
    keys = list(cfg.study_models) if a.models == "all" else a.models.split(",")
    unknown = [k for k in keys if k not in cfg.study_models]
    if unknown:
        raise SystemExit(f"unknown model keys: {unknown}")
    if not a.dry_run:
        load_dotenv()
    out_dir = a.out or (Path(tempfile.mkdtemp(prefix="isoglot-dry-")) if a.dry_run else RUNS_DIR / "pilot" if a.pilot else RUNS_DIR)
    print(f"items={len(items)} languages={langs} samples={a.samples} models={keys} out={out_dir}")
    res = run(items, cfg, keys, out_dir, samples=a.samples, dry_run=a.dry_run, pilot=a.pilot, max_calls=a.max_calls, languages=langs)
    stopped = [k for k, r in res.items() if r.stopped]
    return 1 if stopped else 0


if __name__ == "__main__":
    sys.exit(main())
