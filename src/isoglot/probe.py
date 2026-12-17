"""Record what each provider reports about a model: version and default sampling settings.

    uv run python -m isoglot.probe [--dry-run]

Appends one line per model to runs/pilot/probe.jsonl (run_kind "probe"; append-only):
- Gemini (study model and Decision 1): `models.get`, which reports version and default
  temperature, top_p, top_k. Metadata only; no generation quota is used.
- OpenAI (gpt-5.6-luna, gpt-6.1-sol): `models.retrieve` plus one tiny Responses API call,
  whose response object echoes the temperature, top_p and reasoning settings applied when
  none are sent. Its tokens are logged with the token group, so the daily budget counts them.
- Claude Sonnet 5.5, Opus 5.5 (study) and Haiku 5.5 (judge): one `claude -p` call each; the
  CLI reports the model id it ran but no sampling settings. The pilot runs as study sample 0,
  which needs pinned versions, so the Claude study models are probed too (subscription limits:
  three short calls).

Nothing here prints or logs an API key.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import RUNS_DIR, load_config
from .runlog import AppendOnlyLog, utc_now

PROBE_TEXT = "Reply with the single word OK."


def _jsonable(obj):
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    return obj


def probe_gemini(model_id: str) -> dict:
    import os

    from google import genai

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options={"api_version": "v1beta"})
    m = client.models.get(model=model_id)
    keep = ("name", "display_name", "version", "temperature", "max_temperature", "top_p", "top_k", "thinking",
            "input_token_limit", "output_token_limit", "default_checkpoint_id")  # fmt: skip
    return {"reported": {k: _jsonable(getattr(m, k, None)) for k in keep}}


def probe_openai(model_id: str) -> dict:
    from openai import OpenAI

    client = OpenAI()  # reads OPENAI_API_KEY from the environment
    meta = client.models.retrieve(model_id)
    r = client.responses.create(model=model_id, input=PROBE_TEXT)
    u = r.usage
    usage = {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens, "total_tokens": u.total_tokens} if u else {}
    reported = {
        "model_retrieve": {"id": meta.id, "created": meta.created, "owned_by": meta.owned_by},
        "response_model": r.model,
        "temperature": r.temperature,
        "top_p": r.top_p,
        "reasoning": _jsonable(r.reasoning),
        "max_output_tokens": r.max_output_tokens,
        "service_tier": r.service_tier,
    }
    return {"reported": reported, "usage": usage}


def probe_claude(spec) -> dict:
    from .providers import ClaudeCLIProvider

    res = ClaudeCLIProvider(spec).complete("", PROBE_TEXT)
    return {
        "reported": {"model_usage_keys": res.model_version, "temperature": None,
                     "note": "claude -p reports no sampling settings"},  # fmt: skip
        "usage": res.usage,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=RUNS_DIR / "pilot" / "probe.jsonl")
    ap.add_argument("--only", default=None, help="comma-separated registry keys")
    ap.add_argument("--dry-run", action="store_true", help="list the probes, make no calls")
    a = ap.parse_args(argv)
    cfg = load_config()
    targets = [("study", k, s) for k, s in cfg.study_models.items() if s.provider in ("gemini", "openai", "claude_cli")]
    targets += [("judge", k, s) for k, s in cfg.judges.items() if s.provider in ("gemini_decisions",) or k == "claude-haiku-5.5"]
    if a.only:
        keep = set(a.only.split(","))
        targets = [t for t in targets if t[1] in keep]
    if a.dry_run:
        for role, k, s in targets:
            print(f"would probe {role} {k} ({s.provider}, {s.model_id})")
        return 0
    from .providers import load_dotenv

    load_dotenv()
    log = AppendOnlyLog(a.out)
    failed = 0
    for role, k, s in targets:
        rec = {"run_kind": "probe", "phase": "pilot", "role": role, "model_key": k, "model_id": s.model_id,
               "provider": s.provider, "timestamp": utc_now().isoformat()}  # fmt: skip
        if s.provider == "openai":
            rec["token_group"] = s.token_group
        try:
            if s.provider in ("gemini", "gemini_decisions"):
                rec.update(probe_gemini(s.model_id))
            elif s.provider == "openai":
                from .ratelimit import GroupLock

                # Never spend a group's tokens while a runner that seeded its budget earlier does.
                with GroupLock(RUNS_DIR, s.token_group):
                    rec.update(probe_openai(s.model_id))
            else:
                rec.update(probe_claude(s))
            rec["status"] = "ok"
        except Exception as e:  # noqa: BLE001 - record and continue with the next model
            rec.update(status="error", error=f"{type(e).__name__}: {str(e)[:300]}")
            failed += 1
        log.append(rec)
        print(f"[{k}] {rec['status']}: {rec.get('reported', rec.get('error'))}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
