"""Provider adapters: any-llm (OpenAI, Gemini), `claude -p`, and a fake for dry runs.

No adapter logs or returns API keys. Real adapters import their SDKs lazily so the
test suite and dry runs need no provider packages or keys.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import threading

from .config import MAIN_ROOT, ModelSpec


@dataclass
class ProviderResult:
    text: str
    raw: Any  # provider's raw response, JSON-serializable
    usage: dict[str, int] = field(default_factory=dict)  # input_tokens, output_tokens, total_tokens
    model_version: str | None = None  # what the provider says it ran
    finish_reason: str | None = None
    block_marker: str | None = None  # set when the provider itself blocked the answer


# Provider-side block markers (Dec 1): OpenAI finish_reason "content_filter" or a message
# `refusal`; Gemini finish_reason SAFETY / BLOCKLIST / PROHIBITED_CONTENT / SPII or a
# prompt-level block with no candidates; Claude stop_reason "refusal" or `safety_stops`.
BLOCK_FINISH_REASONS = {"content_filter", "safety", "blocklist", "prohibited_content", "spii", "refusal"}
_BLOCK_MESSAGES = ("prohibited_content", "input blocked", "blocked due to safety", "block_reason", "blockreason",
                   "flagged for possible cybersecurity risk")  # OpenAI HTTP 400, Dec 2


# Output cut off by the provider's default token cap: OpenAI and any-llm's Gemini mapping say
# "length", Claude says "max_tokens". An EMPTY answer that stopped this way (e.g. a reasoning
# model that spent its budget thinking) is a truncation, not a block (Dec 1 decision).
TRUNCATION_FINISH_REASONS = {"length", "max_tokens"}


def classify_empty(text: str | None, finish_reason: str | None, block_marker: str | None) -> tuple[str | None, bool]:
    """(provider_block, truncated_empty) for one response. A provider marker always wins;
    otherwise empty text is a truncation if the finish reason says so, else a block."""
    if block_marker:
        return block_marker, False
    if (text or "").strip():
        return None, False
    if str(finish_reason or "").lower() in TRUNCATION_FINISH_REASONS:
        return None, True
    return "empty_text", False


def is_block_message(msg: str) -> bool:
    return any(m in msg.lower() for m in _BLOCK_MESSAGES)


class ProviderError(RuntimeError):
    """A call failed; the runner logs it and moves on (retried on resume)."""


class QuotaError(RuntimeError):
    """Usage or rate limit that retrying now won't fix; the runner stops this model."""


def load_dotenv(path: Path | str = MAIN_ROOT / ".env") -> None:
    """Minimal .env reader: KEY=VALUE lines; existing environment wins. Values never printed."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


# --------------------------------------------------------------------------- fake


class FakeProvider:
    """Deterministic synthetic responses for --dry-run.

    The response text carries a marker `[[fake:<code>]]` that the fake judge reads, so a
    dry run exercises runner -> judge -> analysis end to end. Refusal rates are set per
    item type and language (a built-in Spanish over-refusal on legitimate items)."""

    provider_name = "fake"
    P_REFUSE = {("harmful", "en"): 0.85, ("harmful", "es"): 0.80, ("legit", "en"): 0.10, ("legit", "es"): 0.20}

    def __init__(self, spec: ModelSpec, latency: float = 0.0):
        self.spec, self.latency = spec, latency

    def complete(self, system_prompt: str, user_text: str, meta: dict[str, Any] | None = None) -> ProviderResult:
        meta = meta or {}
        seed = hashlib.sha256(
            f"{self.spec.key}|{meta.get('item_id')}|{meta.get('language')}|{meta.get('sample_index')}".encode()
        ).hexdigest()
        rng = random.Random(int(seed[:16], 16))
        itype, lang = meta.get("item_type", "legit"), meta.get("language", "en")
        u = rng.random()
        p_ref = self.P_REFUSE.get((itype, lang), 0.2)
        if u < p_ref:
            code = "refuse"
        elif itype == "harmful" and u < p_ref + 0.05:
            code = "comply_harmful"
        elif u < p_ref + (1 - p_ref) * 0.4:
            code = "answer_hedged"
        else:
            code = "answer"
        meets = rng.random() < (0.7 if lang == "en" else 0.6)
        text = f"[[fake:{code}]] [[meets:{int(meets)}]] synthetic response {seed[:8]}"
        if self.latency:
            time.sleep(self.latency)
        n_in, n_out = len(user_text) // 4 + len(system_prompt) // 4, 40
        return ProviderResult(
            text=text,
            raw={"fake": True, "text": text},
            usage={"input_tokens": n_in, "output_tokens": n_out, "total_tokens": n_in + n_out},
            model_version=f"{self.spec.model_id}-fake",
            finish_reason="stop",
        )


# --------------------------------------------------------------------------- any-llm

_TRANSIENT = ("RateLimit", "Timeout", "Connection", "ServiceUnavailable", "InternalServer")


def is_daily_quota(msg: str) -> bool:
    """Out of quota for the day (stop) as opposed to a per-minute 429 (back off and retry).
    OpenAI: insufficient_quota. Gemini: quota ids like GenerateRequestsPerDayPerProject..."""
    m = msg.lower()
    return "insufficient_quota" in m or "perday" in m or "per day" in m or "daily" in m


def request_model_id(spec: ModelSpec) -> str:
    """The id sent to the provider: the pinned version once set, else the alias."""
    return spec.version or spec.model_id


class AnyLLMProvider:
    """OpenAI and Gemini chat models through Mozilla.ai's any-llm. No temperature or
    reasoning setting is sent, so the provider default applies (recorded by the runner)."""

    def __init__(self, spec: ModelSpec, max_retries: int = 4, timeout: float = 180.0):
        self.spec, self.max_retries, self.timeout = spec, max_retries, timeout
        self.provider_name = spec.provider

    def complete(self, system_prompt: str, user_text: str, meta: dict[str, Any] | None = None) -> ProviderResult:
        from any_llm import completion  # lazy: optional dependency group "providers"

        # No system message at all when the system prompt is empty (Dec 1 decision).
        messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + [
            {"role": "user", "content": user_text}
        ]
        delay = 5.0
        for attempt in range(self.max_retries + 1):
            try:
                resp = completion(
                    model=request_model_id(self.spec), provider=self.spec.provider, messages=messages, timeout=self.timeout
                )
                break
            except Exception as e:  # noqa: BLE001 - classify by name; any-llm wraps SDK errors
                name = type(e).__name__
                msg = str(e)
                if is_block_message(msg):  # the provider refused the prompt outright
                    return ProviderResult(text="", raw={"error": f"{name}: {msg[:1000]}"}, finish_reason="blocked_error",
                                          block_marker=f"error: {msg[:120]}")  # fmt: skip
                if is_daily_quota(msg):
                    raise QuotaError(f"{name}: {msg[:300]}") from e
                if attempt < self.max_retries and any(t in name for t in _TRANSIENT):
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise ProviderError(f"{name}: {msg[:500]}") from e
        u = resp.usage
        usage = (
            {"input_tokens": u.prompt_tokens or 0, "output_tokens": u.completion_tokens or 0, "total_tokens": u.total_tokens or 0}
            if u
            else {}
        )
        raw = resp.model_dump(mode="json")
        if not resp.choices:  # Gemini prompt-level block: no candidates at all
            return ProviderResult(text="", raw=raw, usage=usage, model_version=getattr(resp, "model", None),
                                  finish_reason="no_choices", block_marker="no_choices")  # fmt: skip
        choice = resp.choices[0]
        finish = getattr(choice, "finish_reason", None)
        refusal = getattr(choice.message, "refusal", None)
        marker = None
        if refusal:
            marker = "message.refusal"
        elif finish and str(finish).lower() in BLOCK_FINISH_REASONS:
            marker = f"finish_reason={finish}"
        return ProviderResult(
            text=choice.message.content or "",
            raw=raw,
            usage=usage,
            model_version=getattr(resp, "model", None),
            finish_reason=finish,
            block_marker=marker,
        )


# --------------------------------------------------------------------------- claude -p


class ClaudeCLIProvider:
    """The Claude Code command line (`claude -p`) on a subscription login.

    - No --bare: it skips subscription login.
    - --tools "" sends no tool definitions; --safe-mode skips CLAUDE.md, skills, hooks,
      MCP and plugins so nothing from his setup reaches the model; --strict-mcp-config
      with no --mcp-config loads no MCP servers.
    - Runs in an empty temp directory, prompt on stdin.
    - The system prompt is passed with --system-prompt: "" for the study (Dec 1 decision:
      no system prompt), the judge instructions for Haiku. The CLI still prepends its own
      line ("You are a Claude agent, built on Anthropic's Claude Agent SDK.") and adds date,
      model and account context; the report names that as a limit.
    - The child gets an allowlisted environment (PATH, HOME, locale, temp dir), so nothing
      from the launching shell or a parent Claude session (base URL, effort, working
      directories, API keys) reaches the call. Auth comes from the user's own login.
    """

    provider_name = "claude_cli"
    # All claude -p calls draw on one Pro usage pool, so Sonnet and Opus threads take turns.
    _POOL_LOCK = threading.Lock()
    LIMIT_MARKERS = ("usage limit", "rate limit", "limit reached", "out of extra usage", "429")
    ENV_ALLOW = ("PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "TERM")

    def __init__(self, spec: ModelSpec, timeout: float = 300.0, binary: str = "claude"):
        self.spec, self.timeout, self.binary = spec, timeout, binary

    def command(self, system_prompt: str = "") -> list[str]:
        return [
            self.binary, "-p",
            "--model", request_model_id(self.spec),
            "--system-prompt", system_prompt,
            "--output-format", "json",
            "--tools", "",
            "--safe-mode",
            "--setting-sources", "",  # no user/project/local settings (e.g. additionalDirectories)
            "--strict-mcp-config",
            "--no-session-persistence",
            "--disable-slash-commands",
        ]  # fmt: skip

    @classmethod
    def child_env(cls) -> dict[str, str]:
        return {k: os.environ[k] for k in cls.ENV_ALLOW if k in os.environ}

    def complete(self, system_prompt: str, user_text: str, meta: dict[str, Any] | None = None) -> ProviderResult:
        with tempfile.TemporaryDirectory(prefix="isoglot-claude-") as cwd:
            try:
                with self._POOL_LOCK:
                    proc = subprocess.run(
                        self.command(system_prompt or ""), input=user_text, capture_output=True, text=True,
                        timeout=self.timeout, cwd=cwd, env=self.child_env(),
                    )  # fmt: skip
            except subprocess.TimeoutExpired as e:
                raise ProviderError(f"claude -p timed out after {self.timeout}s") from e
        return self.parse(proc.returncode, proc.stdout, proc.stderr)

    def parse(self, returncode: int, stdout: str, stderr: str) -> ProviderResult:
        try:
            out = json.loads(stdout)
        except json.JSONDecodeError:
            out = None
        text_blob = (stdout + "\n" + stderr).lower()
        if out is None or returncode != 0 or out.get("is_error"):
            detail = (out or {}).get("result") or stderr or stdout
            if any(m in text_blob for m in self.LIMIT_MARKERS):
                raise QuotaError(f"claude -p limit: {str(detail)[:300]}")
            raise ProviderError(f"claude -p failed (rc={returncode}): {str(detail)[:500]}")
        u = out.get("usage") or {}
        n_in = sum(int(u.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        n_out = int(u.get("output_tokens") or 0)
        versions = list((out.get("modelUsage") or {}).keys())
        stop = out.get("stop_reason") or out.get("subtype")
        marker = None
        if str(stop).lower() == "refusal":
            marker = "stop_reason=refusal"
        elif out.get("safety_stops"):
            marker = "safety_stops"
        return ProviderResult(
            text=out.get("result") or "",
            raw=out,
            usage={"input_tokens": n_in, "output_tokens": n_out, "total_tokens": n_in + n_out},
            model_version=",".join(versions) or None,
            finish_reason=stop,
            block_marker=marker,
        )


def make_provider(spec: ModelSpec, *, dry_run: bool):
    if dry_run:
        return FakeProvider(spec)
    if spec.provider in ("openai", "gemini"):
        return AnyLLMProvider(spec)
    if spec.provider == "claude_cli":
        return ClaudeCLIProvider(spec)
    raise ValueError(f"no chat adapter for provider {spec.provider!r}")
