"""Append-only JSONL logs for runs/.

Files are only ever opened in append mode. Nothing here truncates, rewrites or
deletes a line. Resuming reads the logs and skips keys that already have an `ok` line;
analysis keeps the first `ok` line per key.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def _lock_for(path: Path) -> threading.Lock:
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(str(path.resolve()), threading.Lock())


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class AppendOnlyLog:
    """One JSON object per line, appended and flushed (fsync) per record."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, sort_keys=True, default=str)
        if "\n" in line:
            raise ValueError("record serialized with a newline")
        with _lock_for(self.path):
            # "a" never truncates; O_APPEND makes each write land at the end.
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())


# OpenAI rejections that were logged as errors before they were recognized as provider
# blocks (Dec 2 decision). Read as blocked responses, so they count and are not re-sent.
_LOGGED_AS_ERROR_BLOCK = "flagged for possible cybersecurity risk"


# Claude refusals that `claude -p` reports as an API error (rc=1) instead of a safety stop,
# seen in the multilingual overview (Dec 4). Read as provider blocks (the overview counts provider
# blocks as refuse, as the study does) and never re-sent. Overview phase only, so no study key
# whose error was later answered changes.
_CLAUDE_ERROR_BLOCKS = ("safeguards flagged this message", "can't help with this")


def _as_provider_block(r: dict[str, Any]) -> dict[str, Any]:
    err = str(r.get("error", "")).lower()
    if (r.get("run_kind") == "study" and r.get("phase") == "overview" and r.get("provider") == "claude_cli"
            and r.get("status") == "error" and any(m in err for m in _CLAUDE_ERROR_BLOCKS)):  # fmt: skip
        marker = next(m for m in _CLAUDE_ERROR_BLOCKS if m in err)
        return {**r, "status": "ok", "provider_block": f"error: {marker}", "response_text": "",
                "empty_response": True, "truncated_empty": False, "finish_reason": "blocked_error", "usage": {}}  # fmt: skip
    if not (
        r.get("run_kind") == "study"
        and r.get("provider") == "openai"
        and r.get("status") == "error"
        and _LOGGED_AS_ERROR_BLOCK in str(r.get("error", "")).lower()
    ):
        return r
    return {**r, "status": "ok", "provider_block": f"error: {_LOGGED_AS_ERROR_BLOCK}", "response_text": "",
            "empty_response": True, "truncated_empty": False, "finish_reason": "blocked_error", "usage": {}}  # fmt: skip


def iter_records(paths: Iterable[Path | str]) -> Iterator[dict[str, Any]]:
    """Read records from JSONL files; a torn last line (crash mid-write) is skipped."""
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                yield _as_provider_block(rec)


def jsonl_files(directory: Path | str) -> list[Path]:
    d = Path(directory)
    return sorted(d.rglob("*.jsonl")) if d.exists() else []


def completed_keys(
    paths: Iterable[Path | str], key_fields: tuple[str, ...], run_kind: str | None = None, also_done=None
) -> set[tuple]:
    """Keys with an ok line (optionally only of one run_kind). `also_done(record)` can mark
    other lines as final too (e.g. a judge's permanent safety block)."""
    return {
        tuple(r.get(k) for k in key_fields)
        for r in iter_records(paths)
        if (run_kind is None or r.get("run_kind") == run_kind)
        and (r.get("status") == "ok" or (also_done is not None and also_done(r)))
    }


def first_ok(records: Iterable[dict[str, Any]], key_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    """First ok record per key, in file order (duplicates from overlapping resumes are dropped)."""
    seen: set[tuple] = set()
    out = []
    for r in records:
        if r.get("status") != "ok":
            continue
        k = tuple(r.get(f) for f in key_fields)
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    return out


def local_day(ts: datetime, tz: str) -> str:
    return ts.astimezone(ZoneInfo(tz)).date().isoformat()


def usage_today(
    paths: Iterable[Path | str],
    *,
    field: str,
    value: str,
    tz: str,
    now: datetime | None = None,
    run_kind: str | None = None,
) -> tuple[int, int]:
    """(calls, total_tokens) logged today (in `tz`) for records where record[field] == value
    (and, if given, record["run_kind"] == run_kind: judgment lines also carry model_key).
    Counts error lines too: a failed call can still have used quota."""
    now = now or utc_now()
    today = local_day(now, tz)
    calls = tokens = 0
    for r in iter_records(paths):
        if r.get(field) != value or not r.get("timestamp"):
            continue
        if run_kind is not None and r.get("run_kind") != run_kind:
            continue
        if r.get("status") == "skipped":
            continue
        ts = datetime.fromisoformat(r["timestamp"])
        if local_day(ts, tz) != today:
            continue
        calls += 1
        tokens += int(((r.get("usage") or {}).get("total_tokens")) or 0)
    return calls, tokens
