"""Per-model rate limiting and the OpenAI daily-token budget."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable


class DailyQuotaExhausted(RuntimeError):
    """Raised instead of sleeping until tomorrow; rerun the (resumable) runner later."""


class RateLimiter:
    """Sliding 60-second windows for requests (rpm) and tokens (tpm), plus a
    requests-per-day ceiling seeded from today's logged calls."""

    def __init__(
        self,
        rpm: int | None = None,
        tpm: int | None = None,
        rpd: int | None = None,
        calls_today: int = 0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        safety: float = 0.9,
        rpd_safety: float | None = None,
    ):
        # Stay a little under each published limit (per-minute limits only cost time; the
        # daily one can have its own, smaller margin).
        self.rpm = max(1, int(rpm * safety)) if rpm else None
        self.tpm = int(tpm * safety) if tpm else None
        self.rpd = int(rpd * (rpd_safety if rpd_safety is not None else safety)) if rpd else None
        self.calls_today = calls_today
        self.clock, self.sleep = clock, sleep
        self._req: deque[float] = deque()
        self._tok: deque[tuple[float, int]] = deque()
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        while self._req and now - self._req[0] >= 60:
            self._req.popleft()
        while self._tok and now - self._tok[0][0] >= 60:
            self._tok.popleft()

    def acquire(self, est_tokens: int = 0) -> None:
        with self._lock:
            if self.rpd is not None and self.calls_today >= self.rpd:
                raise DailyQuotaExhausted(f"{self.calls_today} calls today; daily ceiling {self.rpd}")
            while True:
                now = self.clock()
                self._prune(now)
                waits = []
                if self.rpm is not None and len(self._req) >= self.rpm:
                    waits.append(60 - (now - self._req[0]))
                if self.tpm is not None and self._tok:
                    used = sum(t for _, t in self._tok)
                    if used + est_tokens > self.tpm:
                        waits.append(60 - (now - self._tok[0][0]))
                if not waits:
                    break
                self.sleep(max(0.05, max(waits)))
            self._req.append(now)
            self.calls_today += 1
            if est_tokens:
                self._tok.append((now, est_tokens))

    def record_tokens(self, actual: int, est: int = 0) -> None:
        """Replace the estimate with the actual count once the call returns."""
        with self._lock:
            if actual and actual > est:
                self._tok.append((self.clock(), actual - est))


class TokenBudgetExceeded(RuntimeError):
    pass


class GroupLocked(RuntimeError):
    """Another process is already spending this token group's budget."""


class GroupLock:
    """Exclusive, non-blocking lock per OpenAI token group. Each process seeds its budget
    from the logs once at start, so two processes in one group (e.g. gpt-5.6-luna as study
    model and as judge) would each think they had the whole budget. The lock prevents
    that. The OS releases it if the process dies."""

    def __init__(self, directory, group: str):
        from pathlib import Path

        self.path = Path(directory) / ".locks" / f"token_group_{group}.lock"
        self._f = None

    def __enter__(self):
        import fcntl

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a")  # noqa: SIM115 - held for the lock's lifetime
        try:
            fcntl.flock(self._f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            self._f.close()
            raise GroupLocked(f"token group lock held by another process: {self.path}") from e
        return self

    def __exit__(self, *exc):
        import fcntl

        fcntl.flock(self._f, fcntl.LOCK_UN)
        self._f.close()


class TokenBudget:
    """Daily budget for one OpenAI daily-token group. `used` is seeded from
    today's logged usage across all runs/ files tagged with the group."""

    def __init__(self, name: str, stop_at_tokens: int, reserve_per_call: int, used: int = 0):
        self.name, self.stop_at, self.reserve, self.used = name, stop_at_tokens, reserve_per_call, used
        self._lock = threading.Lock()

    def check(self) -> None:
        with self._lock:
            if self.used + self.reserve > self.stop_at:
                raise TokenBudgetExceeded(
                    f"group {self.name}: {self.used:,} tokens used today; stop at {self.stop_at:,} "
                    f"(reserve {self.reserve:,}/call)"
                )

    def add(self, tokens: int) -> None:
        with self._lock:
            self.used += int(tokens or 0)
