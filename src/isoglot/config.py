"""Load config/models.yaml and the system prompt."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "models.yaml"


def main_checkout_root() -> Path:
    """The main checkout, even when this code runs from a git worktree. Raw runs, .env and
    held-out items live only there (parallel git worktrees)."""
    import subprocess

    try:
        out = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()  # fmt: skip
        return Path(out).resolve().parent
    except (OSError, subprocess.SubprocessError):
        return REPO_ROOT


MAIN_ROOT = main_checkout_root()
RUNS_DIR = MAIN_ROOT / "runs"


def is_gitignored(path: Path | str) -> bool:
    """True if git would ignore `path` in the main checkout. Paths outside the repo count
    as ignored (nothing there can be committed)."""
    import subprocess

    p = Path(path).resolve()
    if MAIN_ROOT not in p.parents and REPO_ROOT not in p.parents:
        return True
    root = REPO_ROOT if REPO_ROOT in p.parents else MAIN_ROOT  # the worktree is nested in main
    r = subprocess.run(["git", "check-ignore", "-q", str(p)], cwd=root, capture_output=True)
    return r.returncode == 0


@dataclass(frozen=True)
class ModelSpec:
    key: str  # registry key, e.g. "gpt-5.6-luna"
    provider: str  # openai | gemini | claude_cli | gemini_decisions | fake
    model_id: str
    family: str
    tier: str | None = None
    role: str | None = None
    version: str | None = None
    token_group: str | None = None
    temperature_default: float | None = None
    rate_limits: dict[str, float] = field(default_factory=dict)
    cutoff: float | None = None


@dataclass(frozen=True)
class TokenGroup:
    name: str
    daily_cap_tokens: int
    stop_at_tokens: int
    reserve_per_call: int


@dataclass(frozen=True)
class Config:
    study_models: dict[str, ModelSpec]
    judges: dict[str, ModelSpec]
    token_groups: dict[str, TokenGroup]
    providers: dict[str, dict[str, Any]]
    system_prompt: str  # "" = no system prompt (Dec 1 decision)
    system_prompt_status: str

    @property
    def system_prompt_sha256(self) -> str:
        return hashlib.sha256(self.system_prompt.encode("utf-8")).hexdigest()

    def daily_reset_tz(self, provider: str) -> str:
        base = "gemini" if provider.startswith("gemini") else provider
        return self.providers.get(base, {}).get("daily_reset_tz", "UTC")


def _spec(key: str, d: dict[str, Any]) -> ModelSpec:
    known = {f for f in ModelSpec.__dataclass_fields__} - {"key"}
    return ModelSpec(key=key, **{k: v for k, v in d.items() if k in known})


def load_config(path: Path | str = DEFAULT_CONFIG) -> Config:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = path.resolve().parents[1]
    groups = {
        name: TokenGroup(name=name, **g) for name, g in (raw.get("token_groups") or {}).items()
    }
    for g in groups.values():
        if not g.stop_at_tokens < g.daily_cap_tokens:
            raise ValueError(f"token group {g.name}: stop_at_tokens must be below the daily cap")
    sp = raw["system_prompt"]
    return Config(
        study_models={k: _spec(k, v) for k, v in raw["study_models"].items()},
        judges={k: _spec(k, v) for k, v in raw["judges"].items()},
        token_groups=groups,
        providers=raw.get("providers") or {},
        system_prompt=(root / sp["path"]).read_text(encoding="utf-8") if sp.get("path") else (sp.get("text") or ""),
        system_prompt_status=sp.get("status", "draft"),
    )
