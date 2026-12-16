"""Runtime configuration for cregit-ai."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from .models import validate_queries

DEFAULT_CACHE_MAX_BYTES = 512 * 1024 * 1024
DEFAULT_CANDIDATE_TTL_SECONDS = 86400


@dataclass(frozen=True)
class Settings:
    cache_root: Path
    github_token: str | None
    clone_max_bytes: int
    candidate_ttl_seconds: int
    max_http_requests: int = 12
    operation_timeout_seconds: float = 15.0
    request_timeout_seconds: float = 10.0
    git_timeout_seconds: float = 30.0


def _cache_root(env: Mapping[str, str]) -> Path:
    cache_dir = env.get("CREGIT_CACHE_DIR")
    if cache_dir:
        return Path(cache_dir)
    xdg_cache = env.get("XDG_CACHE_HOME")
    if xdg_cache:
        return Path(xdg_cache) / "cregit-ai"
    home = env.get("HOME")
    base = Path(home) if home else Path.home()
    return base / ".cache" / "cregit-ai"


def _clone_max_bytes(env: Mapping[str, str]) -> int:
    raw = env.get("CREGIT_CACHE_MAX_BYTES")
    if raw is None:
        return DEFAULT_CACHE_MAX_BYTES
    try:
        value = int(raw)
    except ValueError:
        raise ValueError("CREGIT_CACHE_MAX_BYTES must be a positive integer") from None
    if value <= 0:
        raise ValueError("CREGIT_CACHE_MAX_BYTES must be a positive integer")
    return value


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    source = os.environ if env is None else env
    token = source.get("GITHUB_TOKEN") or None
    return Settings(
        cache_root=_cache_root(source),
        github_token=token,
        clone_max_bytes=_clone_max_bytes(source),
        candidate_ttl_seconds=DEFAULT_CANDIDATE_TTL_SECONDS,
    )


__all__ = ["Settings", "load_settings", "validate_queries"]
