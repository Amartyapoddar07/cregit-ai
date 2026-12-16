"""Bounded, read-only local workspace profiler for cregit-ai."""

from __future__ import annotations

import os
import stat
from pathlib import Path

from .manifests import is_manifest_path, parse_manifest
from .models import ManifestSummary, WorkspaceProfile

WARNING_SYMLINKS_SKIPPED = "symlinks_skipped"
WARNING_FILE_LIMIT_REACHED = "file_limit_reached"
WARNING_OVERSIZED_MANIFEST = "oversized_manifest"
WARNING_BINARY_MANIFEST = "binary_manifest"
WARNING_NON_UTF8_MANIFEST = "non_utf8_manifest"
WARNING_UNREADABLE_ENTRY = "unreadable_entry"
WARNING_UNREADABLE_MANIFEST = "unreadable_manifest"

_SKIP_DIR_NAMES = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        ".venv",
        "venv",
        "env",
        ".tox",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".cache",
        "dist",
        "build",
        "vendor",
        "target",
        ".next",
        "coverage",
    }
)


class InvalidWorkspaceRoot(ValueError):
    """Raised when profile_workspace is not given an existing directory."""


def _warn(warnings: list[str], code: str) -> None:
    if code not in warnings:
        warnings.append(code)


def _top_level_dirs(root: Path) -> list[str]:
    names: list[str] = []
    try:
        with os.scandir(root) as entries:
            for entry in entries:
                if entry.name in _SKIP_DIR_NAMES:
                    continue
                try:
                    if entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        names.append(entry.name)
                except OSError:
                    continue
    except OSError:
        return []
    names.sort()
    return names


def _read_manifest(
    file_path: Path,
    rel_path: str,
    *,
    max_manifest_bytes: int,
    warnings: list[str],
) -> ManifestSummary | None:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(file_path, flags)
    except OSError:
        _warn(warnings, WARNING_UNREADABLE_MANIFEST)
        return None
    try:
        with os.fdopen(descriptor, "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                _warn(warnings, WARNING_UNREADABLE_MANIFEST)
                return None
            if info.st_size > max_manifest_bytes:
                _warn(warnings, WARNING_OVERSIZED_MANIFEST)
                return None
            data = handle.read(max_manifest_bytes)
    except OSError:
        _warn(warnings, WARNING_UNREADABLE_MANIFEST)
        return None

    if b"\x00" in data:
        _warn(warnings, WARNING_BINARY_MANIFEST)
        return None
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        _warn(warnings, WARNING_NON_UTF8_MANIFEST)
        return None
    return parse_manifest(rel_path, text)


def profile_workspace(
    root: Path,
    *,
    max_files: int = 500,
    max_manifest_bytes: int = 262144,
) -> WorkspaceProfile:
    """Profile *root* read-only with deterministic, bounded traversal.

    Skips vendor/build/cache directories, never follows symlinks, visits at most
    ``max_files`` regular files, and reads at most ``max_manifest_bytes`` from
    each manifest. Raises :class:`InvalidWorkspaceRoot` when *root* is not an
    existing directory.
    """

    root_path = Path(root)
    try:
        exists_as_directory = root_path.is_dir()
    except OSError:
        exists_as_directory = False
    if not exists_as_directory:
        raise InvalidWorkspaceRoot("root must be an existing directory")

    top_level_dirs = _top_level_dirs(root_path)
    warnings: list[str] = []
    manifests: list[ManifestSummary] = []
    visited_files = 0
    stack: list[tuple[Path, str]] = [(root_path, "")]

    while stack:
        current_dir, rel_dir = stack.pop()
        try:
            with os.scandir(current_dir) as iterator:
                entries = sorted(iterator, key=lambda item: item.name)
        except OSError:
            _warn(warnings, WARNING_UNREADABLE_ENTRY)
            continue

        child_dirs: list[tuple[Path, str]] = []
        limit_reached = False
        for entry in entries:
            try:
                if entry.is_symlink():
                    _warn(warnings, WARNING_SYMLINKS_SKIPPED)
                    continue
                if entry.is_dir(follow_symlinks=False):
                    if entry.name in _SKIP_DIR_NAMES:
                        continue
                    child_rel = f"{rel_dir}/{entry.name}" if rel_dir else entry.name
                    child_dirs.append((Path(entry.path), child_rel))
                    continue
                if not entry.is_file(follow_symlinks=False):
                    continue
            except OSError:
                _warn(warnings, WARNING_UNREADABLE_ENTRY)
                continue

            if visited_files >= max_files:
                limit_reached = True
                break
            visited_files += 1
            rel_path = f"{rel_dir}/{entry.name}" if rel_dir else entry.name
            if not is_manifest_path(rel_path):
                continue
            summary = _read_manifest(
                Path(entry.path),
                rel_path,
                max_manifest_bytes=max_manifest_bytes,
                warnings=warnings,
            )
            if summary is not None:
                manifests.append(summary)

        if limit_reached:
            _warn(warnings, WARNING_FILE_LIMIT_REACHED)
            break
        for child in reversed(child_dirs):
            stack.append(child)

    manifests.sort(key=lambda manifest: manifest.path)
    for manifest in manifests:
        for code in manifest.warnings:
            _warn(warnings, code)

    return WorkspaceProfile(
        root=root_path,
        manifests=manifests,
        top_level_dirs=top_level_dirs,
        warnings=warnings,
    )


__all__ = [
    "InvalidWorkspaceRoot",
    "WARNING_BINARY_MANIFEST",
    "WARNING_FILE_LIMIT_REACHED",
    "WARNING_NON_UTF8_MANIFEST",
    "WARNING_OVERSIZED_MANIFEST",
    "WARNING_SYMLINKS_SKIPPED",
    "WARNING_UNREADABLE_ENTRY",
    "WARNING_UNREADABLE_MANIFEST",
    "profile_workspace",
]
