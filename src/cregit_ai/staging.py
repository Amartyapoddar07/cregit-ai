"""Safe pinned sparse snapshot cache for cregit-ai.

This module is deliberately local-only: it never runs a shell, never executes
candidate code, and only talks to the network through an explicit,
sanitized ``git`` argument vector targeting a fixed HTTPS GitHub remote built
from a validated ``owner/name`` repository identifier.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import Mapping, Protocol, Sequence

from filelock import FileLock

from .github import TreeEntry
from .models import Snapshot

MAX_SNAPSHOT_FILES = 64
MAX_SNAPSHOT_FILE_BYTES = 128 * 1024
MAX_SNAPSHOT_TOTAL_BYTES = 2 * 1024 * 1024

WARNING_UNSAFE_OR_OVERSIZED = "unsafe_or_oversized_entries_skipped"

_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_INDEX_KEY_RE = re.compile(r"^([1-9][0-9]*)/([0-9a-fA-F]{40})$")

_GIT_UNAVAILABLE_MESSAGE = (
    "git_unavailable: git is required for preparation but was not found."
)
_CLONE_FAILED_MESSAGE = "repository snapshot clone failed"
_SHA_MISMATCH_MESSAGE = "fetched commit does not match the pinned commit"
_SNAPSHOT_TOO_LARGE_MESSAGE = "repository snapshot exceeds the cache size limit"

_SAFE_ENV_KEYS = (
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TMPDIR",
    "TMP",
    "TEMP",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "USERPROFILE",
)

_SKIPPED_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "tests",
        "test",
        "spec",
        "specs",
        "__tests__",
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
        "third_party",
        "third-party",
        "target",
        ".next",
        "coverage",
        "site-packages",
    }
)

_MANIFEST_NAMES = frozenset(
    {
        "pyproject.toml",
        "package.json",
        "setup.py",
        "setup.cfg",
        "cargo.toml",
        "binding.gyp",
        "pipfile",
    }
)

_ENV_EXAMPLE_NAMES = frozenset(
    {
        ".env.example",
        ".env.sample",
        ".env.template",
        "env.example",
        "env.sample",
        "env.template",
    }
)

_DOC_SUFFIXES = frozenset(
    {"", ".md", ".markdown", ".rst", ".txt", ".adoc", ".asciidoc"}
)


class StagingError(Exception):
    """Base class for safe snapshot cache failures."""


class GitUnavailable(StagingError):
    """Raised when the git executable cannot be found or launched."""


class CloneError(StagingError):
    """Raised when fetching or validating a pinned snapshot fails."""


class SnapshotTooLarge(StagingError):
    """Raised when a single snapshot exceeds the cache byte budget."""


class GitRunner(Protocol):
    def run(
        self,
        args: Sequence[str],
        *,
        cwd: Path | None,
        timeout: float,
    ) -> subprocess.CompletedProcess[str]: ...


class _GitArgs(list[str]):
    """Argument vector that can carry stdin data to the subprocess runner."""

    def __init__(self, values: Sequence[str], *, stdin: str | None = None) -> None:
        super().__init__(values)
        self.stdin = stdin


def git_environment(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build an explicit allowlisted environment for untrusted git fetches."""

    source: Mapping[str, str] = os.environ if base is None else base
    env: dict[str, str] = {}
    for key in _SAFE_ENV_KEYS:
        value = source.get(key)
        if isinstance(value, str) and "\x00" not in value:
            env[key] = value

    env.update(
        {
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_LFS_SKIP_SMUDGE": "1",
            "GIT_ALLOW_PROTOCOL": "https",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
        }
    )
    return env


class SubprocessGitRunner:
    """Run explicit git argument vectors without a shell or inherited secrets."""

    def run(
        self,
        args: Sequence[str],
        *,
        cwd: Path | None,
        timeout: float,
    ) -> subprocess.CompletedProcess[str]:
        arg_list = list(args)
        stdin_data = getattr(args, "stdin", None)
        kwargs: dict[str, object] = {
            "cwd": str(cwd) if cwd is not None else None,
            "timeout": timeout,
            "capture_output": True,
            "text": True,
            "encoding": "utf-8",
            "errors": "strict",
            "shell": False,
            "check": False,
            "env": git_environment(),
        }
        if isinstance(stdin_data, str):
            kwargs["input"] = stdin_data
        else:
            kwargs["stdin"] = subprocess.DEVNULL
        try:
            return subprocess.run(arg_list, **kwargs)
        except FileNotFoundError:
            raise GitUnavailable(_GIT_UNAVAILABLE_MESSAGE) from None
        except subprocess.TimeoutExpired:
            raise CloneError("git command timed out") from None
        except (OSError, UnicodeError, ValueError):
            raise CloneError(_CLONE_FAILED_MESSAGE) from None


def _warn(warnings: list[str], code: str) -> None:
    if code not in warnings:
        warnings.append(code)


def _is_safe_rel_path(path: object) -> bool:
    if not isinstance(path, str) or not path:
        return False
    if path.startswith("/") or path.endswith("/") or "\\" in path:
        return False
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in path):
        return False
    return all(part not in {"", ".", ".."} for part in path.split("/"))


def _doc_name_matches(stem: str, ext: str, prefixes: tuple[str, ...]) -> bool:
    if ext not in _DOC_SUFFIXES:
        return False
    for prefix in prefixes:
        if stem == prefix:
            return True
        if stem.startswith(f"{prefix}-") or stem.startswith(f"{prefix}_"):
            return True
    return False


def _is_readme(name: str) -> bool:
    stem, ext = os.path.splitext(name)
    return _doc_name_matches(stem, ext, ("readme",))


def _is_license(name: str) -> bool:
    stem, ext = os.path.splitext(name)
    return _doc_name_matches(
        stem, ext, ("license", "licence", "copying", "notice", "unlicense")
    )


def _is_manifest(name: str) -> bool:
    if name in _MANIFEST_NAMES:
        return True
    return name.startswith("requirements") and name.endswith(".txt")


def _is_env_example(name: str) -> bool:
    if name in _ENV_EXAMPLE_NAMES:
        return True
    if name.startswith(".env.") and name.endswith((".example", ".sample", ".template")):
        return True
    return name.endswith((".env.example", ".env.sample", ".env.template"))


def _classify_snapshot_path(rel_path: str) -> int | None:
    parts = rel_path.split("/")
    if any(part.lower() in _SKIPPED_DIRS for part in parts[:-1]):
        return None
    name = parts[-1].lower()
    if _is_readme(name) or _is_license(name) or _is_manifest(name):
        return 0
    if _is_env_example(name):
        return 0
    if name.endswith(".py"):
        return 1
    return None


def select_snapshot_paths(
    entries: Sequence[TreeEntry],
    *,
    max_files: int,
    max_total_bytes: int,
) -> tuple[list[str], list[str]]:
    """Select a deterministic bounded set of safe regular files from a tree."""

    warnings: list[str] = []
    skipped = False
    candidates: list[tuple[int, str, int]] = []
    seen: set[str] = set()

    for entry in entries:
        if entry.mode not in {"100644", "100755"} or entry.kind != "file":
            skipped = True
            continue
        if (
            not isinstance(entry.size, int)
            or isinstance(entry.size, bool)
            or entry.size < 0
        ):
            skipped = True
            continue
        if not _is_safe_rel_path(entry.path):
            skipped = True
            continue
        if entry.path in seen:
            skipped = True
            continue
        priority = _classify_snapshot_path(entry.path)
        if priority is None:
            continue
        seen.add(entry.path)
        if entry.size > MAX_SNAPSHOT_FILE_BYTES:
            skipped = True
            continue
        candidates.append((priority, entry.path, entry.size))

    candidates.sort(key=lambda item: (item[0], item[1]))
    chosen: list[str] = []
    total_bytes = 0
    for _, path, size in candidates:
        if len(chosen) >= max_files or total_bytes + size > max_total_bytes:
            skipped = True
            continue
        chosen.append(path)
        total_bytes += size

    if skipped:
        _warn(warnings, WARNING_UNSAFE_OR_OVERSIZED)
    chosen.sort()
    return chosen, warnings


def _parse_ls_tree(output: str) -> list[TreeEntry]:
    entries: list[TreeEntry] = []
    if not output:
        return entries
    for record in output.split("\x00"):
        if not record:
            continue
        if "\t" not in record:
            raise CloneError("invalid git tree output")
        meta, path = record.split("\t", 1)
        fields = meta.split()
        if len(fields) not in {3, 4}:
            raise CloneError("invalid git tree output")
        mode, object_type, _object_id = fields[0], fields[1], fields[2]
        size_text = fields[3] if len(fields) == 4 else None
        if object_type == "blob":
            if size_text is None:
                # A partial clone lists metadata without fetching blobs. Sizes
                # are verified from the bounded sparse checkout before reading.
                size = 0
            else:
                try:
                    size = int(size_text)
                except ValueError:
                    raise CloneError("invalid git tree output") from None
                if size < 0:
                    raise CloneError("invalid git tree output")
            kind = "symlink" if mode == "120000" else "file"
        elif object_type == "commit":
            size = 0
            kind = "submodule"
        elif object_type == "tree":
            size = 0
            kind = "dir"
        else:
            size = 0
            kind = object_type
        entries.append(TreeEntry(path=path, size=size, mode=mode, kind=kind))
    return entries


def _read_regular_text(
    root: Path,
    rel_path: str,
    *,
    remaining_total: int,
) -> tuple[str | None, int]:
    if not _is_safe_rel_path(rel_path) or remaining_total <= 0:
        return None, 0
    try:
        root_resolved = root.resolve(strict=True)
    except OSError:
        return None, 0

    parts = rel_path.split("/")
    candidate = root
    for index, part in enumerate(parts):
        candidate = candidate / part
        try:
            info = os.lstat(candidate)
        except OSError:
            return None, 0
        if stat.S_ISLNK(info.st_mode):
            return None, 0
        if index < len(parts) - 1:
            if not stat.S_ISDIR(info.st_mode):
                return None, 0
        elif not stat.S_ISREG(info.st_mode):
            return None, 0

    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError):
        return None, 0
    if not resolved.is_relative_to(root_resolved):
        return None, 0

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(candidate, flags)
    except OSError:
        return None, 0
    try:
        with os.fdopen(descriptor, "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                return None, 0
            if info.st_size > MAX_SNAPSHOT_FILE_BYTES:
                return None, 0
            data = handle.read(MAX_SNAPSHOT_FILE_BYTES + 1)
    except OSError:
        return None, 0

    if len(data) > MAX_SNAPSHOT_FILE_BYTES or len(data) > remaining_total:
        return None, 0
    if b"\x00" in data:
        return None, 0
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None, 0
    return text, len(data)


def _read_snapshot_directory(
    directory: Path,
    commit_sha: str,
    paths: Sequence[str],
    stored_warnings: Sequence[str],
) -> Snapshot:
    warnings: list[str] = []
    for code in stored_warnings:
        if isinstance(code, str) and code:
            _warn(warnings, code)
    files: dict[str, str] = {}
    seen: set[str] = set()
    total_bytes = 0
    for rel_path in sorted(paths):
        if not isinstance(rel_path, str) or rel_path in seen:
            continue
        seen.add(rel_path)
        text, size = _read_regular_text(
            directory,
            rel_path,
            remaining_total=MAX_SNAPSHOT_TOTAL_BYTES - total_bytes,
        )
        if text is None:
            _warn(warnings, WARNING_UNSAFE_OR_OVERSIZED)
            continue
        files[rel_path] = text
        total_bytes += size
    return Snapshot(commit_sha=commit_sha, files=files, warnings=warnings)


def _tree_size(root: Path) -> int:
    total = 0
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as iterator:
                entries = list(iterator)
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_symlink():
                    continue
                if entry.is_dir(follow_symlinks=False):
                    stack.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    total += entry.stat(follow_symlinks=False).st_size
            except OSError:
                continue
    return total


def _remove_path(path: Path) -> None:
    try:
        if path.is_symlink() or path.is_file():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
    except OSError:
        pass


def _is_valid_index_entry(entry: object) -> bool:
    if not isinstance(entry, dict):
        return False
    size = entry.get("size")
    last_used = entry.get("last_used")
    paths = entry.get("paths")
    warnings = entry.get("warnings")
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        return False
    if not isinstance(last_used, int) or isinstance(last_used, bool) or last_used < 0:
        return False
    if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
        return False
    if not isinstance(warnings, list) or not all(
        isinstance(code, str) for code in warnings
    ):
        return False
    return True


class RepoSnapshotCache:
    """Store verified pinned snapshots under a byte budget with LRU eviction."""

    def __init__(
        self,
        root: Path,
        max_bytes: int,
        git: GitRunner,
        timeout: float = 30.0,
    ) -> None:
        self.root = Path(root)
        self.max_bytes = max_bytes
        self.git = git
        self.timeout = timeout
        self._repos_dir = self.root / "repos"
        self._index_path = self.root / "snapshot-index.json"
        self._lock_path = self.root / "snapshot-cache.lock"

    @staticmethod
    def _validate_inputs(repo_id: int, repo: str, sha: str) -> None:
        if (
            not isinstance(repo_id, int)
            or isinstance(repo_id, bool)
            or repo_id <= 0
        ):
            raise ValueError("invalid repository id")
        if not isinstance(repo, str) or not _REPO_RE.fullmatch(repo):
            raise ValueError("invalid repository name")
        owner, name = repo.split("/", 1)
        if owner in {".", ".."} or name in {".", ".."}:
            raise ValueError("invalid repository name")
        if not isinstance(sha, str) or not _SHA_RE.fullmatch(sha):
            raise ValueError("invalid commit sha")

    def _load_index(self) -> dict[str, object]:
        try:
            raw = self._index_path.read_text(encoding="utf-8")
        except OSError:
            return {"next_seq": 1, "entries": {}}
        try:
            payload = json.loads(raw)
        except (ValueError, TypeError):
            return {"next_seq": 1, "entries": {}}
        if not isinstance(payload, dict):
            return {"next_seq": 1, "entries": {}}
        raw_entries = payload.get("entries")
        raw_next = payload.get("next_seq")
        if not isinstance(raw_entries, dict):
            return {"next_seq": 1, "entries": {}}
        if (
            not isinstance(raw_next, int)
            or isinstance(raw_next, bool)
            or raw_next < 1
        ):
            raw_next = 1
        entries: dict[str, object] = {}
        max_seq = 0
        for key, entry in raw_entries.items():
            if not isinstance(key, str) or not _INDEX_KEY_RE.fullmatch(key):
                continue
            if not _is_valid_index_entry(entry):
                continue
            entries[key] = entry
            max_seq = max(max_seq, int(entry["last_used"]))
        return {"next_seq": max(raw_next, max_seq + 1), "entries": entries}

    def _write_index(self, index: dict[str, object]) -> None:
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            descriptor, temp_name = tempfile.mkstemp(
                prefix=".index-", suffix=".tmp", dir=str(self.root)
            )
        except OSError:
            raise CloneError(_CLONE_FAILED_MESSAGE) from None
        temp_path = Path(temp_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(index, handle, sort_keys=True, separators=(",", ":"))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, self._index_path)
        except OSError:
            try:
                temp_path.unlink()
            except OSError:
                pass
            raise CloneError(_CLONE_FAILED_MESSAGE) from None

    def _run_git(self, cwd: Path, args: Sequence[str]) -> str:
        try:
            result = self.git.run(args, cwd=cwd, timeout=self.timeout)
        except (GitUnavailable, CloneError, SnapshotTooLarge):
            raise
        except FileNotFoundError:
            raise GitUnavailable(_GIT_UNAVAILABLE_MESSAGE) from None
        except Exception:
            raise CloneError(_CLONE_FAILED_MESSAGE) from None
        if getattr(result, "returncode", 1) != 0:
            raise CloneError(_CLONE_FAILED_MESSAGE)
        stdout = getattr(result, "stdout", "")
        if not isinstance(stdout, str):
            raise CloneError(_CLONE_FAILED_MESSAGE)
        return stdout

    def _clone_into(
        self,
        workdir: Path,
        repo: str,
        sha: str,
    ) -> tuple[Snapshot, list[str], int]:
        remote_url = f"https://github.com/{repo}.git"
        self._run_git(workdir, ["git", "init"])
        self._run_git(workdir, ["git", "remote", "add", "origin", remote_url])
        self._run_git(
            workdir,
            [
                "git",
                "fetch",
                "--depth",
                "1",
                "--filter=blob:none",
                "--no-tags",
                "--no-recurse-submodules",
                "origin",
                sha,
            ],
        )
        fetched = self._run_git(workdir, ["git", "rev-parse", "FETCH_HEAD"]).strip()
        if fetched != sha or not _SHA_RE.fullmatch(fetched):
            raise CloneError(_SHA_MISMATCH_MESSAGE)

        # Do not pass -l: in a blob:none partial clone it forces Git to lazy
        # fetch every blob just to report its size. Candidate paths are chosen
        # from tree metadata, then file sizes are enforced while reading the
        # bounded sparse checkout below.
        tree_output = self._run_git(
            workdir, ["git", "ls-tree", "-r", "-z", "FETCH_HEAD"]
        )
        entries = _parse_ls_tree(tree_output)
        selected, selection_warnings = select_snapshot_paths(
            entries,
            max_files=MAX_SNAPSHOT_FILES,
            max_total_bytes=MAX_SNAPSHOT_TOTAL_BYTES,
        )
        sparse_input = "\n".join(selected) + ("\n" if selected else "")
        self._run_git(
            workdir,
            _GitArgs(
                ["git", "sparse-checkout", "set", "--no-cone", "--stdin"],
                stdin=sparse_input,
            ),
        )
        self._run_git(workdir, ["git", "checkout", "--detach", "FETCH_HEAD"])
        snapshot = _read_snapshot_directory(
            workdir, sha, selected, selection_warnings
        )
        return snapshot, selected, _tree_size(workdir)

    def _entry_path(self, key: str) -> Path | None:
        match = _INDEX_KEY_RE.fullmatch(key)
        if match is None:
            return None
        return self._repos_dir / match.group(1) / match.group(2)

    def _evict(self, index: dict[str, object], keep_key: str) -> None:
        entries = index["entries"]
        assert isinstance(entries, dict)
        total = sum(int(entry["size"]) for entry in entries.values())
        if total <= self.max_bytes:
            return
        victims = sorted(
            (
                (int(entry["last_used"]), key)
                for key, entry in entries.items()
                if key != keep_key
            ),
            key=lambda item: (item[0], item[1]),
        )
        for _, victim_key in victims:
            if total <= self.max_bytes:
                break
            victim_entry = entries.pop(victim_key)
            assert isinstance(victim_entry, dict)
            total -= int(victim_entry["size"])
            victim_path = self._entry_path(victim_key)
            if victim_path is not None:
                _remove_path(victim_path)

    def load(self, repo_id: int, repo: str, sha: str) -> Snapshot:
        """Return a verified pinned snapshot, cloning safely on a cache miss."""

        self._validate_inputs(repo_id, repo, sha)
        try:
            self.root.mkdir(parents=True, exist_ok=True)
        except OSError:
            raise CloneError(_CLONE_FAILED_MESSAGE) from None

        key = f"{repo_id}/{sha}"
        destination = self._repos_dir / str(repo_id) / sha

        with FileLock(str(self._lock_path)):
            index = self._load_index()
            entries = index["entries"]
            assert isinstance(entries, dict)
            existing = entries.get(key)
            if _is_valid_index_entry(existing) and destination.is_dir():
                assert isinstance(existing, dict)
                if int(existing["size"]) > self.max_bytes:
                    entries.pop(key, None)
                    _remove_path(destination)
                    self._write_index(index)
                    raise SnapshotTooLarge(_SNAPSHOT_TOO_LARGE_MESSAGE)
                snapshot = _read_snapshot_directory(
                    destination,
                    sha,
                    existing["paths"],
                    existing["warnings"],
                )
                sequence = int(index["next_seq"])
                index["next_seq"] = sequence + 1
                existing["last_used"] = sequence
                self._write_index(index)
                return snapshot

            if existing is not None:
                entries.pop(key, None)
            if destination.exists() or destination.is_symlink():
                _remove_path(destination)

            try:
                workdir = Path(
                    tempfile.mkdtemp(prefix=".tmp-", dir=str(self.root))
                )
            except OSError:
                raise CloneError(_CLONE_FAILED_MESSAGE) from None
            promoted = False
            try:
                try:
                    snapshot, selected_paths, size = self._clone_into(
                        workdir, repo, sha
                    )
                    if size > self.max_bytes:
                        raise SnapshotTooLarge(_SNAPSHOT_TOO_LARGE_MESSAGE)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if destination.exists() or destination.is_symlink():
                        _remove_path(destination)
                    os.replace(workdir, destination)
                    promoted = True
                except (GitUnavailable, CloneError, SnapshotTooLarge):
                    raise
                except FileNotFoundError:
                    raise GitUnavailable(_GIT_UNAVAILABLE_MESSAGE) from None
                except Exception:
                    raise CloneError(_CLONE_FAILED_MESSAGE) from None

                sequence = int(index["next_seq"])
                index["next_seq"] = sequence + 1
                entries[key] = {
                    "size": size,
                    "last_used": sequence,
                    "paths": selected_paths,
                    "warnings": list(snapshot.warnings),
                }
                self._evict(index, key)
                self._write_index(index)
                return snapshot
            finally:
                if not promoted:
                    shutil.rmtree(workdir, ignore_errors=True)


__all__ = [
    "CloneError",
    "GitRunner",
    "GitUnavailable",
    "MAX_SNAPSHOT_FILES",
    "MAX_SNAPSHOT_FILE_BYTES",
    "MAX_SNAPSHOT_TOTAL_BYTES",
    "RepoSnapshotCache",
    "SnapshotTooLarge",
    "StagingError",
    "SubprocessGitRunner",
    "WARNING_UNSAFE_OR_OVERSIZED",
    "git_environment",
    "select_snapshot_paths",
]
