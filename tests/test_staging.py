from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from cregit_ai.github import TreeEntry
from cregit_ai.models import Snapshot
from cregit_ai.staging import (
    CloneError,
    GitUnavailable,
    RepoSnapshotCache,
    SnapshotTooLarge,
    SubprocessGitRunner,
    git_environment,
    select_snapshot_paths,
)

SHA_A = "a" * 40
SHA_B = "b" * 40
SHA_C = "c" * 40
MAX_TOTAL = 2 * 1024 * 1024


def _ls_tree_output(entries: list[TreeEntry], *, long: bool = False) -> str:
    chunks: list[str] = []
    for entry in entries:
        if entry.kind in {"file", "symlink"}:
            object_type = "blob"
            size = f" {entry.size:>7}" if long else ""
        elif entry.kind == "submodule":
            object_type = "commit"
            size = "       -" if long else ""
        else:
            object_type = "tree"
            size = "       -" if long else ""
        chunks.append(
            f"{entry.mode} {object_type} {'0' * 40}{size}\t{entry.path}\x00"
        )
    return "".join(chunks)


class FakeGitRunner:
    """Records git invocations and materializes fixture files on checkout."""

    def __init__(
        self,
        tree: list[TreeEntry],
        fixtures: dict[str, str | bytes | tuple[str, str]] | None = None,
        *,
        sha: str = SHA_A,
        rev_parse_sha: str | None = None,
        fail_commands: set[str] | None = None,
        stderr: str = "",
        raise_on: str | None = None,
        raise_exc: Exception | None = None,
    ) -> None:
        self.tree = tree
        self.fixtures = fixtures or {}
        self.sha = sha
        self.rev_parse_sha = rev_parse_sha
        self.fail_commands = fail_commands or set()
        self.stderr = stderr
        self.raise_on = raise_on
        self.raise_exc = raise_exc
        self.calls: list[tuple[list[str], Path | None, float]] = []
        self.sparse_inputs: list[str] = []
        self._pending_paths: list[str] = []

    def run(
        self, args, *, cwd: Path | None, timeout: float
    ) -> subprocess.CompletedProcess[str]:
        arg_list = [str(item) for item in args]
        stdin = getattr(args, "stdin", None)
        self.calls.append((arg_list, cwd, timeout))
        command = arg_list[1] if len(arg_list) > 1 else ""
        if self.raise_on == command:
            assert self.raise_exc is not None
            raise self.raise_exc
        if command in self.fail_commands:
            return subprocess.CompletedProcess(arg_list, 128, "", self.stderr)

        stdout = ""
        if command == "rev-parse":
            stdout = f"{self.rev_parse_sha or self.sha}\n"
        elif command == "ls-tree":
            stdout = _ls_tree_output(self.tree, long="-l" in arg_list)
        elif command == "sparse-checkout":
            text = stdin or ""
            self.sparse_inputs.append(text)
            self._pending_paths = [line for line in text.splitlines() if line]
        elif command == "checkout":
            self._materialize(Path(cwd))
        return subprocess.CompletedProcess(arg_list, 0, stdout, "")

    def _materialize(self, cwd: Path) -> None:
        for rel_path in self._pending_paths:
            if rel_path not in self.fixtures:
                continue
            fixture = self.fixtures[rel_path]
            target = cwd.joinpath(*rel_path.split("/"))
            target.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(fixture, tuple):
                kind, link_target = fixture
                assert kind == "symlink"
                if target.exists() or target.is_symlink():
                    target.unlink()
                os.symlink(link_target, target)
            elif isinstance(fixture, str):
                target.write_bytes(fixture.encode("utf-8"))
            else:
                target.write_bytes(fixture)


def _single_file_cache(
    root: Path,
    *,
    repo_id: int,
    sha: str,
    content: bytes,
    max_bytes: int = 1024 * 1024,
    timeout: float = 30.0,
) -> tuple[RepoSnapshotCache, FakeGitRunner]:
    tree = [TreeEntry("README.md", len(content), "100644", "file")]
    fake = FakeGitRunner(tree, {"README.md": content}, sha=sha)
    cache = RepoSnapshotCache(root, max_bytes, fake, timeout=timeout)
    return cache, fake


def test_symlinks_traversal_and_oversized_entries_are_not_selected():
    tree = [
        TreeEntry("README.md", 10, "100644", "file"),
        TreeEntry("link", 4, "120000", "symlink"),
        TreeEntry("../escape.py", 4, "100644", "file"),
        TreeEntry("huge.py", 999_999, "100644", "file"),
    ]
    selected, warnings = select_snapshot_paths(tree, max_files=20, max_total_bytes=1000)
    assert selected == ["README.md"]
    assert "unsafe_or_oversized_entries_skipped" in warnings


def test_git_environment_contains_no_github_token():
    env = git_environment(
        {"PATH": "/usr/bin", "GITHUB_TOKEN": "secret", "HOME": "/home/u"}
    )
    assert "GITHUB_TOKEN" not in env
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert env["GIT_LFS_SKIP_SMUDGE"] == "1"


def test_git_environment_is_allowlisted_and_defaults_to_safe_minimal_set(
    monkeypatch,
):
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setenv("HOME", "/home/u")
    monkeypatch.setenv("LANG", "C.UTF-8")
    monkeypatch.setenv("GITHUB_TOKEN", "top-secret-token")
    monkeypatch.setenv("SSH_AUTH_SOCK", "/tmp/agent.sock")
    monkeypatch.setenv("GIT_ASKPASS", "/tmp/askpass")
    monkeypatch.setenv("GIT_SSH_COMMAND", "ssh -o StrictHostKeyChecking=no")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")

    env = git_environment()

    assert env["PATH"] == "/usr/bin"
    assert env["HOME"] == "/home/u"
    assert env["LANG"] == "C.UTF-8"
    for forbidden in (
        "GITHUB_TOKEN",
        "SSH_AUTH_SOCK",
        "GIT_ASKPASS",
        "GIT_SSH_COMMAND",
        "GIT_CONFIG_COUNT",
    ):
        assert forbidden not in env
    assert env["GIT_ALLOW_PROTOCOL"] == "https"
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert env["GIT_LFS_SKIP_SMUDGE"] == "1"
    assert env["GIT_CONFIG_NOSYSTEM"] == "1"
    assert env["GIT_CONFIG_GLOBAL"] == os.devnull

    explicit = git_environment(
        {
            "PATH": "/bin",
            "HOME": "/home/u",
            "GITHUB_TOKEN": "secret",
            "GIT_ASKPASS": "/bin/evil",
            "SSH_ASKPASS": "/bin/evil",
            "GIT_CONFIG_PARAMETERS": "credential.helper=store",
        }
    )
    for forbidden in (
        "GITHUB_TOKEN",
        "GIT_ASKPASS",
        "SSH_ASKPASS",
        "GIT_CONFIG_PARAMETERS",
    ):
        assert forbidden not in explicit


def test_select_snapshot_paths_includes_allowed_files_and_skips_unsupported():
    entries = [
        TreeEntry("README.md", 10, "100644", "file"),
        TreeEntry("LICENSE", 5, "100644", "file"),
        TreeEntry("pyproject.toml", 20, "100644", "file"),
        TreeEntry("package.json", 20, "100644", "file"),
        TreeEntry("requirements.txt", 20, "100644", "file"),
        TreeEntry("requirements-dev.txt", 20, "100644", "file"),
        TreeEntry(".env.example", 5, "100644", "file"),
        TreeEntry(".env", 5, "100644", "file"),
        TreeEntry("Cargo.toml", 10, "100644", "file"),
        TreeEntry("binding.gyp", 10, "100644", "file"),
        TreeEntry("setup.py", 10, "100644", "file"),
        TreeEntry("src/app.py", 20, "100755", "file"),
        TreeEntry("src/ok.py", 20, "100644", "file"),
        TreeEntry("tests/test_app.py", 20, "100644", "file"),
        TreeEntry("node_modules/pkg/index.py", 20, "100644", "file"),
        TreeEntry(".venv/lib/x.py", 20, "100644", "file"),
        TreeEntry("vendor/lib/x.py", 20, "100644", "file"),
        TreeEntry("build/x.py", 20, "100644", "file"),
        TreeEntry("dist/x.py", 20, "100644", "file"),
        TreeEntry("image.png", 20, "100644", "file"),
        TreeEntry("script.sh", 20, "100644", "file"),
        TreeEntry("src\\bad.py", 20, "100644", "file"),
        TreeEntry("/abs.py", 20, "100644", "file"),
        TreeEntry("src/bad\x00.py", 20, "100644", "file"),
        TreeEntry("src/link.py", 20, "120000", "symlink"),
        TreeEntry("sub", 20, "160000", "submodule"),
        TreeEntry("dir", 20, "040000", "dir"),
    ]
    selected, warnings = select_snapshot_paths(
        entries, max_files=64, max_total_bytes=MAX_TOTAL
    )
    assert selected == sorted(
        [
            "README.md",
            "LICENSE",
            "pyproject.toml",
            "package.json",
            "requirements.txt",
            "requirements-dev.txt",
            ".env.example",
            "Cargo.toml",
            "binding.gyp",
            "setup.py",
            "src/app.py",
            "src/ok.py",
        ]
    )
    assert warnings == ["unsafe_or_oversized_entries_skipped"]


def test_select_snapshot_paths_ignores_irrelevant_ordinary_files_without_warning():
    entries = [
        TreeEntry("README.md", 10, "100644", "file"),
        TreeEntry("image.png", 20, "100644", "file"),
        TreeEntry("script.sh", 20, "100644", "file"),
        TreeEntry(".env", 20, "100644", "file"),
        TreeEntry("src/app.ts", 20, "100644", "file"),
        TreeEntry("docs/guide.md", 20, "100644", "file"),
    ]
    selected, warnings = select_snapshot_paths(
        entries, max_files=64, max_total_bytes=MAX_TOTAL
    )
    assert selected == ["README.md"]
    assert warnings == []

    irrelevant_only, irrelevant_warnings = select_snapshot_paths(
        [
            TreeEntry("image.png", 20, "100644", "file"),
            TreeEntry("script.sh", 20, "100644", "file"),
            TreeEntry(".env", 20, "100644", "file"),
            TreeEntry("src/app.ts", 20, "100644", "file"),
        ],
        max_files=64,
        max_total_bytes=MAX_TOTAL,
    )
    assert irrelevant_only == []
    assert irrelevant_warnings == []


@pytest.mark.parametrize(
    ("entries", "kwargs"),
    [
        (
            [TreeEntry("../escape.py", 4, "100644", "file")],
            {"max_files": 64, "max_total_bytes": MAX_TOTAL},
        ),
        (
            [TreeEntry("link.py", 4, "120000", "symlink")],
            {"max_files": 64, "max_total_bytes": MAX_TOTAL},
        ),
        (
            [TreeEntry("sub", 0, "160000", "submodule")],
            {"max_files": 64, "max_total_bytes": MAX_TOTAL},
        ),
        (
            [TreeEntry("dir", 0, "040000", "dir")],
            {"max_files": 64, "max_total_bytes": MAX_TOTAL},
        ),
        (
            [TreeEntry("bad.py", -1, "100644", "file")],
            {"max_files": 64, "max_total_bytes": MAX_TOTAL},
        ),
        (
            [TreeEntry("huge.py", 128 * 1024 + 1, "100644", "file")],
            {"max_files": 64, "max_total_bytes": MAX_TOTAL},
        ),
        (
            [
                TreeEntry("a.py", 10, "100644", "file"),
                TreeEntry("a.py", 10, "100644", "file"),
            ],
            {"max_files": 64, "max_total_bytes": MAX_TOTAL},
        ),
        (
            [
                TreeEntry("a.py", 10, "100644", "file"),
                TreeEntry("b.py", 10, "100644", "file"),
            ],
            {"max_files": 1, "max_total_bytes": MAX_TOTAL},
        ),
        (
            [
                TreeEntry("a.py", 60, "100644", "file"),
                TreeEntry("b.py", 60, "100644", "file"),
            ],
            {"max_files": 10, "max_total_bytes": 100},
        ),
    ],
)
def test_select_snapshot_paths_warns_on_anomalous_oversized_or_truncated_entries(
    entries, kwargs
):
    _, warnings = select_snapshot_paths(entries, **kwargs)
    assert warnings == ["unsafe_or_oversized_entries_skipped"]


def test_select_snapshot_paths_enforces_caps_without_duplicates():
    entries = [
        TreeEntry("b.py", 10, "100644", "file"),
        TreeEntry("a.py", 10, "100644", "file"),
        TreeEntry("c.py", 10, "100644", "file"),
        TreeEntry("README.md", 10, "100644", "file"),
        TreeEntry("README.md", 10, "100644", "file"),
        TreeEntry("oversized.py", 128 * 1024 + 1, "100644", "file"),
    ]
    selected, warnings = select_snapshot_paths(
        entries, max_files=2, max_total_bytes=100_000
    )
    assert selected == ["README.md", "a.py"]
    assert warnings == ["unsafe_or_oversized_entries_skipped"]

    entries = [
        TreeEntry("a.py", 60, "100644", "file"),
        TreeEntry("b.py", 60, "100644", "file"),
        TreeEntry("c.py", 30, "100644", "file"),
    ]
    selected, warnings = select_snapshot_paths(
        entries, max_files=10, max_total_bytes=100
    )
    assert selected == ["a.py", "c.py"]
    assert warnings == ["unsafe_or_oversized_entries_skipped"]


def test_load_clones_fixed_https_remote_fetches_exact_sha_and_sparse_paths(
    tmp_path, capsys
):
    tree = [
        TreeEntry("README.md", 6, "100644", "file"),
        TreeEntry("src/app.py", 13, "100644", "file"),
        TreeEntry(".env", 20, "100644", "file"),
        TreeEntry("link.py", 4, "120000", "symlink"),
    ]
    fixtures = {
        "README.md": "hello\n",
        "src/app.py": "print('ok')\n",
        ".env": "GITHUB_TOKEN=secret\n",
        "link.py": ("symlink", "/etc/passwd"),
    }
    fake = FakeGitRunner(tree, fixtures, sha=SHA_A)
    cache = RepoSnapshotCache(tmp_path / "cache", 1024 * 1024, fake, timeout=12.5)

    snapshot = cache.load(7, "Example/Project", SHA_A)

    assert snapshot == Snapshot(
        commit_sha=SHA_A,
        files={"README.md": "hello\n", "src/app.py": "print('ok')\n"},
        warnings=["unsafe_or_oversized_entries_skipped"],
    )
    assert capsys.readouterr().out == ""

    calls = fake.calls
    args_list = [args for args, _, _ in calls]
    assert all(args[0] == "git" for args in args_list)
    assert all(timeout == 12.5 for _, _, timeout in calls)
    assert all(cwd is not None and str(tmp_path) in str(cwd) for _, cwd, _ in calls)

    remote_calls = [args for args in args_list if "remote" in args]
    assert remote_calls == [
        ["git", "remote", "add", "origin", "https://github.com/Example/Project.git"]
    ]

    fetch_args = next(args for args in args_list if "fetch" in args)
    assert "--depth" in fetch_args
    assert fetch_args[fetch_args.index("--depth") + 1] == "1"
    assert "--filter=blob:none" in fetch_args
    assert "--no-tags" in fetch_args
    assert "--no-recurse-submodules" in fetch_args
    assert "--recurse-submodules" not in fetch_args
    assert fetch_args[-2:] == ["origin", SHA_A]

    ls_tree_args = next(args for args in args_list if "ls-tree" in args)
    for flag in ("-r", "-z"):
        assert flag in ls_tree_args
    assert "-l" not in ls_tree_args
    assert ls_tree_args[-1] == "FETCH_HEAD"

    sparse_args = next(args for args in args_list if "sparse-checkout" in args)
    assert sparse_args == [
        "git",
        "sparse-checkout",
        "set",
        "--no-cone",
        "--stdin",
    ]
    assert fake.sparse_inputs[-1] == "README.md\nsrc/app.py\n"

    checkout_args = next(args for args in args_list if "checkout" in args)
    assert checkout_args == ["git", "checkout", "--detach", "FETCH_HEAD"]

    flattened = " ".join(item for args in args_list for item in args)
    assert "secret" not in flattened.lower()
    assert "http://" not in flattened.lower()
    assert ".env" not in fake.sparse_inputs[-1]


def test_cache_hit_reuses_snapshot_updates_lru_and_uses_lock(tmp_path, monkeypatch):
    root = tmp_path / "cache"
    cache, fake = _single_file_cache(
        root, repo_id=1, sha=SHA_A, content=b"A" * 40, max_bytes=100
    )
    events: list[str] = []
    import cregit_ai.staging as staging_module

    real_lock = staging_module.FileLock

    class WrappedLock:
        def __init__(self, path, *args, **kwargs):
            events.append("init")
            self._inner = real_lock(path, *args, **kwargs)

        def __enter__(self):
            events.append("enter")
            return self._inner.__enter__()

        def __exit__(self, exc_type, exc, tb):
            events.append("exit")
            return self._inner.__exit__(exc_type, exc, tb)

    monkeypatch.setattr(staging_module, "FileLock", WrappedLock)

    first = cache.load(1, "Example/Project", SHA_A)
    call_count = len(fake.calls)
    second = cache.load(1, "Example/Project", SHA_A)

    assert second == first
    assert second.files == {"README.md": "A" * 40}
    assert len(fake.calls) == call_count
    assert events.count("enter") == 2
    assert events.count("exit") == 2
    assert events.count("init") == 2


def test_exceeding_total_limit_evicts_least_recently_used_snapshot(tmp_path):
    root = tmp_path / "cache"
    cache_a, fake_a = _single_file_cache(
        root, repo_id=1, sha=SHA_A, content=b"A" * 40, max_bytes=100
    )
    cache_b, fake_b = _single_file_cache(
        root, repo_id=2, sha=SHA_B, content=b"B" * 40, max_bytes=100
    )
    cache_c, fake_c = _single_file_cache(
        root, repo_id=3, sha=SHA_C, content=b"C" * 40, max_bytes=100
    )
    # All three caches share the same root/limit and their fake trees.
    cache_a.load(1, "Example/A", SHA_A)
    cache_b.load(2, "Example/B", SHA_B)
    # Refresh A so B becomes least-recently-used.
    cache_a.load(1, "Example/A", SHA_A)
    assert len(fake_a.calls) == 7
    assert len(fake_b.calls) == 7

    cache_c.load(3, "Example/C", SHA_C)

    repos = root / "repos"
    assert (repos / "1" / SHA_A).is_dir()
    assert not (repos / "2" / SHA_B).exists()
    assert (repos / "3" / SHA_C).is_dir()
    assert len(fake_c.calls) == 7


def test_single_over_limit_snapshot_is_removed_and_raises_snapshot_too_large(
    tmp_path,
):
    root = tmp_path / "cache"
    cache, _ = _single_file_cache(
        root, repo_id=5, sha=SHA_A, content=b"X" * 50, max_bytes=10
    )

    with pytest.raises(SnapshotTooLarge) as excinfo:
        cache.load(5, "Example/TooBig", SHA_A)

    assert "secret" not in str(excinfo.value).lower()
    assert not (root / "repos" / "5" / SHA_A).exists()
    leftovers = [
        path
        for path in root.rglob("*")
        if path.name.startswith(".tmp-") or path.name.endswith(".tmp")
    ]
    assert leftovers == []


def test_cached_snapshot_over_lowered_limit_is_removed_and_raises(tmp_path):
    root = tmp_path / "cache"
    cache, _ = _single_file_cache(
        root, repo_id=4, sha=SHA_A, content=b"A" * 40, max_bytes=100
    )
    cache.load(4, "Example/Project", SHA_A)
    destination = root / "repos" / "4" / SHA_A
    assert destination.is_dir()

    fake = FakeGitRunner([], {})
    smaller = RepoSnapshotCache(root, 10, fake)
    with pytest.raises(SnapshotTooLarge):
        smaller.load(4, "Example/Project", SHA_A)

    assert not destination.exists()
    assert fake.calls == []


def test_sha_mismatch_aborts_and_does_not_promote(tmp_path):
    root = tmp_path / "cache"
    tree = [TreeEntry("README.md", 5, "100644", "file")]
    fake = FakeGitRunner(
        tree,
        {"README.md": "hello"},
        sha=SHA_A,
        rev_parse_sha=SHA_B,
    )
    cache = RepoSnapshotCache(root, 1024 * 1024, fake)

    with pytest.raises(CloneError):
        cache.load(7, "Example/Project", SHA_A)

    assert not (root / "repos" / "7" / SHA_A).exists()
    assert not any("checkout" in args for args, _, _ in fake.calls)
    assert not any("ls-tree" in args for args, _, _ in fake.calls)
    leftovers = [
        path
        for path in root.rglob("*")
        if path.name.startswith(".tmp-") or path.name.endswith(".tmp")
    ]
    assert leftovers == []


def test_clone_failures_map_to_safe_clone_error_without_leaking_token(tmp_path):
    root = tmp_path / "cache"
    tree = [TreeEntry("README.md", 5, "100644", "file")]
    fake = FakeGitRunner(
        tree,
        {"README.md": "hello"},
        fail_commands={"fetch"},
        stderr="fatal: token secret-token-xyz rejected",
    )
    cache = RepoSnapshotCache(root, 1024 * 1024, fake)

    with pytest.raises(CloneError) as excinfo:
        cache.load(7, "Example/Project", SHA_A)

    message = str(excinfo.value)
    assert "secret-token-xyz" not in message
    assert "fatal:" not in message
    assert not (root / "repos" / "7" / SHA_A).exists()

    fake_exc = FakeGitRunner(
        tree,
        {"README.md": "hello"},
        raise_on="init",
        raise_exc=RuntimeError("secret-token-xyz"),
    )
    second_cache = RepoSnapshotCache(root, 1024 * 1024, fake_exc)
    with pytest.raises(CloneError) as excinfo2:
        second_cache.load(7, "Example/Project", SHA_A)
    assert "secret-token-xyz" not in str(excinfo2.value)


def test_missing_git_maps_to_git_unavailable(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "secret-token-xyz")

    def missing_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", missing_git)
    root = tmp_path / "cache"
    cache = RepoSnapshotCache(root, 1024 * 1024, SubprocessGitRunner())

    with pytest.raises(GitUnavailable) as excinfo:
        cache.load(7, "Example/Project", SHA_A)

    message = str(excinfo.value)
    assert "git is required for preparation but was not found" in message
    assert "secret-token-xyz" not in message
    assert not (root / "repos" / "7" / SHA_A).exists()


def test_symlink_binary_and_non_utf8_files_are_never_returned(tmp_path):
    outside = tmp_path / "outside-secret.txt"
    outside.write_text("SECRET", encoding="utf-8")
    root = tmp_path / "cache"
    tree = [
        TreeEntry("README.md", 5, "100644", "file"),
        TreeEntry("link.py", 100, "100644", "file"),
        TreeEntry("binary.py", 9, "100644", "file"),
        TreeEntry("invalid.py", 4, "100644", "file"),
        TreeEntry("good.py", 5, "100644", "file"),
    ]
    fixtures = {
        "README.md": "hello",
        "link.py": ("symlink", str(outside)),
        "binary.py": b"abc\x00def\x00",
        "invalid.py": b"\xff\xfe\xfd\x80",
        "good.py": "print",
    }
    fake = FakeGitRunner(tree, fixtures, sha=SHA_A)
    cache = RepoSnapshotCache(root, 1024 * 1024, fake)

    snapshot = cache.load(7, "Example/Project", SHA_A)

    assert snapshot.files == {"README.md": "hello", "good.py": "print"}
    assert "SECRET" not in "".join(snapshot.files.values())
    assert "unsafe_or_oversized_entries_skipped" in snapshot.warnings


def test_oversized_file_is_skipped_after_sparse_checkout(tmp_path):
    root = tmp_path / "cache"
    tree = [
        TreeEntry("README.md", 0, "100644", "file"),
        TreeEntry("huge.py", 0, "100644", "file"),
    ]
    fake = FakeGitRunner(
        tree,
        {"README.md": "ok", "huge.py": "x" * (128 * 1024 + 1)},
        sha=SHA_A,
    )
    cache = RepoSnapshotCache(root, 1024 * 1024, fake)

    snapshot = cache.load(7, "Example/Project", SHA_A)

    assert snapshot.files == {"README.md": "ok"}
    assert "unsafe_or_oversized_entries_skipped" in snapshot.warnings


def test_invalid_repo_id_repo_or_sha_is_rejected_before_git_runs(tmp_path):
    root = tmp_path / "cache"
    fake = FakeGitRunner([], {}, sha=SHA_A)
    cache = RepoSnapshotCache(root, 1024, fake)

    for repo_id, repo, sha in (
        (0, "Example/Project", SHA_A),
        (-1, "Example/Project", SHA_A),
        (True, "Example/Project", SHA_A),
        (7, "Example", SHA_A),
        (7, "Example/Project/Extra", SHA_A),
        (7, "https://github.com/Example/Project", SHA_A),
        (7, "Example/../Project", SHA_A),
        (7, "Example/Project", "short"),
        (7, "Example/Project", "z" * 40),
        (7, "Example/Project", "main"),
    ):
        with pytest.raises(ValueError):
            cache.load(repo_id, repo, sha)

    assert fake.calls == []


def test_index_and_snapshot_directory_promotion_are_atomic(tmp_path, monkeypatch):
    import cregit_ai.staging as staging_module

    root = tmp_path / "cache"
    cache, fake = _single_file_cache(
        root, repo_id=1, sha=SHA_A, content=b"A" * 40, max_bytes=1024
    )
    replace_calls: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def tracking_replace(src, dst):
        replace_calls.append((Path(src), Path(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(staging_module.os, "replace", tracking_replace)

    cache.load(1, "Example/Project", SHA_A)

    destination = root / "repos" / "1" / SHA_A
    assert any(dst == destination for _, dst in replace_calls)
    assert any(dst.suffix == ".json" for _, dst in replace_calls)
    index_files = list(root.rglob("*.json"))
    assert len(index_files) == 1
    parsed = json.loads(index_files[0].read_text(encoding="utf-8"))
    assert isinstance(parsed, dict)
    leftovers = [
        path
        for path in root.rglob("*")
        if path.name.startswith(".tmp-") or path.name.endswith(".tmp")
    ]
    assert leftovers == []


def test_subprocess_git_runner_uses_no_shell_safe_env_and_captures_output(
    tmp_path, monkeypatch, capsys
):
    recorded: dict[str, object] = {}
    import cregit_ai.staging as staging_module

    def fake_run(args, **kwargs):
        recorded["args"] = args
        recorded["kwargs"] = kwargs
        return subprocess.CompletedProcess(args, 0, "ok\n", "")

    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setenv("GITHUB_TOKEN", "leak-me")
    monkeypatch.setattr(staging_module.subprocess, "run", fake_run)

    result = SubprocessGitRunner().run(
        ["git", "rev-parse", "FETCH_HEAD"], cwd=tmp_path, timeout=3.0
    )

    assert result.stdout == "ok\n"
    kwargs = recorded["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs.get("shell", False) is False
    assert kwargs.get("check", False) is False
    assert kwargs["capture_output"] is True
    assert kwargs["timeout"] == 3.0
    assert Path(kwargs["cwd"]) == tmp_path
    env = kwargs["env"]
    assert isinstance(env, dict)
    assert "GITHUB_TOKEN" not in env
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert env["GIT_LFS_SKIP_SMUDGE"] == "1"
    assert env["GIT_ALLOW_PROTOCOL"] == "https"
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
