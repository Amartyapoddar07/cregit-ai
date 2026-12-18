from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from cregit_ai.budget import INSPECT_MAX_BYTES, compact_json, fit_inspect
from cregit_ai.cache import CacheError, CandidateStore
from cregit_ai.config import Settings
from cregit_ai.engine import Engine, EngineError, create_engine
from cregit_ai.github import (
    BudgetExhausted,
    GitHubClient,
    GitHubError,
    GitHubNotFound,
    RateLimited,
    TreeEntry,
    TreeResult,
)
from cregit_ai.models import (
    ActivityEvidence,
    Candidate,
    CandidateRecord,
    Constraints,
    DependencyFact,
    InspectResult,
    LicenseEvidence,
    ManifestSummary,
    RuntimeFact,
    TextExcerpt,
)
from cregit_ai.staging import RepoSnapshotCache, SubprocessGitRunner


class FakeGitHub:
    def __init__(self, *, tree=None, files=None, aclose_error=None):
        self.tree_config = tree if tree is not None else TreeResult([], False)
        self.files_config = files if files is not None else {}
        self.aclose_error = aclose_error
        self.calls = 0
        self.tree_calls = []
        self.files_calls = []
        self.closed = 0

    async def search(self, query, *, budget):  # pragma: no cover
        self.calls += 1
        raise AssertionError("inspect must not call search")

    async def resolve(self, repos, *, budget):  # pragma: no cover
        self.calls += 1
        raise AssertionError("inspect must not call resolve")

    async def tree(self, repo, sha, *, budget):
        self.calls += 1
        self.tree_calls.append((repo, sha, budget))
        config = self.tree_config
        if isinstance(config, BaseException):
            raise config
        if callable(config):
            config = config(repo, sha)
        return config

    async def files(self, repo, sha, paths, *, budget):
        self.calls += 1
        path_list = list(paths)
        self.files_calls.append((repo, sha, path_list, budget))
        config = self.files_config
        if isinstance(config, BaseException):
            raise config
        if callable(config):
            return config(path_list)
        if isinstance(config, dict):
            return {path: config[path] for path in path_list if path in config}
        return dict(config)

    async def aclose(self) -> None:
        self.closed += 1
        if self.aclose_error is not None:
            raise self.aclose_error


class FakeSnapshots:
    def __init__(self) -> None:
        self.calls = []

    def load(self, *args):  # pragma: no cover
        self.calls.append(args)
        raise AssertionError("inspect must not touch snapshots")


def record(
    candidate_id="c_ok",
    *,
    repo="a/b",
    sha="b" * 40,
    expires_at=None,
    constraints=None,
):
    candidate = Candidate(
        candidate_id=candidate_id,
        repo=repo,
        description="desc",
        stars=10,
        license=LicenseEvidence(spdx="MIT", source="github"),
        activity=ActivityEvidence(last_push="2026-01-02", archived=False),
    )
    if expires_at is None:
        expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
    return CandidateRecord(
        candidate_id=candidate_id,
        repo_id=7,
        repo=repo,
        commit_sha=sha,
        ecosystem="python",
        constraints=constraints or Constraints(),
        candidate=candidate,
        expires_at=expires_at,
    )


def make_engine(
    tmp_path, *, tree=None, files=None, github=None, store=None, seed_expired=True
):
    settings = Settings(
        cache_root=tmp_path / "cache",
        github_token=None,
        clone_max_bytes=1024 * 1024,
        candidate_ttl_seconds=86400,
    )
    if store is None:
        store = CandidateStore(settings.cache_root / "candidates.db")
        if seed_expired:
            store.put(
                record(
                    "c_expired",
                    expires_at=datetime.now(timezone.utc) - timedelta(seconds=1),
                )
            )
    return Engine(store, github or FakeGitHub(tree=tree, files=files), FakeSnapshots(), settings)


async def test_inspect_rejects_expired_or_unknown_ids_without_network(tmp_path):
    engine = make_engine(tmp_path)
    with pytest.raises(EngineError) as exc:
        await engine.inspect("c_unknown")
    assert exc.value.code == "candidate_not_found"
    assert exc.value.message == (
        "Unknown candidate_id; it may have expired or come from another cache. "
        "Call cregit_discover again."
    )
    with pytest.raises(EngineError) as expired:
        await engine.inspect("c_expired")
    assert (expired.value.code, expired.value.message) == (
        "candidate_expired",
        "Candidate expired; call cregit_discover again.",
    )
    assert engine.github.calls == 0


async def test_inspect_selects_safe_files_and_returns_parsed_evidence(tmp_path):
    tree = TreeResult(
        entries=[
            TreeEntry("pyproject.toml", 120, "100644", "file"),
            TreeEntry("README.md", 80, "100644", "file"),
            TreeEntry("LICENSE", 20, "100644", "file"),
            TreeEntry(".env.example", 20, "100755", "file"),
            TreeEntry("docs/README.txt", 10, "100644", "file"),
            TreeEntry("src/app.py", 10, "100644", "file"),
            TreeEntry("big/README.rst", 65537, "100644", "file"),
            TreeEntry("../README.md", 5, "100644", "file"),
            TreeEntry("README", 5, "120000", "file"),
        ],
        truncated=False,
    )
    files = {
        "pyproject.toml": (
            '[project]\nname="demo"\nrequires-python=">=3.11"\n'
            'dependencies=["requests>=2"]\n'
        ),
        "README.md": "# Demo\n## Install\n```sh\npip install demo\n```\n",
        "LICENSE": "MIT",
        ".env.example": "API_KEY=secret\n",
        "docs/README.txt": "hello\n",
    }
    engine = make_engine(tmp_path, tree=tree, files=files)
    engine.store.put(record("c_ok"))
    result = await engine.inspect("c_ok")
    expected_paths = [
        ".env.example",
        "LICENSE",
        "README.md",
        "docs/README.txt",
        "pyproject.toml",
    ]
    assert len(engine.github.files_calls) == 1
    repo, sha, paths, budget = engine.github.files_calls[0]
    assert repo == "a/b" and sha == "b" * 40
    assert paths == expected_paths
    assert budget.max_requests == engine.settings.max_http_requests
    assert engine.github.tree_calls[0][:2] == ("a/b", "b" * 40)
    assert result.candidate_id == "c_ok"
    assert result.repo == "a/b" and result.commit_sha == "b" * 40
    assert result.ecosystem == "python"
    assert [m.path for m in result.manifests] == ["pyproject.toml"]
    assert result.manifests[0].name == "demo"
    assert [d.name for d in result.manifests[0].dependencies] == ["requests"]
    assert result.readme
    assert result.readme[0].path == "README.md"
    assert result.warnings == ["file_selection_truncated"]
    assert len(compact_json(result)) <= INSPECT_MAX_BYTES


async def test_inspect_tree_truncation_missing_manifest_and_manifest_warnings(tmp_path):
    engine = make_engine(
        tmp_path,
        tree=TreeResult(
            [TreeEntry("README.md", 10, "100644", "file")], truncated=True
        ),
        files={"README.md": "# Hi\ntext\n"},
    )
    engine.store.put(record("c_ok"))
    result = await engine.inspect("c_ok")
    assert result.warnings == ["missing_manifest", "tree_truncated"]
    assert result.manifests == []

    engine2 = make_engine(
        tmp_path,
        tree=TreeResult(
            [TreeEntry("pyproject.toml", 10, "100644", "file")], truncated=False
        ),
        files={"pyproject.toml": "[project\n"},
    )
    engine2.store.put(record("c_ok"))
    result2 = await engine2.inspect("c_ok")
    assert result2.warnings == ["invalid_toml"]
    assert [m.path for m in result2.manifests] == ["pyproject.toml"]


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (BudgetExhausted("no budget"), "budget_exhausted"),
        (RateLimited("rate limit"), "rate_limited"),
        (GitHubNotFound("missing"), "github_not_found"),
        (GitHubError("broken"), "github_error"),
    ],
)
async def test_inspect_tree_failures_become_warnings(tmp_path, error, code):
    engine = make_engine(tmp_path, tree=error)
    engine.store.put(record("c_ok"))
    result = await engine.inspect("c_ok")
    assert code in result.warnings
    assert "missing_manifest" in result.warnings
    assert engine.github.calls == 1
    assert result.warnings == sorted(set(result.warnings))


async def test_inspect_files_failure_returns_partial_result(tmp_path):
    tree = TreeResult(
        [
            TreeEntry("pyproject.toml", 10, "100644", "file"),
            TreeEntry("README.md", 10, "100644", "file"),
        ],
        False,
    )
    engine = make_engine(tmp_path, tree=tree, files=BudgetExhausted("no budget"))
    engine.store.put(record("c_ok"))
    result = await engine.inspect("c_ok")
    assert result.manifests == [] and result.readme == []
    assert result.warnings == ["budget_exhausted", "missing_manifest"]
    assert engine.github.calls == 2


async def test_inspect_warns_when_selected_files_missing_from_fetch(tmp_path):
    tree = TreeResult(
        [
            TreeEntry("pyproject.toml", 10, "100644", "file"),
            TreeEntry("README.md", 10, "100644", "file"),
        ],
        False,
    )
    engine = make_engine(
        tmp_path,
        tree=tree,
        files={"pyproject.toml": '[project]\nname="demo"\n'},
    )
    engine.store.put(record("c_ok"))
    result = await engine.inspect("c_ok")
    assert [m.path for m in result.manifests] == ["pyproject.toml"]
    assert result.readme == []
    assert result.warnings == ["missing_files"]


async def test_inspect_complete_fetch_does_not_warn_missing_files(tmp_path):
    tree = TreeResult(
        [TreeEntry("pyproject.toml", 10, "100644", "file")], False
    )
    engine = make_engine(
        tmp_path,
        tree=tree,
        files={"pyproject.toml": '[project]\nname="demo"\n'},
    )
    engine.store.put(record("c_ok"))
    result = await engine.inspect("c_ok")
    assert "missing_files" not in result.warnings
    assert result.warnings == []


@pytest.mark.parametrize("response", [None, ["pyproject.toml"], "not-a-dict"])
async def test_inspect_non_dict_fetch_response_warns_missing_files(
    tmp_path, response
):
    tree = TreeResult([TreeEntry("README.md", 5, "100644", "file")], False)
    engine = make_engine(
        tmp_path,
        tree=tree,
        files=lambda paths, value=response: value,
    )
    engine.store.put(record("c_ok"))
    result = await engine.inspect("c_ok")
    assert result.warnings == ["missing_files", "missing_manifest"]


async def test_inspect_irrelevant_unsafe_paths_do_not_trigger_truncation(tmp_path):
    tree = TreeResult(
        [
            TreeEntry("pyproject.toml", 10, "100644", "file"),
            TreeEntry("../notes.txt", 5, "100644", "file"),
            TreeEntry("/etc/app.py", 5, "100644", "file"),
        ],
        False,
    )
    engine = make_engine(
        tmp_path,
        tree=tree,
        files={"pyproject.toml": '[project]\nname="demo"\n'},
    )
    engine.store.put(record("c_ok"))
    result = await engine.inspect("c_ok")
    assert result.warnings == []
    assert engine.github.files_calls[0][2] == ["pyproject.toml"]


async def test_inspect_relevant_unsafe_paths_still_trigger_truncation(tmp_path):
    tree = TreeResult(
        [
            TreeEntry("pyproject.toml", 10, "100644", "file"),
            TreeEntry("../README.md", 5, "100644", "file"),
        ],
        False,
    )
    engine = make_engine(
        tmp_path,
        tree=tree,
        files={"pyproject.toml": '[project]\nname="demo"\n'},
    )
    engine.store.put(record("c_ok"))
    result = await engine.inspect("c_ok")
    assert result.warnings == ["file_selection_truncated"]
    assert engine.github.files_calls[0][2] == ["pyproject.toml"]


async def test_inspect_caps_selected_files_at_64(tmp_path):
    entries = [
        TreeEntry(f"d{i:02d}/README.md", 5, "100644", "file") for i in range(70)
    ]
    engine = make_engine(
        tmp_path,
        tree=TreeResult(entries, False),
        files={},
    )
    engine.store.put(record("c_ok"))
    result = await engine.inspect("c_ok")
    paths = engine.github.files_calls[0][2]
    assert len(paths) == 64
    assert paths == sorted(e.path for e in entries)[:64]
    assert "file_selection_truncated" in result.warnings
    assert result.warnings == sorted(set(result.warnings))


async def test_inspect_compacts_output_under_1350_bytes_preserving_warnings(tmp_path):
    deps = [f'"dep{i:03d}>=1.0"' for i in range(80)]
    manifest_text = (
        '[project]\nname="big"\nrequires-python=">=3.11"\n'
        "dependencies=[" + ",".join(deps) + "]\n"
    )
    readme_text = "# Big\n## Install\n" + ("install instructions " * 400)
    tree = TreeResult(
        [
            TreeEntry("pyproject.toml", len(manifest_text), "100644", "file"),
            TreeEntry("README.md", len(readme_text), "100644", "file"),
        ],
        truncated=True,
    )
    engine = make_engine(
        tmp_path,
        tree=tree,
        files={"pyproject.toml": manifest_text, "README.md": readme_text},
    )
    engine.store.put(record("c_ok"))
    result = await engine.inspect("c_ok")
    assert len(compact_json(result)) <= INSPECT_MAX_BYTES
    assert "tree_truncated" in result.warnings
    assert result.manifests[0].path == "pyproject.toml"
    assert result.manifests[0].name == "big"
    assert len(result.manifests[0].dependencies) < 80
    assert result.warnings == sorted(set(result.warnings))


def _inspect_fixture():
    manifest = ManifestSummary(
        path="pyproject.toml",
        ecosystem="python",
        name="demo",
        version="1.0",
        runtimes=[RuntimeFact(name="python", spec=">=3.11", source="pyproject.toml")],
        dependencies=[
            DependencyFact(
                name=f"dep{i:03d}",
                spec=">=1.0.0,<2.0.0",
                ecosystem="python",
                scope="runtime",
                source="pyproject.toml",
            )
            for i in range(60)
        ],
        build_backend="hatchling.build",
        warnings=["manifest_warning"],
    )
    readme = [
        TextExcerpt(
            path="README.md",
            text="readme text " * 500,
            line_start=1,
            line_end=100,
            truncated=False,
        )
    ]
    return InspectResult(
        candidate_id="c_ok",
        repo="a/b",
        commit_sha="b" * 40,
        ecosystem="python",
        manifests=[manifest],
        readme=readme,
        warnings=["keep_warning"],
    )


def test_fit_inspect_compacts_without_mutating_input_and_preserves_metadata():
    original = _inspect_fixture()
    assert len(compact_json(original)) > INSPECT_MAX_BYTES
    fitted = fit_inspect(original)
    assert fitted is not original
    assert len(original.manifests[0].dependencies) == 60
    assert len(original.readme[0].text) == len("readme text " * 500)
    assert len(compact_json(fitted)) <= INSPECT_MAX_BYTES
    assert fitted.warnings == ["keep_warning"]
    manifest = fitted.manifests[0]
    assert manifest.path == "pyproject.toml"
    assert manifest.name == "demo"
    assert manifest.ecosystem == "python"
    assert manifest.build_backend == "hatchling.build"
    assert manifest.runtimes == original.manifests[0].runtimes
    assert manifest.warnings == ["manifest_warning"]
    assert len(manifest.dependencies) < 60
    assert len(fitted.readme) <= 1
    if fitted.readme:
        assert len(fitted.readme[0].text) < len(original.readme[0].text)


def test_fit_inspect_never_drops_warnings_on_overflow():
    warnings = [f"warning_code_{i:03d}_long" for i in range(80)]
    original = _inspect_fixture().model_copy(update={"warnings": warnings})
    assert len(compact_json(original)) > INSPECT_MAX_BYTES
    fitted = fit_inspect(original)
    assert fitted.warnings == warnings
    assert len(compact_json(fitted)) > INSPECT_MAX_BYTES


async def test_inspect_maps_cache_errors_safely(tmp_path):
    class FailingStore:
        def get(self, candidate_id):
            raise CacheError("secret /tmp/path")

    engine = make_engine(tmp_path, store=FailingStore(), seed_expired=False)
    with pytest.raises(EngineError) as exc:
        await engine.inspect("c_x")
    assert exc.value.code == "cache_error"
    assert "secret" not in exc.value.message
    assert engine.github.calls == 0


async def test_aclose_is_safe_and_awaits_client(tmp_path):
    github = FakeGitHub(aclose_error=RuntimeError("secret"))
    engine = make_engine(tmp_path, github=github, seed_expired=False)
    await engine.aclose()
    assert github.closed == 1

    no_close = Engine(
        CandidateStore(tmp_path / "cache" / "candidates.db"),
        object(),
        FakeSnapshots(),
        engine.settings,
    )
    await no_close.aclose()


async def test_create_engine_constructs_configured_components(tmp_path):
    settings = Settings(
        cache_root=tmp_path / "cache",
        github_token=None,
        clone_max_bytes=12345,
        candidate_ttl_seconds=99,
        max_http_requests=7,
        operation_timeout_seconds=2.5,
        request_timeout_seconds=1.5,
        git_timeout_seconds=3.5,
    )
    engine = create_engine(settings)
    try:
        assert isinstance(engine.store, CandidateStore)
        assert engine.store.db_path == tmp_path / "cache" / "candidates.db"
        assert isinstance(engine.github, GitHubClient)
        assert isinstance(engine.snapshots, RepoSnapshotCache)
        assert engine.snapshots.root == tmp_path / "cache"
        assert engine.snapshots.max_bytes == 12345
        assert engine.snapshots.timeout == 3.5
        assert isinstance(engine.snapshots.git, SubprocessGitRunner)
        assert engine.settings is settings
    finally:
        await engine.aclose()
