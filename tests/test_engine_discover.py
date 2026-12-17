from __future__ import annotations

import zlib
from datetime import datetime, timedelta, timezone

import pytest

from cregit_ai.budget import DISCOVERY_MAX_BYTES, compact_json, fit_discovery
from cregit_ai.cache import CandidateStore
from cregit_ai.config import Settings
from cregit_ai.engine import Engine, EngineError
from cregit_ai.github import (
    BudgetExhausted,
    GitHubError,
    GitHubNotFound,
    RateLimited,
    RequestBudget,
    ResolvedRepo,
    SearchRepo,
)
from cregit_ai.models import (
    ActivityEvidence,
    Candidate,
    Constraints,
    DiscoveryResult,
    LicenseEvidence,
)


def item(
    full_name,
    spdx,
    *,
    repo_id=None,
    description="short",
    stars=10,
    archived=False,
    last_push="2026-01-02",
    fork=False,
    private=False,
):
    if repo_id is None:
        repo_id = zlib.crc32(full_name.encode("utf-8"))
    return SearchRepo(
        repo_id=repo_id,
        full_name=full_name,
        description=description,
        stars=stars,
        license_spdx=spdx,
        archived=archived,
        last_push=last_push,
        fork=fork,
        private=private,
        primary_language="Python",
    )


def resolved(repo, sha="a" * 40, *, spdx=None, private=False, fork=False):
    return ResolvedRepo(
        repo_id=repo.repo_id,
        full_name=repo.full_name,
        description=repo.description,
        stars=repo.stars,
        license_spdx=spdx if spdx is not None else repo.license_spdx,
        archived=repo.archived,
        last_push=repo.last_push,
        private=private,
        fork=fork,
        commit_sha=sha,
    )


class FakeGitHub:
    def __init__(self, *, search=None, resolve=None):
        self.search_config = search if search is not None else {}
        self.resolve_config = resolve
        self.calls = 0
        self.search_calls = []
        self.resolve_calls = []
        self.closed = 0

    async def search(self, query, *, budget):
        self.calls += 1
        self.search_calls.append((query, budget))
        config = self.search_config
        if isinstance(config, dict):
            value = config.get(query, config.get("*", []))
        else:
            index = len(self.search_calls) - 1
            value = config[index] if index < len(config) else []
        if isinstance(value, BaseException):
            raise value
        if callable(value):
            value = value(query, budget)
        return list(value)

    async def resolve(self, repos, *, budget):
        self.calls += 1
        repo_list = list(repos)
        self.resolve_calls.append((repo_list, budget))
        config = self.resolve_config
        if config is None:
            return [resolved(repo) for repo in repo_list]
        if isinstance(config, BaseException):
            raise config
        if callable(config):
            config = config(repo_list)
        return list(config)

    async def tree(self, repo, sha, *, budget):  # pragma: no cover
        self.calls += 1
        raise AssertionError("discover must not call tree")

    async def files(self, repo, sha, paths, *, budget):  # pragma: no cover
        self.calls += 1
        raise AssertionError("discover must not call files")

    async def aclose(self) -> None:
        self.closed += 1


class FakeSnapshots:
    def __init__(self) -> None:
        self.calls = []

    def load(self, *args):  # pragma: no cover
        self.calls.append(args)
        raise AssertionError("discover must not touch snapshots")


def make_engine(tmp_path, *, search=None, resolve=None, github=None, settings=None):
    settings = settings or Settings(
        cache_root=tmp_path / "cache",
        github_token=None,
        clone_max_bytes=1024 * 1024,
        candidate_ttl_seconds=86400,
    )
    store = CandidateStore(settings.cache_root / "candidates.db")
    if github is None:
        if search is None:
            search_config = {"*": []}
        elif isinstance(search, dict):
            search_config = search
        else:
            search_config = {"*": search}
        github = FakeGitHub(search=search_config, resolve=resolve)
    return Engine(store, github, FakeSnapshots(), settings)


async def test_discovery_filters_denied_license_and_persists_sha(tmp_path):
    engine = make_engine(
        tmp_path, search=[item("a/b", "MIT"), item("c/d", "GPL-3.0-only")]
    )
    result = await engine.discover(
        ["queue library"], "python", Constraints(license_deny=["GPL-3.0-only"])
    )
    assert [c.repo for c in result.candidates] == ["a/b"]
    record = engine.store.get(result.candidates[0].candidate_id)
    assert record.commit_sha == "a" * 40
    assert "filtered_by_license" in result.warnings


async def test_discovery_round_robin_dedupes_and_drops_private_forks(tmp_path):
    first = item("o/one", "MIT", repo_id=1)
    second = item("o/two", "Apache-2.0", repo_id=2)
    third = item("o/three", "BSD-3-Clause", repo_id=3)
    duplicate = item("o/one-dup", "MIT", repo_id=1)
    private = item("o/private", "MIT", repo_id=90, private=True)
    fork = item("o/fork", "MIT", repo_id=91, fork=True)
    engine = make_engine(
        tmp_path,
        search={
            "alpha": [first, private, third],
            "beta": [second, duplicate, fork],
        },
    )
    result = await engine.discover(["alpha", "beta"], "python", Constraints())
    expected = ["o/one", "o/two", "o/three"]
    assert [c.repo for c in result.candidates] == expected[: len(result.candidates)]
    assert len(result.candidates) >= 2
    assert len(engine.github.resolve_calls) == 1
    repos, budget = engine.github.resolve_calls[0]
    assert repos == [first, second, third]
    assert isinstance(budget, RequestBudget)


async def test_discovery_catches_search_failures_and_uses_request_budget(tmp_path):
    good = item("o/good", "MIT", repo_id=5)
    settings = Settings(
        cache_root=tmp_path / "cache",
        github_token=None,
        clone_max_bytes=1024 * 1024,
        candidate_ttl_seconds=120,
        max_http_requests=7,
        operation_timeout_seconds=2.5,
    )
    engine = make_engine(
        tmp_path,
        settings=settings,
        search={
            "budget": BudgetExhausted("no budget"),
            "rate": RateLimited("rate limited"),
            "missing": GitHubNotFound("not found"),
            "broken": GitHubError("boom"),
            "good": [good],
        },
    )
    result = await engine.discover(
        ["budget", "rate", "missing", "broken", "good"], "python", Constraints()
    )
    assert [c.repo for c in result.candidates] == ["o/good"]
    assert result.warnings == [
        "budget_exhausted",
        "github_error",
        "github_not_found",
        "rate_limited",
    ]
    assert len(engine.github.search_calls) == 5
    for query, budget in engine.github.search_calls:
        assert query in {"budget", "rate", "missing", "broken", "good"}
        assert budget.max_requests == 7
        assert budget.timeout_seconds == 2.5


async def test_discovery_catches_resolve_failure_and_returns_partial(tmp_path):
    engine = make_engine(
        tmp_path,
        search=[item("o/one", "MIT", repo_id=1)],
        resolve=RateLimited("rate limited"),
    )
    result = await engine.discover(["alpha"], "python", Constraints())
    assert result.candidates == []
    assert result.warnings == ["rate_limited"]
    assert len(engine.github.resolve_calls) == 1


async def test_discovery_drops_resolved_private_fork_and_missing_sha(tmp_path):
    repos = [
        item("o/badsha", "MIT", repo_id=1),
        item("o/private", "MIT", repo_id=2),
        item("o/fork", "MIT", repo_id=3),
        item("o/good", "MIT", repo_id=4),
    ]
    engine = make_engine(
        tmp_path,
        search=repos,
        resolve=[
            resolved(repos[0], sha="short"),
            resolved(repos[1], private=True),
            resolved(repos[2], fork=True),
            resolved(repos[3], sha="c" * 40),
        ],
    )
    result = await engine.discover(["alpha"], "python", Constraints())
    assert [c.repo for c in result.candidates] == ["o/good"]
    assert "unresolved_candidate" in result.warnings
    assert "filtered_invalid" in result.warnings
    assert result.warnings == sorted(set(result.warnings))
    record = engine.store.get(result.candidates[0].candidate_id)
    assert record.commit_sha == "c" * 40


async def test_discovery_unknown_license_and_runtime_warnings(tmp_path):
    unknown = item("o/unknown", None, repo_id=7)
    noassert = item("o/noassert", "NOASSERTION", repo_id=8)
    engine = make_engine(
        tmp_path,
        search=[unknown, noassert],
        resolve=[
            resolved(unknown, spdx=None),
            resolved(noassert, spdx="NOASSERTION"),
        ],
    )
    constraints = Constraints(runtime="python3.12", license_deny=["GPL-3.0-only"])
    result = await engine.discover(["alpha"], "python", constraints)
    assert [c.repo for c in result.candidates] == ["o/unknown", "o/noassert"]
    for candidate in result.candidates:
        assert candidate.license == LicenseEvidence(spdx=None, source="unknown")
        assert "license_unknown" in candidate.warnings
    assert result.warnings == ["license_unknown", "runtime_unverified"]
    record = engine.store.get(result.candidates[0].candidate_id)
    assert record.constraints.runtime == "python3.12"


async def test_discovery_limits_candidates_to_three_and_resolves_eight(tmp_path):
    long_description = "x" * 500
    repos = [
        item(f"o/repo{i}", "MIT", repo_id=10 + i, description=long_description)
        for i in range(10)
    ]
    settings = Settings(
        cache_root=tmp_path / "cache",
        github_token=None,
        clone_max_bytes=1024 * 1024,
        candidate_ttl_seconds=3600,
    )
    engine = make_engine(tmp_path, settings=settings, search=repos)
    before = datetime.now(timezone.utc)
    result = await engine.discover(["alpha"], "python", Constraints())
    after = datetime.now(timezone.utc)
    assert 1 <= len(result.candidates) <= 3
    expected = ["o/repo0", "o/repo1", "o/repo2"]
    assert [c.repo for c in result.candidates] == expected[: len(result.candidates)]
    repos_passed, _ = engine.github.resolve_calls[0]
    assert len(repos_passed) == 8
    assert all(len(c.description) <= 160 for c in result.candidates)
    assert len(compact_json(result)) <= DISCOVERY_MAX_BYTES
    for candidate in result.candidates:
        record = engine.store.get(candidate.candidate_id)
        assert record.commit_sha == "a" * 40
        assert record.ecosystem == "python"
        assert record.repo == candidate.repo
        assert record.candidate.repo == candidate.repo
        assert before + timedelta(seconds=3600) <= record.expires_at
        assert record.expires_at <= after + timedelta(seconds=3600)


async def test_discovery_ttl_expires_candidate_and_inspect_is_local(tmp_path):
    settings = Settings(
        cache_root=tmp_path / "cache",
        github_token=None,
        clone_max_bytes=1024 * 1024,
        candidate_ttl_seconds=0,
    )
    engine = make_engine(
        tmp_path, settings=settings, search=[item("o/one", "MIT", repo_id=1)]
    )
    result = await engine.discover(["alpha"], "python", Constraints())
    calls_before = engine.github.calls
    with pytest.raises(EngineError) as exc:
        await engine.inspect(result.candidates[0].candidate_id)
    assert (exc.value.code, exc.value.message) == (
        "candidate_expired",
        "Candidate expired; call cregit_discover again.",
    )
    assert engine.github.calls == calls_before


def _candidate(candidate_id, repo, description="desc", warnings=None):
    return Candidate(
        candidate_id=candidate_id,
        repo=repo,
        description=description,
        stars=5,
        license=LicenseEvidence(spdx="MIT", source="github"),
        activity=ActivityEvidence(last_push="2026-01-02", archived=False),
        warnings=warnings or [],
    )


def test_fit_discovery_shortens_descriptions_and_preserves_warnings():
    original = DiscoveryResult(
        ecosystem="python",
        warnings=["result_warning"],
        candidates=[
            _candidate("c_1", "o/one", description="x" * 900, warnings=["cand_warn"])
        ],
    )
    assert len(compact_json(original)) > DISCOVERY_MAX_BYTES
    fitted = fit_discovery(original)
    assert fitted is not original
    assert len(original.candidates[0].description) == 900
    assert len(fitted.candidates) == 1
    assert fitted.candidates[0].description != original.candidates[0].description
    assert len(compact_json(fitted)) <= DISCOVERY_MAX_BYTES
    assert fitted.warnings == ["result_warning"]
    assert fitted.candidates[0].warnings == ["cand_warn"]


def test_fit_discovery_reduces_candidates_from_end_and_keeps_warnings():
    candidates = [
        _candidate("c_" + "a" * 60 + str(i), f"o/repo{i}", warnings=[f"cw{i}"])
        for i in range(3)
    ]
    original = DiscoveryResult(
        ecosystem="npm",
        candidates=candidates,
        warnings=["keep_result_warning"],
    )
    assert len(compact_json(original)) > DISCOVERY_MAX_BYTES
    fitted = fit_discovery(original)
    assert len(fitted.candidates) < 3
    assert [c.candidate_id for c in fitted.candidates] == [
        c.candidate_id for c in candidates[: len(fitted.candidates)]
    ]
    assert fitted.warnings == ["keep_result_warning"]
    assert all(c.warnings for c in fitted.candidates)
    assert len(compact_json(fitted)) <= DISCOVERY_MAX_BYTES


def test_fit_discovery_never_drops_result_warnings_on_overflow():
    warnings = [f"warning_code_{i:03d}_long" for i in range(40)]
    original = DiscoveryResult(
        ecosystem="python",
        warnings=warnings,
        candidates=[_candidate("c_1", "o/one")],
    )
    assert len(compact_json(original)) > DISCOVERY_MAX_BYTES
    fitted = fit_discovery(original)
    assert fitted.warnings == warnings
    assert len(compact_json(fitted)) > DISCOVERY_MAX_BYTES
