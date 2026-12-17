from __future__ import annotations

import pytest

from cregit_ai.budget import PROFILE_MAX_BYTES, compact_json, fit_profile
from cregit_ai.cache import CandidateStore
from cregit_ai.config import Settings
from cregit_ai.engine import Engine, EngineError
from cregit_ai.models import DependencyFact, ProfileResult


class FakeGitHub:
    def __init__(self) -> None:
        self.calls = 0
        self.closed = 0

    async def search(self, query, *, budget):  # pragma: no cover
        self.calls += 1
        raise AssertionError("profile must not touch GitHub")

    async def resolve(self, repos, *, budget):  # pragma: no cover
        self.calls += 1
        raise AssertionError("profile must not touch GitHub")

    async def tree(self, repo, sha, *, budget):  # pragma: no cover
        self.calls += 1
        raise AssertionError("profile must not touch GitHub")

    async def files(self, repo, sha, paths, *, budget):  # pragma: no cover
        self.calls += 1
        raise AssertionError("profile must not touch GitHub")

    async def aclose(self) -> None:
        self.closed += 1


class FakeSnapshots:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def load(self, *args):  # pragma: no cover
        self.calls.append(args)
        raise AssertionError("profile must not touch snapshots")


def make_engine(tmp_path, *, github=None, snapshots=None):
    settings = Settings(
        cache_root=tmp_path / "cache",
        github_token=None,
        clone_max_bytes=1024 * 1024,
        candidate_ttl_seconds=86400,
    )
    store = CandidateStore(settings.cache_root / "candidates.db")
    return Engine(
        store,
        github or FakeGitHub(),
        snapshots or FakeSnapshots(),
        settings,
    )


async def test_profile_is_local_compact_and_uses_the_same_target_validation(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="app"\nrequires-python=">=3.11"\n'
    )
    engine = make_engine(tmp_path)
    result = await engine.profile(str(tmp_path))
    assert result.ecosystems == ["python"]
    assert result.manifest_paths == ["pyproject.toml"]
    assert engine.github.calls == 0 and len(compact_json(result)) <= 650
    with pytest.raises(EngineError) as exc:
        await engine.profile(str(tmp_path / "missing"))
    assert (exc.value.code, exc.value.message) == (
        "invalid_target",
        "target_component_path must be an existing directory.",
    )


async def test_profile_rejects_file_targets_and_resolves_relative_targets(
    tmp_path, monkeypatch
):
    file_path = tmp_path / "not-a-dir"
    file_path.write_text("x")
    engine = make_engine(tmp_path)
    with pytest.raises(EngineError) as exc:
        await engine.profile(str(file_path))
    assert exc.value.code == "invalid_target"

    target = tmp_path / "project"
    target.mkdir()
    (target / "pyproject.toml").write_text('[project]\nname="rel"\n')
    monkeypatch.chdir(tmp_path)
    result = await engine.profile("project")
    assert result.manifest_paths == ["pyproject.toml"]
    assert engine.github.calls == 0


async def test_profile_maps_manifests_runtimes_dependencies_and_warnings(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="app"\nrequires-python=">=3.11"\n'
        'dependencies=["requests>=2"]\n'
    )
    (tmp_path / "package.json").write_text(
        '{"name":"web","engines":{"node":">=20"},'
        '"dependencies":{"left-pad":"1.3.0"}}'
    )
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "pyproject.toml").write_text("not = [")
    engine = make_engine(tmp_path)
    result = await engine.profile(str(tmp_path))
    assert result.manifest_paths == [
        "broken/pyproject.toml",
        "package.json",
        "pyproject.toml",
    ]
    assert result.ecosystems == ["npm", "python"]
    assert result.runtimes == ["node", "python"]
    deps = {(d.name, d.ecosystem, d.scope, d.source) for d in result.dependencies}
    assert ("requests", "python", "runtime", "pyproject.toml") in deps
    assert ("left-pad", "npm", "runtime", "package.json") in deps
    assert "invalid_toml" in result.warnings
    assert result.warnings == sorted(set(result.warnings))
    assert engine.github.calls == 0


async def test_profile_compacts_many_dependencies_and_preserves_warnings(tmp_path):
    deps = [f'\"dep{i:03d}>=1.0\"' for i in range(60)]
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="big"\nrequires-python=">=3.11"\n'
        "dependencies=[" + ",".join(deps) + "]\n"
    )
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "pyproject.toml").write_text("not = [")
    engine = make_engine(tmp_path)
    result = await engine.profile(str(tmp_path))
    assert "invalid_toml" in result.warnings
    assert result.manifest_paths == ["broken/pyproject.toml", "pyproject.toml"]
    assert result.ecosystems == ["python"]
    assert result.runtimes == ["python"]
    assert len(result.dependencies) < 60
    assert len(compact_json(result)) <= PROFILE_MAX_BYTES


def test_compact_json_is_compact_utf8_json(tmp_path):
    result = ProfileResult(manifest_paths=["pyproject.toml"], ecosystems=["python"])
    raw = compact_json(result)
    assert isinstance(raw, bytes)
    assert b": " not in raw
    assert raw.decode("utf-8") == result.model_dump_json()


def test_fit_profile_drops_dependencies_from_end_without_mutating_input():
    deps = [
        DependencyFact(
            name=f"dependency-{i:03d}",
            spec=">=1.0.0,<2.0.0",
            ecosystem="python",
            scope="runtime",
            source="pyproject.toml",
        )
        for i in range(50)
    ]
    original = ProfileResult(
        manifest_paths=["pyproject.toml"],
        ecosystems=["python"],
        runtimes=["python"],
        dependencies=deps,
        warnings=["keep_me"],
    )
    assert len(compact_json(original)) > PROFILE_MAX_BYTES
    fitted = fit_profile(original)
    assert fitted is not original
    assert len(original.dependencies) == 50
    assert len(compact_json(fitted)) <= PROFILE_MAX_BYTES
    assert fitted.manifest_paths == original.manifest_paths
    assert fitted.ecosystems == original.ecosystems
    assert fitted.runtimes == original.runtimes
    assert fitted.warnings == ["keep_me"]
    assert 0 < len(fitted.dependencies) < 50
    assert fitted.dependencies == deps[: len(fitted.dependencies)]


def test_fit_profile_keeps_warnings_when_they_alone_exceed_ceiling():
    warnings = [f"warning_code_{i:03d}_long" for i in range(40)]
    original = ProfileResult(
        manifest_paths=["pyproject.toml"],
        ecosystems=["python"],
        warnings=warnings,
    )
    assert len(compact_json(original)) > PROFILE_MAX_BYTES
    fitted = fit_profile(original)
    assert fitted.warnings == warnings
    assert len(compact_json(fitted)) > PROFILE_MAX_BYTES
