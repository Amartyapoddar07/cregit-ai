"""Tests for the preparation engine and deterministic blueprint compaction."""

from __future__ import annotations

import shutil
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from cregit_ai.budget import PREPARE_MAX_BYTES, compact_json, fit_prepare
from cregit_ai.cache import CacheError, CandidateStore
from cregit_ai.config import Settings
from cregit_ai.engine import Engine, EngineError
from cregit_ai.github import TreeEntry
from cregit_ai.models import (
    ActivityEvidence,
    Candidate,
    CandidateRecord,
    Constraints,
    DependencyFact,
    EntryPoint,
    EnvVar,
    Finding,
    LicenseEvidence,
    ManifestSummary,
    PackageRef,
    PreparedResult,
    RuntimeFact,
    ScriptFact,
    SetupStep,
    Snapshot,
    TargetProfile,
)
from cregit_ai.staging import (
    MAX_SNAPSHOT_FILE_BYTES,
    MAX_SNAPSHOT_FILES,
    MAX_SNAPSHOT_TOTAL_BYTES,
    CloneError,
    GitUnavailable,
    SnapshotTooLarge,
    select_snapshot_paths,
)

_CREATED_TEMP_DIRS: list[Path] = []


@pytest.fixture(autouse=True)
def _cleanup_temp_dirs():
    yield
    while _CREATED_TEMP_DIRS:
        shutil.rmtree(_CREATED_TEMP_DIRS.pop(), ignore_errors=True)


class FakeGitHub:
    def __init__(self) -> None:
        self.calls = 0

    async def search(self, query, *, budget):  # pragma: no cover
        self.calls += 1
        raise AssertionError("prepare must not call search")

    async def resolve(self, repos, *, budget):  # pragma: no cover
        self.calls += 1
        raise AssertionError("prepare must not call resolve")

    async def tree(self, repo, sha, *, budget):  # pragma: no cover
        self.calls += 1
        raise AssertionError("prepare must not call tree")

    async def files(self, repo, sha, paths, *, budget):  # pragma: no cover
        self.calls += 1
        raise AssertionError("prepare must not call files")

    async def aclose(self) -> None:  # pragma: no cover
        return None


class FakeSnapshots:
    def __init__(self, snapshot=None, error=None) -> None:
        self.snapshot = snapshot
        self.error = error
        self.calls: list[tuple] = []

    def load(self, repo_id, repo, sha):
        self.calls.append((repo_id, repo, sha))
        if isinstance(self.error, BaseException):
            raise self.error
        if self.snapshot is not None:
            return self.snapshot
        return Snapshot(commit_sha=sha, files={}, warnings=[])


def record(
    candidate_id="c_ok",
    *,
    repo="a/b",
    repo_id=7,
    sha="b" * 40,
    expires_at=None,
    constraints=None,
    license_evidence=None,
    warnings=None,
):
    candidate = Candidate(
        candidate_id=candidate_id,
        repo=repo,
        description="desc",
        stars=10,
        license=license_evidence
        or LicenseEvidence(spdx="MIT", source="github"),
        activity=ActivityEvidence(last_push="2026-01-02", archived=False),
        warnings=list(warnings or []),
    )
    if expires_at is None:
        expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
    return CandidateRecord(
        candidate_id=candidate_id,
        repo_id=repo_id,
        repo=repo,
        commit_sha=sha,
        ecosystem="python",
        constraints=constraints or Constraints(),
        candidate=candidate,
        expires_at=expires_at,
    )


def make_engine(
    tmp_path=None,
    *,
    commit_sha="b" * 40,
    snapshot=None,
    snapshot_warnings=None,
    snapshots=None,
    store=None,
    seed=True,
    constraints=None,
    license_evidence=None,
    candidate_warnings=None,
):
    if tmp_path is None:
        tmp_path = Path(tempfile.mkdtemp(prefix="cregit-prepare-test-"))
        _CREATED_TEMP_DIRS.append(tmp_path)
    settings = Settings(
        cache_root=tmp_path / "cache",
        github_token=None,
        clone_max_bytes=1024 * 1024,
        candidate_ttl_seconds=86400,
    )
    if store is None:
        store = CandidateStore(settings.cache_root / "candidates.db")
        if seed:
            store.put(
                record(
                    sha=commit_sha,
                    constraints=constraints,
                    license_evidence=license_evidence,
                    warnings=candidate_warnings,
                )
            )
    if snapshots is None:
        snapshots = FakeSnapshots(
            Snapshot(
                commit_sha=commit_sha,
                files=dict(snapshot or {}),
                warnings=list(snapshot_warnings or []),
            )
        )
    return Engine(store, FakeGitHub(), snapshots, settings)


async def test_prepare_pins_sha_uses_static_files_and_keeps_risks(tmp_path):
    target = tmp_path / "app"
    target.mkdir()
    (target / "pyproject.toml").write_text(
        '[project]\nname="app"\nrequires-python=">=3.11"\n'
    )
    engine = make_engine(
        commit_sha="b" * 40,
        snapshot={
            "README.md": (
                "Set API_KEY=topsecretvalue\n"
                "```sh\n"
                "pip install -e .\n"
                "```\n"
            ),
            "LICENSE": "MIT",
            "pyproject.toml": '[project]\nname="lib"\nversion="1"',
        },
    )
    result = await engine.prepare("c_ok", str(target))
    assert result.commit_sha == "b" * 40 and result.untrusted is True
    assert engine.snapshots.calls == [(7, "a/b", "b" * 40)]
    dumped = result.model_dump_json()
    assert "topsecretvalue" not in dumped
    assert any(e.name == "API_KEY" for e in result.env)
    assert result.packages[0].name == "lib"
    assert result.target.ecosystems == ["python"]
    assert result.target.runtimes == ["python"]
    assert [step.command for step in result.install] == ["pip install -e ."]


async def test_prepare_missing_target_is_a_safe_error(tmp_path):
    with pytest.raises(EngineError) as exc:
        await make_engine().prepare("c_ok", str(tmp_path / "missing"))
    assert exc.value.code == "invalid_target"
    assert exc.value.message == "target_component_path must be an existing directory."


async def test_prepare_rejects_file_targets(tmp_path):
    file_path = tmp_path / "not-a-dir"
    file_path.write_text("x")
    with pytest.raises(EngineError) as exc:
        await make_engine().prepare("c_ok", str(file_path))
    assert (exc.value.code, exc.value.message) == (
        "invalid_target",
        "target_component_path must be an existing directory.",
    )


async def test_prepare_target_with_no_manifests_is_allowed(tmp_path):
    target = tmp_path / "empty"
    target.mkdir()
    engine = make_engine(
        snapshot={
            "pyproject.toml": '[project]\nname="lib"\nversion="1"',
            "README.md": "# Install\n```sh\npip install lib\n```\n",
        }
    )
    result = await engine.prepare("c_ok", str(target))
    assert result.target.manifests == []
    assert result.target.ecosystems == []
    assert result.target.runtimes == []
    assert [package.name for package in result.packages] == ["lib"]


async def test_prepare_polyglot_target_and_multiple_candidate_packages(tmp_path):
    target = tmp_path / "app"
    target.mkdir()
    (target / "pyproject.toml").write_text(
        '[project]\nname="app"\nrequires-python=">=3.11"\n'
    )
    (target / "package.json").write_text(
        '{"name":"web","engines":{"node":">=20"}}'
    )
    engine = make_engine(
        snapshot={
            "package.json": '{"name":"web-lib","version":"2.0.0",'
            '"engines":{"node":">=18"}}',
            "pyproject.toml": '[project]\nname="lib"\nversion="1.0.0"\n',
            "requirements.txt": "requests>=2\n",
            "README.md": "# Install\n```sh\npip install lib\n```\n",
        }
    )
    result = await engine.prepare("c_ok", str(target))
    assert result.target.ecosystems == ["npm", "python"]
    assert result.target.runtimes == ["node", "python"]
    assert [manifest.path for manifest in result.target.manifests] == [
        "package.json",
        "pyproject.toml",
    ]
    assert [(package.name, package.version, package.ecosystem, package.manifest)
            for package in result.packages] == [
        ("web-lib", "2.0.0", "npm", "package.json"),
        ("lib", "1.0.0", "python", "pyproject.toml"),
        ("requirements", None, "python", "requirements.txt"),
    ]
    assert "multiple_packages" in result.warnings


async def test_prepare_reports_unknown_npm_runtime_finding(tmp_path):
    target = tmp_path / "empty"
    target.mkdir()
    engine = make_engine(
        snapshot={
            "package.json": '{"name":"web","engines":{"node":">=20"}}',
        }
    )
    result = await engine.prepare("c_ok", str(target))
    runtime_findings = [
        finding for finding in result.findings if finding.code == "runtime_unverified"
    ]
    assert len(runtime_findings) == 1
    assert runtime_findings[0].severity == "warning"
    assert runtime_findings[0].detail == "Node runtime range requires manual review."


async def test_prepare_preserves_profile_snapshot_and_entrypoint_warnings(tmp_path):
    target = tmp_path / "app"
    target.mkdir()
    (target / "pyproject.toml").write_text("not = [")
    engine = make_engine(
        snapshot={
            "pyproject.toml": '[project]\nname="lib"\n',
            "broken.py": "def broken(:\n",
        },
        snapshot_warnings=["unsafe_or_oversized_entries_skipped"],
    )
    result = await engine.prepare("c_ok", str(target))
    assert result.warnings == sorted(set(result.warnings))
    for warning in (
        "invalid_toml",
        "python_parse_error",
        "unsafe_or_oversized_entries_skipped",
    ):
        assert warning in result.warnings


async def test_prepare_clean_snapshot_with_irrelevant_file_has_no_selection_warning(
    tmp_path,
):
    target = tmp_path / "empty"
    target.mkdir()

    class SelectedSnapshots:
        def __init__(self, entries, files):
            self.entries = entries
            self.files = files

        def load(self, repo_id, repo, sha):
            selected, warnings = select_snapshot_paths(
                self.entries,
                max_files=MAX_SNAPSHOT_FILES,
                max_total_bytes=MAX_SNAPSHOT_TOTAL_BYTES,
            )
            return Snapshot(
                commit_sha=sha,
                files={path: self.files[path] for path in selected},
                warnings=warnings,
            )

    clean = SelectedSnapshots(
        [
            TreeEntry("pyproject.toml", 100, "100644", "file"),
            TreeEntry("image.png", 50, "100644", "file"),
            TreeEntry("src/app.ts", 50, "100644", "file"),
        ],
        {"pyproject.toml": '[project]\nname="lib"\n'},
    )
    result = await make_engine(snapshots=clean).prepare("c_ok", str(target))
    assert result.warnings == []
    assert "unsafe_or_oversized_entries_skipped" not in result.warnings

    oversized = SelectedSnapshots(
        [
            TreeEntry("pyproject.toml", 100, "100644", "file"),
            TreeEntry(
                "README.md",
                MAX_SNAPSHOT_FILE_BYTES + 1,
                "100644",
                "file",
            ),
        ],
        {"pyproject.toml": '[project]\nname="lib"\n'},
    )
    oversized_result = await make_engine(snapshots=oversized).prepare(
        "c_ok", str(target)
    )
    assert "unsafe_or_oversized_entries_skipped" in oversized_result.warnings


async def test_prepare_never_executes_candidate_code(tmp_path):
    target = tmp_path / "app"
    target.mkdir()
    marker = tmp_path / "executed"
    engine = make_engine(
        snapshot={
            "pyproject.toml": '[project]\nname="lib"\n',
            "app.py": (
                f"open({str(marker)!r}, 'w').write('x')\n"
                "def public_api(value):\n"
                "    return value\n"
            ),
        }
    )
    result = await engine.prepare("c_ok", str(target))
    assert not marker.exists()
    assert any(entry.name == "app.public_api" for entry in result.entrypoints)


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (GitUnavailable("secret ghp_token /tmp/private"), "git_unavailable"),
        (CloneError("secret ghp_token /tmp/private"), "clone_failed"),
        (SnapshotTooLarge("secret ghp_token /tmp/private"), "snapshot_too_large"),
    ],
)
async def test_prepare_maps_snapshot_failures_to_safe_errors(tmp_path, error, code):
    target = tmp_path / "app"
    target.mkdir()
    engine = make_engine(snapshots=FakeSnapshots(error=error))
    with pytest.raises(EngineError) as exc:
        await engine.prepare("c_ok", str(target))
    assert exc.value.code == code
    for secret in ("secret", "ghp_token", "/tmp/private", "Traceback"):
        assert secret not in exc.value.message
    if code == "git_unavailable":
        assert exc.value.message == "git is required for preparation but was not found."
    assert engine.snapshots.calls == [(7, "a/b", "b" * 40)]


async def test_prepare_maps_missing_and_expired_candidates_without_snapshot(tmp_path):
    target = tmp_path / "app"
    target.mkdir()
    engine = make_engine(seed=False)
    with pytest.raises(EngineError) as missing:
        await engine.prepare("c_unknown", str(target))
    assert (missing.value.code, missing.value.message) == (
        "candidate_not_found",
        "Unknown candidate_id; it may have expired or come from another cache. "
        "Call cregit_discover again.",
    )
    engine.store.put(
        record(
            "c_expired",
            expires_at=datetime.now(timezone.utc) - timedelta(seconds=1),
        )
    )
    with pytest.raises(EngineError) as expired:
        await engine.prepare("c_expired", str(target))
    assert (expired.value.code, expired.value.message) == (
        "candidate_expired",
        "Candidate expired; call cregit_discover again.",
    )
    assert engine.snapshots.calls == []


async def test_prepare_maps_cache_errors_safely(tmp_path):
    target = tmp_path / "app"
    target.mkdir()

    class FailingStore:
        def get(self, candidate_id):
            raise CacheError("secret /tmp/private")

    engine = make_engine(tmp_path, store=FailingStore(), seed=False)
    with pytest.raises(EngineError) as exc:
        await engine.prepare("c_x", str(target))
    assert exc.value.code == "cache_error"
    assert "secret" not in exc.value.message
    assert engine.snapshots.calls == []


def _prepare_fixture(**overrides) -> PreparedResult:
    values = {
        "candidate_id": "c_ok",
        "repo": "a/b",
        "commit_sha": "b" * 40,
        "license": LicenseEvidence(spdx="MIT", source="github"),
        "packages": [
            PackageRef(
                name=f"package-component-with-long-name-{index}",
                version="1.0.0",
                ecosystem="python",
                manifest=f"packages/package-component-{index}/pyproject.toml",
            )
            for index in range(12)
        ],
        "target": TargetProfile(ecosystems=["python"], runtimes=["python"]),
        "install": [
            SetupStep(
                command=f"pip install package-{index}" + " " * 12,
                source=f"README.md:{index + 1}",
                origin="readme",
            )
            for index in range(24)
        ]
        + [
            SetupStep(
                command="make build",
                source="pyproject.toml",
                origin="manifest",
            )
        ],
        "env": [
            EnvVar(
                name=f"VAR_{index}",
                required=True,
                purpose="long environment purpose " * 3,
                source=f"README.md:{index + 1}",
            )
            for index in range(24)
        ],
        "entrypoints": [
            EntryPoint(
                name=f"public_function_{index}",
                kind="function",
                path="app.py",
                line=index + 1,
                signature="(value: str) -> str",
            )
            for index in range(30)
        ],
        "findings": [
            Finding(
                code="review_required",
                severity="warning",
                detail="Static evidence requires manual review.",
                source="fixture",
            )
        ],
        "warnings": ["keep_warning"],
        "untrusted": True,
    }
    values.update(overrides)
    return PreparedResult(**values)


def test_fit_prepare_compacts_without_mutating_input_and_preserves_core_fields():
    original = _prepare_fixture()
    assert len(compact_json(original)) > PREPARE_MAX_BYTES
    fitted = fit_prepare(original)
    assert fitted is not original
    assert len(original.entrypoints) == 30
    assert len(original.env) == 24
    assert len(original.install) == 25
    assert len(original.packages) == 12
    assert len(compact_json(fitted)) <= PREPARE_MAX_BYTES
    assert fitted.candidate_id == original.candidate_id
    assert fitted.repo == original.repo
    assert fitted.commit_sha == original.commit_sha
    assert fitted.license == original.license
    assert fitted.target == original.target
    assert fitted.untrusted is True
    assert fitted.findings == original.findings
    assert fitted.warnings == original.warnings
    assert len(fitted.entrypoints) < len(original.entrypoints)
    assert len(fitted.packages) <= 2
    assert any(step.origin == "manifest" for step in fitted.install)


def test_fit_prepare_clears_environment_detail_before_dropping_names():
    original = _prepare_fixture(
        entrypoints=[],
        packages=[],
        install=[],
        env=[
            EnvVar(
                name=f"ONLY_{index}",
                required=True,
                purpose="purpose " * 30,
                source="README.md:1",
            )
            for index in range(8)
        ],
    )
    assert len(compact_json(original)) > PREPARE_MAX_BYTES
    fitted = fit_prepare(original)
    assert len(compact_json(fitted)) <= PREPARE_MAX_BYTES
    assert [item.name for item in fitted.env] == [
        f"ONLY_{index}" for index in range(8)
    ]
    assert all(item.purpose is None and item.required is None for item in fitted.env)


def test_fit_prepare_drops_readme_steps_from_end_and_keeps_manifest_steps():
    original = _prepare_fixture(
        entrypoints=[],
        packages=[],
        env=[],
        install=[
            SetupStep(
                command=f"run-readme-command-{index}" + " " * 40,
                source=f"README.md:{index + 1}",
                origin="readme",
            )
            for index in range(30)
        ]
        + [
            SetupStep(
                command="npm run build",
                source="package.json",
                origin="manifest",
            )
        ],
    )
    assert len(compact_json(original)) > PREPARE_MAX_BYTES
    fitted = fit_prepare(original)
    assert len(compact_json(fitted)) <= PREPARE_MAX_BYTES
    assert fitted.install[-1].origin == "manifest"
    assert fitted.install[-1].command == "npm run build"
    assert [step.command for step in fitted.install if step.origin == "readme"] == [
        step.command
        for step in original.install
        if step.origin == "readme"
    ][: len([step for step in fitted.install if step.origin == "readme"])]


def test_fit_prepare_keeps_findings_and_warnings_when_they_alone_overflow():
    findings = [
        Finding(
            code=f"finding_{index:03d}",
            severity="warning",
            detail="Long deterministic detail " * 8,
            source="fixture",
        )
        for index in range(20)
    ]
    warnings = [f"warning_code_{index:03d}_long" for index in range(20)]
    original = _prepare_fixture(
        entrypoints=[],
        env=[],
        install=[],
        packages=[],
        findings=findings,
        warnings=warnings,
    )
    assert len(compact_json(original)) > PREPARE_MAX_BYTES
    fitted = fit_prepare(original)
    assert fitted.findings == findings
    assert fitted.warnings == warnings
    assert len(compact_json(fitted)) > PREPARE_MAX_BYTES


def test_fit_prepare_preserves_target_profile_when_findings_overflow():
    target_manifest = ManifestSummary(
        path="pyproject.toml",
        ecosystem="python",
        name="app",
        version="1.0.0",
        runtimes=[
            RuntimeFact(name="python", spec=">=3.11", source="pyproject.toml")
        ],
        dependencies=[
            DependencyFact(
                name="requests",
                spec=">=2",
                ecosystem="python",
                scope="runtime",
                source="pyproject.toml",
            )
        ],
        scripts=[
            ScriptFact(
                name="serve",
                command="python -m app",
                source="pyproject.toml",
            )
        ],
        warnings=["target_warning"],
    )
    findings = [
        Finding(
            code=f"finding_{index:03d}",
            severity="warning",
            detail="Long deterministic detail " * 8,
            source="fixture",
        )
        for index in range(20)
    ]
    original = _prepare_fixture(
        target=TargetProfile(
            manifests=[target_manifest],
            ecosystems=["python"],
            runtimes=["python"],
        ),
        entrypoints=[],
        env=[],
        install=[],
        packages=[],
        findings=findings,
        warnings=["keep_warning"],
    )
    assert len(compact_json(original)) > PREPARE_MAX_BYTES
    fitted = fit_prepare(original)
    assert fitted.target == original.target
    assert fitted.target.manifests[0].dependencies == target_manifest.dependencies
    assert fitted.target.manifests[0].scripts == target_manifest.scripts
    assert fitted.findings == findings
    assert fitted.warnings == ["keep_warning"]


def test_fit_prepare_does_not_trim_large_target_manifests():
    target_manifest = ManifestSummary(
        path="pyproject.toml",
        ecosystem="python",
        name="app",
        version="1.0.0",
        runtimes=[
            RuntimeFact(name="python", spec=">=3.11", source="pyproject.toml")
        ],
        dependencies=[
            DependencyFact(
                name=f"dependency-with-long-name-{index:03d}",
                spec=">=1.0.0,<2.0.0",
                ecosystem="python",
                scope="runtime",
                source="pyproject.toml",
            )
            for index in range(60)
        ],
        scripts=[
            ScriptFact(
                name="serve",
                command="python -m app",
                source="pyproject.toml",
            )
        ],
        warnings=["target_warning"],
    )
    original = _prepare_fixture(
        target=TargetProfile(
            manifests=[target_manifest],
            ecosystems=["python"],
            runtimes=["python"],
        ),
        entrypoints=[],
        env=[],
        install=[],
        packages=[],
        findings=[],
        warnings=["keep_warning"],
    )
    assert len(compact_json(original)) > PREPARE_MAX_BYTES
    fitted = fit_prepare(original)
    assert fitted.target == original.target
    assert len(fitted.target.manifests[0].dependencies) == 60
    assert fitted.target.manifests[0].scripts == target_manifest.scripts
    assert fitted.findings == []
    assert fitted.warnings == ["keep_warning"]


async def test_prepare_compacts_large_fixture_under_1350_bytes(tmp_path):
    target = tmp_path / "app"
    target.mkdir()
    (target / "pyproject.toml").write_text(
        '[project]\nname="app"\nrequires-python=">=3.11"\n'
    )
    readme = (
        "# Setup\n"
        "Set API_KEY=topsecretvalue\n"
        "```sh\n"
        + "\n".join(f"pip install package-{index}" for index in range(60))
        + "\n```\n"
        + "\n".join(f"CONFIG_VALUE_{index}=another-secret" for index in range(40))
        + "\n"
    )
    source = "\n".join(
        f"def public_function_{index}(value):\n    return value"
        for index in range(30)
    )
    engine = make_engine(
        snapshot={
            "README.md": readme,
            "app.py": source,
            "pyproject.toml": (
                '[build-system]\nrequires=["setuptools"]\n'
                'build-backend="setuptools.build_meta"\n'
                '[project]\nname="lib"\nversion="1.0.0"\n'
            ),
            "package.json": '{"name":"web","version":"2.0.0"}',
            "requirements.txt": "requests>=2\n",
        }
    )
    result = await engine.prepare("c_ok", str(target))
    dumped = result.model_dump_json()
    assert len(compact_json(result)) <= PREPARE_MAX_BYTES
    assert result.untrusted is True
    assert any(finding.code == "build_runs_code" for finding in result.findings)
    assert "multiple_packages" in result.warnings
    assert "topsecretvalue" not in dumped and "another-secret" not in dumped
    assert [package.name for package in result.packages] == [
        "web",
        "lib",
        "requirements",
    ]
    assert result.warnings == sorted(set(result.warnings))


async def test_prepare_is_deterministic(tmp_path):
    target = tmp_path / "app"
    target.mkdir()
    (target / "pyproject.toml").write_text(
        '[project]\nname="app"\nrequires-python=">=3.11"\n'
    )
    engine = make_engine(
        snapshot={
            "README.md": "# Install\n```sh\npip install lib\n```\n",
            "pyproject.toml": '[project]\nname="lib"\nversion="1"',
            "app.py": "def public_api():\n    pass\n",
        }
    )
    first = await engine.prepare("c_ok", str(target))
    second = await engine.prepare("c_ok", str(target))
    assert first.model_dump() == second.model_dump()
