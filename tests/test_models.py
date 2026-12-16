from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from cregit_ai.models import (
    ActivityEvidence,
    Candidate,
    CandidateRecord,
    Constraints,
    DependencyFact,
    DiscoveryResult,
    EntryPoint,
    EnvVar,
    Finding,
    InspectResult,
    LicenseEvidence,
    ManifestSummary,
    PackageRef,
    PreparedResult,
    ProfileResult,
    RuntimeFact,
    ScriptFact,
    SetupStep,
    Snapshot,
    TextExcerpt,
    WorkspaceProfile,
    validate_queries,
)


def test_constraints_defaults_and_rejects_unknown_fields():
    c = Constraints()
    assert c.runtime is None
    assert c.license_allow == []
    assert c.license_deny == []
    assert c.model_dump() == {"runtime": None, "license_allow": [], "license_deny": []}
    with pytest.raises(ValidationError):
        Constraints(unknown=True)


def test_provenance_source_is_required():
    with pytest.raises(ValidationError):
        DependencyFact(name="requests", spec=">=2", ecosystem="python", scope="runtime")
    with pytest.raises(ValidationError):
        RuntimeFact(name="python", spec=">=3.10")
    with pytest.raises(ValidationError):
        ScriptFact(name="demo", command="demo.cli:main")


def test_import_cregit_ai_is_silent(tmp_path):
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-c", "import cregit_ai"],
        capture_output=True,
        text=True,
        check=True,
        cwd=tmp_path,
    )
    assert result.stdout == ""


def test_constraints_accepts_documented_fields():
    c = Constraints(runtime=">=3.10", license_allow=["MIT"], license_deny=["GPL-3.0-only"])
    assert c.runtime == ">=3.10"
    assert c.license_allow == ["MIT"]
    assert c.license_deny == ["GPL-3.0-only"]


def test_validate_queries_is_exported_here_too():
    assert validate_queries(["abc"]) == ["abc"]


def test_core_contract_models_roundtrip():
    dep = DependencyFact(
        name="requests",
        spec=">=2",
        ecosystem="python",
        scope="runtime",
        source="pyproject.toml",
    )
    runtime = RuntimeFact(name="python", spec=">=3.10", source="pyproject.toml")
    script = ScriptFact(name="demo", command="demo.cli:main", source="pyproject.toml")
    manifest = ManifestSummary(
        path="pyproject.toml",
        ecosystem="python",
        name="demo",
        version="1.0",
        runtimes=[runtime],
        dependencies=[dep],
        scripts=[script],
        build_backend="hatchling.build",
        warnings=[],
    )
    excerpt = TextExcerpt(path="README.md", text="Install", line_start=1, line_end=1, truncated=False)
    inspect = InspectResult(
        candidate_id="c_abc",
        repo="a/b",
        commit_sha="a" * 40,
        ecosystem="python",
        manifests=[manifest],
        readme=[excerpt],
        warnings=[],
    )
    assert InspectResult.model_validate_json(inspect.model_dump_json()) == inspect

    profile = ProfileResult(
        manifest_paths=["pyproject.toml"],
        ecosystems=["python"],
        runtimes=["python"],
        dependencies=[dep],
        warnings=["warning_code"],
    )
    assert profile.model_dump(mode="json")["dependencies"][0]["name"] == "requests"
    assert ProfileResult().model_dump() == {
        "manifest_paths": [],
        "ecosystems": [],
        "runtimes": [],
        "dependencies": [],
        "warnings": [],
    }


def test_candidate_and_discovery_models():
    candidate = Candidate(
        candidate_id="c_abc",
        repo="a/b",
        description="A library",
        stars=10,
        license=LicenseEvidence(spdx="MIT", source="github"),
        activity=ActivityEvidence(last_push="2026-12-16", archived=False),
        warnings=[],
    )
    result = DiscoveryResult(ecosystem="python", candidates=[candidate], warnings=[])
    assert DiscoveryResult.model_validate_json(result.model_dump_json()) == result
    empty = DiscoveryResult(ecosystem="npm")
    assert empty.ecosystem == "npm"
    assert empty.candidates == []
    assert empty.warnings == []


def test_literal_fields_are_enforced():
    with pytest.raises(ValidationError):
        DependencyFact(name="x", spec=None, ecosystem="ruby", scope="runtime", source="requirements.txt")
    with pytest.raises(ValidationError):
        DependencyFact(name="x", spec=None, ecosystem="python", scope="bogus", source="requirements.txt")
    with pytest.raises(ValidationError):
        LicenseEvidence(spdx=None, source="manifest")
    with pytest.raises(ValidationError):
        RuntimeFact(name="ruby", spec=">=3", source="pyproject.toml")
    with pytest.raises(ValidationError):
        Finding(code="x", severity="fatal", detail="d", source="s")
    with pytest.raises(ValidationError):
        EntryPoint(name="x", kind="variable", path="x.py", line=1, signature=None)
    with pytest.raises(ValidationError):
        SetupStep(command="pip install x", source="README.md:1", origin="web")


def test_prepared_result_defaults_and_target():
    prepared = PreparedResult(
        candidate_id="c_abc",
        repo="a/b",
        commit_sha="b" * 40,
        license=LicenseEvidence(spdx=None, source="unknown"),
        packages=[
            PackageRef(name="lib", version="1.0", ecosystem="python", manifest="pyproject.toml")
        ],
        target={
            "manifests": [],
            "ecosystems": ["python"],
            "runtimes": ["python"],
        },
        install=[SetupStep(command="pip install lib", source="README.md:2", origin="readme")],
        env=[EnvVar(name="API_KEY", required=True, purpose="Auth", source="README.md:3")],
        entrypoints=[EntryPoint(name="lib.f", kind="function", path="lib.py", line=1, signature="()")],
        findings=[Finding(code="license_unknown", severity="warning", detail="d", source="s")],
        warnings=["warning_code"],
    )
    assert prepared.untrusted is True
    assert prepared.target.ecosystems == ["python"]
    assert prepared.target.runtimes == ["python"]
    assert prepared.target.manifests == []
    assert PreparedResult.model_validate_json(prepared.model_dump_json()) == prepared
    with pytest.raises(ValidationError):
        PreparedResult(
            candidate_id="c_abc",
            repo="a/b",
            commit_sha="b" * 40,
            license=LicenseEvidence(spdx=None, source="unknown"),
            untrusted=False,
        )


def test_internal_models():
    now = datetime.now(timezone.utc)
    candidate = Candidate(
        candidate_id="c_abc",
        repo="a/b",
        description="d",
        stars=1,
        license=LicenseEvidence(spdx="MIT", source="github"),
        activity=ActivityEvidence(last_push="2026-12-16", archived=False),
        warnings=[],
    )
    record = CandidateRecord(
        candidate_id="c_abc",
        repo_id=7,
        repo="a/b",
        commit_sha="a" * 40,
        ecosystem="python",
        constraints=Constraints(license_allow=["MIT"]),
        candidate=candidate,
        expires_at=now,
    )
    assert CandidateRecord.model_validate_json(record.model_dump_json()) == record

    workspace = WorkspaceProfile(
        root="/tmp/project",
        manifests=[],
        top_level_dirs=["src"],
        warnings=[],
    )
    assert workspace.root == Path("/tmp/project")
    assert workspace.model_dump(mode="json")["root"] == "/tmp/project"

    snapshot = Snapshot(commit_sha="a" * 40, files={"README.md": "hello"}, warnings=[])
    assert Snapshot.model_validate_json(snapshot.model_dump_json()) == snapshot


def test_all_models_forbid_extra_fields():
    with pytest.raises(ValidationError):
        ProfileResult(unexpected=True)
    with pytest.raises(ValidationError):
        LicenseEvidence(spdx="MIT", source="github", extra="no")
    with pytest.raises(ValidationError):
        CandidateRecord(
            candidate_id="c_x",
            repo_id=1,
            repo="a/b",
            commit_sha="a" * 40,
            ecosystem="python",
            constraints=Constraints(),
            candidate=Candidate(
                candidate_id="c_x",
                repo="a/b",
                description="",
                stars=0,
                license=LicenseEvidence(spdx=None, source="unknown"),
                activity=ActivityEvidence(last_push="2026-12-16", archived=False),
            ),
            expires_at=datetime.now(timezone.utc),
            extra_field=1,
        )
