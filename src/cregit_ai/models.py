"""Domain models and input validation for cregit-ai."""

from __future__ import annotations

import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field

Ecosystem = Literal["python", "npm"]
FindingSeverity = Literal["blocking", "warning", "info"]
DependencyScope = Literal["runtime", "dev", "optional", "peer", "unknown"]
LicenseSource = Literal["github", "license_file", "unknown"]
RuntimeName = Literal["python", "node"]
ScriptOrigin = Literal["readme", "manifest"]
EntryPointKind = Literal["function", "class", "module", "bin", "export"]

MIN_QUERY_LENGTH = 3
MAX_QUERY_LENGTH = 200
MAX_QUERIES = 5


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


def validate_queries(queries: Sequence[str]) -> list[str]:
    """Validate and deduplicate search queries while preserving first-seen order."""

    if isinstance(queries, (str, bytes)):
        raise ValueError("queries must be a sequence of search strings")
    try:
        items = list(queries)
    except TypeError:
        raise ValueError("queries must be a sequence of search strings") from None
    if not 1 <= len(items) <= MAX_QUERIES:
        raise ValueError(f"queries must contain between 1 and {MAX_QUERIES} entries")
    normalized: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, str):
            raise ValueError("each query must be a string")
        if any(unicodedata.category(ch) == "Cc" for ch in item):
            raise ValueError("queries must not contain control characters")
        query = item.strip()
        if not MIN_QUERY_LENGTH <= len(query) <= MAX_QUERY_LENGTH:
            raise ValueError(
                f"each query must be between {MIN_QUERY_LENGTH} and {MAX_QUERY_LENGTH} characters"
            )
        if query not in seen:
            seen.add(query)
            normalized.append(query)
    return normalized


class Constraints(StrictModel):
    runtime: str | None = None
    license_allow: list[str] = Field(default_factory=list)
    license_deny: list[str] = Field(default_factory=list)


class LicenseEvidence(StrictModel):
    spdx: str | None = None
    source: LicenseSource = "unknown"


class ActivityEvidence(StrictModel):
    last_push: str
    archived: bool


class Candidate(StrictModel):
    candidate_id: str
    repo: str
    description: str
    stars: int
    license: LicenseEvidence
    activity: ActivityEvidence
    warnings: list[str] = Field(default_factory=list)


class DependencyFact(StrictModel):
    name: str
    spec: str | None = None
    ecosystem: Ecosystem
    scope: DependencyScope = "unknown"
    source: str


class RuntimeFact(StrictModel):
    name: RuntimeName
    spec: str | None = None
    source: str


class ScriptFact(StrictModel):
    name: str
    command: str
    source: str


class ManifestSummary(StrictModel):
    path: str
    ecosystem: Ecosystem
    name: str | None = None
    version: str | None = None
    runtimes: list[RuntimeFact] = Field(default_factory=list)
    dependencies: list[DependencyFact] = Field(default_factory=list)
    scripts: list[ScriptFact] = Field(default_factory=list)
    build_backend: str | None = None
    warnings: list[str] = Field(default_factory=list)


class TextExcerpt(StrictModel):
    path: str
    text: str
    line_start: int
    line_end: int
    truncated: bool = False


class InspectResult(StrictModel):
    candidate_id: str
    repo: str
    commit_sha: str
    ecosystem: Ecosystem
    manifests: list[ManifestSummary] = Field(default_factory=list)
    readme: list[TextExcerpt] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ProfileResult(StrictModel):
    manifest_paths: list[str] = Field(default_factory=list)
    ecosystems: list[Ecosystem] = Field(default_factory=list)
    runtimes: list[str] = Field(default_factory=list)
    dependencies: list[DependencyFact] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class SetupStep(StrictModel):
    command: str
    source: str
    origin: ScriptOrigin


class EnvVar(StrictModel):
    name: str
    required: bool | None = None
    purpose: str | None = None
    source: str


class EntryPoint(StrictModel):
    name: str
    kind: EntryPointKind
    path: str
    line: int | None = None
    signature: str | None = None


class Finding(StrictModel):
    code: str
    severity: FindingSeverity
    detail: str
    source: str


class PackageRef(StrictModel):
    name: str
    version: str | None = None
    ecosystem: Ecosystem
    manifest: str


class TargetProfile(StrictModel):
    manifests: list[ManifestSummary] = Field(default_factory=list)
    ecosystems: list[Ecosystem] = Field(default_factory=list)
    runtimes: list[str] = Field(default_factory=list)


class PreparedResult(StrictModel):
    candidate_id: str
    repo: str
    commit_sha: str
    license: LicenseEvidence
    packages: list[PackageRef] = Field(default_factory=list)
    target: TargetProfile = Field(default_factory=TargetProfile)
    install: list[SetupStep] = Field(default_factory=list)
    env: list[EnvVar] = Field(default_factory=list)
    entrypoints: list[EntryPoint] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    untrusted: Literal[True] = True


class DiscoveryResult(StrictModel):
    ecosystem: Ecosystem
    candidates: list[Candidate] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class CandidateRecord(StrictModel):
    candidate_id: str
    repo_id: int
    repo: str
    commit_sha: str
    ecosystem: Ecosystem
    constraints: Constraints
    candidate: Candidate
    expires_at: datetime


class WorkspaceProfile(StrictModel):
    root: Path
    manifests: list[ManifestSummary] = Field(default_factory=list)
    top_level_dirs: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class Snapshot(StrictModel):
    commit_sha: str
    files: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
