"""Dev-only deterministic contract checks for compact cregit-ai output fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import tiktoken

from cregit_ai.models import DiscoveryResult, PreparedResult, ProfileResult

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"


def test_fixture_token_budgets():
    enc = tiktoken.get_encoding("cl100k_base")
    profile_path = FIXTURE_DIR / "profile.json"
    discovery_path = FIXTURE_DIR / "discovery.json"
    prepare_path = FIXTURE_DIR / "prepare.json"
    profile_text = profile_path.read_text(encoding="utf-8")
    discovery_text = discovery_path.read_text(encoding="utf-8")
    prepare_text = prepare_path.read_text(encoding="utf-8")
    profile = ProfileResult.model_validate_json(profile_text)
    discovery = DiscoveryResult.model_validate_json(discovery_text)
    prepared = PreparedResult.model_validate_json(prepare_text)

    assert len(profile.model_dump_json().encode()) <= 650
    assert len(discovery.model_dump_json().encode()) <= 650
    assert len(prepared.model_dump_json().encode()) <= 1350
    assert len(enc.encode(discovery.model_dump_json())) < 250
    assert len(enc.encode(prepared.model_dump_json())) < 600

    # Profile fixture carries dependencies and a real runtime warning code.
    assert profile.dependencies
    assert profile.warnings == ["unsupported_pyproject_layout"]
    assert profile.runtimes == ["python", "node"]
    pytest_dep = next(dep for dep in profile.dependencies if dep.name == "pytest")
    assert pytest_dep.scope == "optional"

    # Discovery fixture has three candidates including one with a warning.
    assert len(discovery.candidates) == 3
    assert any("license_unknown" in candidate.warnings for candidate in discovery.candidates)
    assert discovery.warnings == ["license_unknown", "runtime_unverified"]

    # Prepared fixture carries representative runtime findings, warnings, two
    # packages, entry points, and observed setup commands in the untrusted
    # blueprint. Assert exact fixture cardinality so coverage cannot silently
    # shrink.
    assert prepared.findings
    assert [finding.code for finding in prepared.findings] == [
        "license_denied",
        "install_script_runs_code",
        "remote_code_instruction",
    ]
    assert prepared.warnings == ["multiple_packages", "runtime_unverified"]
    assert len(prepared.packages) == 2
    assert len(prepared.entrypoints) == 2
    assert len(prepared.install) == 2
    assert prepared.untrusted is True

    # Fixtures are compact single-line JSON with no pretty-print whitespace,
    # and each round-trips to the canonical compact model encoding.
    for model, text in (
        (profile, profile_text),
        (discovery, discovery_text),
        (prepared, prepare_text),
    ):
        compact = model.model_dump_json()
        assert text == compact
        assert "\n" not in text
        assert text == json.dumps(
            json.loads(text), separators=(",", ":"), ensure_ascii=False
        )
