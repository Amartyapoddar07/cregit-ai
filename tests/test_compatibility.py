"""Tests for conservative license and runtime compatibility checks."""

from __future__ import annotations

from cregit_ai.compatibility import (
    license_finding,
    license_status,
    python_runtime_conflict,
    runtime_finding,
)
from cregit_ai.models import Constraints, RuntimeFact


# ---------------------------------------------------------------------------
# license_status
# ---------------------------------------------------------------------------


def test_dual_license_constraints_are_conservative():
    c = Constraints(license_deny=["GPL-3.0-only"])
    assert license_status("MIT OR GPL-3.0-only", c) == "satisfied"
    assert license_status("MIT AND GPL-3.0-only", c) == "violated"
    assert license_status("NOASSERTION", c) == "unknown"


def test_no_constraints_is_not_applicable():
    c = Constraints()
    assert license_status("MIT", c) == "not_applicable"
    assert license_status("Unlicense", c) == "not_applicable"
    # Missing/unparseable evidence stays unknown even without constraints.
    assert license_status(None, c) == "unknown"
    assert license_status("NOASSERTION", c) == "unknown"


def test_malformed_spdx_is_unknown():
    c = Constraints(license_deny=["GPL-3.0-only"])
    for expr in (None, "", "   ", "NOASSERTION", "NONE", "MIT OR", "MIT AND (", "MIT WITH"):
        assert license_status(expr, c) == "unknown"


def test_with_and_parentheses():
    c = Constraints(license_deny=["GPL-2.0-only"])
    assert license_status("(MIT OR GPL-2.0-only) AND Apache-2.0", c) == "satisfied"
    assert license_status("GPL-2.0-only WITH Classpath-exception-2.0", c) == "violated"
    assert license_status("MIT WITH", c) == "unknown"
    assert license_status("(MIT OR GPL-2.0-only) WITH Classpath-exception-2.0", c) == "unknown"


def test_allow_only_and_allow_plus_deny_rules():
    allow = Constraints(license_allow=["MIT", "Apache-2.0"])
    assert license_status("MIT", allow) == "satisfied"
    assert license_status("MIT OR Apache-2.0", allow) == "satisfied"
    assert license_status("MIT AND Apache-2.0", allow) == "satisfied"
    assert license_status("BSD-3-Clause", allow) == "violated"
    both = Constraints(license_allow=["MIT"], license_deny=["MIT"])
    assert license_status("MIT", both) == "violated"


def test_unknown_identifier_returns_unknown():
    c = Constraints(license_deny=["GPL-3.0-only"])
    assert license_status("MIT", c) == "satisfied"
    assert license_status("GPL-3.0-only", c) == "violated"
    assert license_status("Some-Made-Up-License", c) == "unknown"


def test_mixed_case_known_spdx_ids_are_recognized_in_deny_only_mode():
    c = Constraints(license_deny=["GPL-3.0-only"])
    assert license_status("BSD-3-Clause", c) == "satisfied"
    assert license_status("Apache-2.0", c) == "satisfied"


# ---------------------------------------------------------------------------
# license_finding
# ---------------------------------------------------------------------------


def test_license_finding_returns_none_when_satisfied_or_not_applicable():
    assert license_finding("MIT", Constraints()) is None
    assert license_finding("MIT", Constraints(license_deny=["GPL-3.0-only"])) is None
    # Missing/unparseable license still yields a warning.
    missing = license_finding(None, Constraints(license_deny=["GPL-3.0-only"]))
    assert missing is not None
    assert missing.code == "license_unknown"
    assert missing.severity == "warning"
    missing_unconstrained = license_finding(None, Constraints())
    assert missing_unconstrained is not None
    assert missing_unconstrained.code == "license_unknown"
    assert missing_unconstrained.severity == "warning"


def test_license_finding_denied_is_blocking():
    c = Constraints(license_deny=["GPL-3.0-only"])
    finding = license_finding("GPL-3.0-only", c)
    assert finding is not None
    assert finding.code == "license_denied"
    assert finding.severity == "blocking"
    assert "GPL-3.0-only" in finding.detail


# ---------------------------------------------------------------------------
# python_runtime_conflict
# ---------------------------------------------------------------------------


def test_python_runtime_conflict_is_three_valued():
    assert python_runtime_conflict(">=3.11", "<3.11") is True
    assert python_runtime_conflict(">=3.10", "<3.12") is False
    assert python_runtime_conflict("!=3.11.*", "==3.11.4") is None


def test_python_runtime_conflict_uses_interval_intersection():
    # Narrow overlapping windows are not falsely reported as conflicts.
    assert python_runtime_conflict(">3.10,<3.11", ">=3.10,<3.11") is False
    assert python_runtime_conflict(">=3.11,<3.12", ">3.11.4,<3.11.9") is False
    # Composite/ambiguous/unconfirmed operators stay indeterminate.
    assert python_runtime_conflict(">=3.8,!=3.11.*", "==3.11.4") is None
    assert python_runtime_conflict("===3.11", ">=3.10") is None
    # Compatible-release (~=) expansion and wildcard equality.
    assert python_runtime_conflict("~=3.11.2", ">=3.12") is True
    assert python_runtime_conflict("~=3.11.2", ">=3.11,<3.12") is False
    assert python_runtime_conflict("==3.11.*", ">=3.12") is True
    assert python_runtime_conflict("==3.11.*", "==3.11.4") is False


def test_python_runtime_conflict_missing_or_malformed():
    assert python_runtime_conflict(None, ">=3.11") is None
    assert python_runtime_conflict(">=3.11", None) is None
    assert python_runtime_conflict(None, None) is None
    assert python_runtime_conflict(">=bogus", ">=3.10") is None


# ---------------------------------------------------------------------------
# runtime_finding
# ---------------------------------------------------------------------------


def test_npm_runtime_is_unverified_not_invented():
    finding = runtime_finding(
        [RuntimeFact(name="node", spec=">=20", source="package.json")],
        [RuntimeFact(name="node", spec=">=18", source="package.json")],
    )
    assert finding and finding.code == "runtime_unverified"
    assert finding.severity == "warning"


def test_runtime_finding_python_conflict_is_blocking():
    finding = runtime_finding(
        [RuntimeFact(name="python", spec=">=3.11,<3.12", source="pyproject.toml")],
        [RuntimeFact(name="python", spec=">=3.12", source="pyproject.toml")],
    )
    assert finding is not None
    assert finding.code == "runtime_mismatch"
    assert finding.severity == "blocking"


def test_runtime_finding_python_compatible():
    finding = runtime_finding(
        [RuntimeFact(name="python", spec=">=3.10", source="setup.py")],
        [RuntimeFact(name="python", spec=">=3.10", source="setup.py")],
    )
    assert finding is None


def test_runtime_finding_keeps_node_warning_with_compatible_python():
    finding = runtime_finding(
        [
            RuntimeFact(name="python", spec=">=3.10", source="setup.py"),
            RuntimeFact(name="node", spec=">=20", source="package.json"),
        ],
        [
            RuntimeFact(name="python", spec=">=3.10", source="setup.py"),
            RuntimeFact(name="node", spec=">=18", source="package.json"),
        ],
    )
    assert finding is not None
    assert finding.code == "runtime_unverified"
    assert finding.severity == "warning"


def test_runtime_finding_indeterminate_python_is_unverified():
    finding = runtime_finding(
        [RuntimeFact(name="python", spec="!=3.11.*", source="pyproject.toml")],
        [RuntimeFact(name="python", spec="==3.11.4", source="pyproject.toml")],
    )
    assert finding is not None
    assert finding.code == "runtime_unverified"
    assert finding.severity == "warning"


def test_runtime_finding_missing_runtime_facts():
    assert runtime_finding([], []) is None
    assert (
        runtime_finding(
            [RuntimeFact(name="python", spec=">=3.10", source="setup.py")], []
        )
        is None
    )
    assert (
        runtime_finding(
            [], [RuntimeFact(name="python", spec=">=3.10", source="setup.py")]
        )
        is None
    )
