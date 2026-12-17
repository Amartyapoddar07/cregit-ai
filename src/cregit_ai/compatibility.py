"""Conservative license and runtime compatibility checks for cregit-ai v1.

No LLM in the server.  Every function returns stable, deterministic evidence
without legal advice or compatibility guarantees.  All findings carry a source
path and a stable finding code; no tracebacks or secrets escape.
"""

from __future__ import annotations

import re
from typing import Literal, Optional, Sequence

from .models import (
    Constraints,
    Finding,
    RuntimeFact,
)

Status = Literal["satisfied", "violated", "unknown", "not_applicable"]

_TOKEN_RE = re.compile(r"\(|\)|[A-Za-z0-9][A-Za-z0-9.\-+]*|\S")
_OPERATORS = {"AND", "OR", "WITH"}
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-+]*$")

# Common SPDX identifiers recognized in deny-only mode when no allow-list is
# present.  Mixed-case IDs cannot be distinguished by shape alone, so a small
# conservative known set is used rather than guessing.
_KNOWN_DENY_ONLY_IDS = {
    "0bsd",
    "agpl-3.0-only",
    "agpl-3.0-or-later",
    "apache-1.1",
    "apache-2.0",
    "artistic-2.0",
    "bsd-2-clause",
    "bsd-3-clause",
    "bsd-4-clause",
    "bsl-1.0",
    "cc-by-4.0",
    "cc-by-sa-4.0",
    "cc0-1.0",
    "epl-2.0",
    "eupl-1.2",
    "gpl-2.0-only",
    "gpl-2.0-or-later",
    "gpl-3.0-only",
    "gpl-3.0-or-later",
    "isc",
    "lgpl-2.1-only",
    "lgpl-2.1-or-later",
    "lgpl-3.0-only",
    "lgpl-3.0-or-later",
    "mit",
    "mpl-1.1",
    "mpl-2.0",
    "unlicense",
    "wtfpl",
    "zlib",
}


# ---------------------------------------------------------------------------
# SPDX expression parser (tokenizer + recursive descent)
# ---------------------------------------------------------------------------


def _tokenize(expression: str) -> list[str]:
    return _TOKEN_RE.findall(expression)


class _ParseError(ValueError):
    pass


def _parse_spdx_tokens(tokens: list[str]):
    pos = 0

    def peek() -> Optional[str]:
        return tokens[pos] if pos < len(tokens) else None

    def consume() -> str:
        nonlocal pos
        if pos >= len(tokens):
            raise _ParseError("unexpected end of expression")
        tok = tokens[pos]
        pos += 1
        return tok

    def parse_or():
        node = parse_and()
        while peek() == "OR":
            consume()
            node = ("OR", node, parse_and())
        return node

    def parse_and():
        node = parse_with()
        while peek() == "AND":
            consume()
            node = ("AND", node, parse_with())
        return node

    def parse_with():
        node = parse_atom()
        if peek() == "WITH":
            consume()
            if node[0] != "LICENSE":
                raise _ParseError("WITH requires a simple license identifier")
            exc = consume()
            if (
                exc in _OPERATORS
                or exc in ("(", ")")
                or not _IDENTIFIER_RE.match(exc)
            ):
                raise _ParseError("invalid WITH exception")
            node = ("WITH", node, exc)
        return node

    def parse_atom():
        tok = consume()
        if tok == "(":
            inner = parse_or()
            if consume() != ")":
                raise _ParseError("unclosed parenthesis")
            return inner
        if tok == ")" or tok in _OPERATORS:
            raise _ParseError("unexpected token")
        if not _IDENTIFIER_RE.match(tok):
            raise _ParseError("invalid identifier")
        return ("LICENSE", tok)

    node = parse_or()
    if pos != len(tokens):
        raise _ParseError("trailing tokens")
    return node


def _parse_license_expression(expression: Optional[str]):
    """Parse an SPDX expression into an AST node, or return None if malformed."""

    if not isinstance(expression, str):
        return None
    expr = expression.strip()
    if not expr:
        return None
    if expr.upper() in {"NOASSERTION", "NONE"}:
        return ("UNKNOWN",)
    tokens = _tokenize(expr)
    if not tokens:
        return None
    try:
        return _parse_spdx_tokens(tokens)
    except _ParseError:
        return None
    except Exception:
        return None


def _identifier_status(token: str, allow_lower: set[str], deny_lower: set[str]) -> Status:
    low = token.lower()
    if low in {"noassertion", "none"}:
        return "unknown"
    if low in deny_lower:
        return "violated"
    if allow_lower:
        return "satisfied" if low in allow_lower else "violated"
    # Deny-only mode: a non-denied identifier is accepted only when it is a
    # recognizable SPDX-like name; otherwise stay conservative and unknown.
    if low in _KNOWN_DENY_ONLY_IDS:
        return "satisfied"
    if re.match(r"^[A-Z][A-Z0-9.\-]*$", token) or re.match(
        r"^[A-Z][A-Za-z0-9]*-[0-9]+(\.[0-9]+)?(-(only|or-later))?$", token
    ):
        return "satisfied"
    return "unknown"


def _evaluate(node, allow_lower: set[str], deny_lower: set[str]) -> Status:
    kind = node[0]
    if kind == "UNKNOWN":
        return "unknown"
    if kind == "LICENSE":
        return _identifier_status(node[1], allow_lower, deny_lower)
    if kind == "WITH":
        return _evaluate(node[1], allow_lower, deny_lower)
    if kind == "AND":
        left = _evaluate(node[1], allow_lower, deny_lower)
        right = _evaluate(node[2], allow_lower, deny_lower)
        if left == "violated" or right == "violated":
            return "violated"
        if left == "unknown" or right == "unknown":
            return "unknown"
        return "satisfied"
    if kind == "OR":
        left = _evaluate(node[1], allow_lower, deny_lower)
        right = _evaluate(node[2], allow_lower, deny_lower)
        if left == "satisfied" or right == "satisfied":
            return "satisfied"
        if left == "violated" and right == "violated":
            return "violated"
        return "unknown"
    return "unknown"


def license_status(expression: Optional[str], constraints: Constraints) -> Status:
    """Conservative license-status check.

    1.  Missing / NOASSERTION / malformed syntax -> ``unknown`` (still yields
        a warning even when no constraints are supplied).
    2.  No constraints on a parseable expression -> ``not_applicable``.
    3.  Deny takes precedence; allow-only requires each selected alternative to
        be allow-listed; OR is satisfied if any operand is satisfied; AND is
        satisfied only when every operand is satisfied.
    """

    if expression is None or not isinstance(expression, str) or not expression.strip():
        return "unknown"

    node = _parse_license_expression(expression)
    if node is None or node == ("UNKNOWN",):
        return "unknown"

    if not constraints.license_allow and not constraints.license_deny:
        return "not_applicable"

    allow_lower = {a.lower() for a in constraints.license_allow}
    deny_lower = {d.lower() for d in constraints.license_deny}
    return _evaluate(node, allow_lower, deny_lower)


def license_finding(expression: Optional[str], constraints: Constraints) -> Optional[Finding]:
    """Return a finding for denied/unknown license status, else ``None``."""

    status = license_status(expression, constraints)
    if status in ("not_applicable", "satisfied"):
        return None
    if status == "violated":
        return Finding(
            code="license_denied",
            severity="blocking",
            detail=f"License expression violates constraints: {expression}",
            source="license_expression",
        )
    return Finding(
        code="license_unknown",
        severity="warning",
        detail=f"License expression could not be determined: {expression}",
        source="license_expression",
    )


# ---------------------------------------------------------------------------
# Python runtime conflict
# ---------------------------------------------------------------------------


def _specifier_interval(spec):
    """Return ((lower_version, lower_inclusive), (upper_version, upper_inclusive)).

    Returns ``None`` for unsupported/ambiguous operators (including any
    inequality ``!=`` and ``===``).  ``None`` inside a bound means unbounded.
    """

    from packaging.version import InvalidVersion, Version

    op = spec.operator
    raw = spec.version
    try:
        if op == "==":
            if raw.endswith(".*"):
                base = raw[:-2]
                version = Version(base)
                release = list(version.release)
                if not release:
                    return None
                upper_release = release[:-1] + [release[-1] + 1]
                upper = Version(".".join(str(part) for part in upper_release))
                return ((version, True), (upper, False))
            version = Version(raw)
            return ((version, True), (version, True))
        if op == "~=":
            version = Version(raw)
            release = list(version.release)
            if len(release) < 2:
                return None
            prefix = release[:-1]
            upper_release = prefix[:-1] + [prefix[-1] + 1]
            upper = Version(".".join(str(part) for part in upper_release))
            return ((version, True), (upper, False))
        if op in (">=", ">"):
            version = Version(raw)
            return ((version, op == ">="), None)
        if op in ("<=", "<"):
            version = Version(raw)
            return (None, (version, op == "<="))
    except (InvalidVersion, ValueError, TypeError):
        return None
    return None


def _merge_lower(current, candidate):
    if candidate is None:
        return current
    if current is None:
        return candidate
    cur_version, cur_inclusive = current
    new_version, new_inclusive = candidate
    if new_version > cur_version:
        return candidate
    if new_version == cur_version:
        return (cur_version, cur_inclusive and new_inclusive)
    return current


def _merge_upper(current, candidate):
    if candidate is None:
        return current
    if current is None:
        return candidate
    cur_version, cur_inclusive = current
    new_version, new_inclusive = candidate
    if new_version < cur_version:
        return candidate
    if new_version == cur_version:
        return (cur_version, cur_inclusive and new_inclusive)
    return current


def python_runtime_conflict(
    target_spec: Optional[str], candidate_spec: Optional[str]
) -> Optional[bool]:
    """Three-valued Python specifier conflict check.

    Returns True for a definite conflict, False for definite compatibility,
    and None when either side is missing, malformed, or uses an unsupported
    operator (e.g. ``!=`` or ``===``).
    """

    from packaging.specifiers import InvalidSpecifier, SpecifierSet

    if target_spec is None or candidate_spec is None:
        return None
    if not isinstance(target_spec, str) or not isinstance(candidate_spec, str):
        return None
    if not target_spec.strip() or not candidate_spec.strip():
        return None

    try:
        target_set = SpecifierSet(target_spec)
        candidate_set = SpecifierSet(candidate_spec)
    except (InvalidSpecifier, ValueError, TypeError):
        return None
    if not target_set or not candidate_set:
        return None

    lower = None
    upper = None
    for spec_set in (target_set, candidate_set):
        for spec in spec_set:
            interval = _specifier_interval(spec)
            if interval is None:
                return None
            lower = _merge_lower(lower, interval[0])
            upper = _merge_upper(upper, interval[1])

    if lower is not None and upper is not None:
        lower_version, lower_inclusive = lower
        upper_version, upper_inclusive = upper
        if lower_version > upper_version:
            return True
        if lower_version == upper_version and not (lower_inclusive and upper_inclusive):
            return True
    return False


# ---------------------------------------------------------------------------
# Runtime finding
# ---------------------------------------------------------------------------


def runtime_finding(
    target_runtimes: Sequence[RuntimeFact],
    candidate_runtimes: Sequence[RuntimeFact],
) -> Optional[Finding]:
    """Report conservative Python conflicts or unverified Node runtimes."""

    target_list = list(target_runtimes)
    candidate_list = list(candidate_runtimes)
    if not target_list and not candidate_list:
        return None

    def first_python(facts: Sequence[RuntimeFact]) -> Optional[RuntimeFact]:
        for fact in facts:
            if fact.name == "python":
                return fact
        return None

    def has_node(facts: Sequence[RuntimeFact]) -> bool:
        return any(fact.name == "node" for fact in facts)

    target_py = first_python(target_list)
    candidate_py = first_python(candidate_list)
    any_node = has_node(target_list) or has_node(candidate_list)

    if target_py is not None and candidate_py is not None:
        conflict = python_runtime_conflict(target_py.spec, candidate_py.spec)
        if conflict is True:
            return Finding(
                code="runtime_mismatch",
                severity="blocking",
                detail="Python runtime constraints do not overlap.",
                source="runtime_finding",
            )
        if conflict is False:
            if any_node:
                return Finding(
                    code="runtime_unverified",
                    severity="warning",
                    detail="Node runtime range requires manual review.",
                    source="runtime_finding",
                )
            return None
        return Finding(
            code="runtime_unverified",
            severity="warning",
            detail="Python runtime constraints could not be compared; manual review required.",
            source="runtime_finding",
        )

    if any_node:
        return Finding(
            code="runtime_unverified",
            severity="warning",
            detail="Node runtime range requires manual review.",
            source="runtime_finding",
        )
    return None
