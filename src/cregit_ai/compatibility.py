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
_IDENTIFIER_SHAPE_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-]*$")
_VERSIONED_SHAPE_RE = re.compile(r"^[A-Z][A-Za-z0-9]*-[0-9]+(\.[0-9]+)?(-(only|or-later))?$")
_OPERATORS = {"AND", "OR", "WITH"}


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
            exc = consume()
            if exc in _OPERATORS or exc in ("(", ")") or not re.match(
                r"^[A-Za-z0-9][A-Za-z0-9.\-+]*$", exc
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
        if not re.match(r"^[A-Za-z0-9][A-Za-z0-9.\-+]*$", tok):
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
    in_allow = low in allow_lower
    if allow_lower:
        if in_allow:
            return "satisfied"
        return "violated"
    # Deny-only mode: a syntactically SPDX-like known identifier that is not
    # denied is acceptable; unusual/unknown names are left unknown.
    if in_allow:
        return "satisfied"
    if _IDENTIFIER_SHAPE_RE.match(token) or _VERSIONED_SHAPE_RE.match(token):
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

    1.  No constraints -> ``not_applicable``.
    2.  Missing / NOASSERTION / malformed syntax -> ``unknown``.
    3.  Deny takes precedence; allow-only requires each selected alternative to
        be allow-listed; OR is satisfied if any operand is satisfied; AND is
        satisfied only when every operand is satisfied.
    """

    if not constraints.license_allow and not constraints.license_deny:
        return "not_applicable"
    if expression is None or not isinstance(expression, str) or not expression.strip():
        return "unknown"

    node = _parse_license_expression(expression)
    if node is None:
        return "unknown"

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


def python_runtime_conflict(
    target_spec: Optional[str], candidate_spec: Optional[str]
) -> Optional[bool]:
    """Three-valued Python specifier conflict check.

    Returns True for a definite conflict, False for definite compatibility,
    and None when either side is missing, malformed, or uses an ambiguous
    operator (e.g. ``!=`` with a wildcard).
    """

    from packaging.specifiers import SpecifierSet

    if target_spec is None or candidate_spec is None:
        return None

    # Conservative: ``!=`` with a wildcard/glob is treated as indeterminate.
    for raw in (target_spec, candidate_spec):
        cleaned = raw.strip()
        for op in (">=", "<=", "!=", ">", "<", "==", "~="):
            if cleaned.startswith(op):
                rest = cleaned[len(op):].strip()
                if op == "!=" and ("*" in rest or "..." in rest):
                    return None
                break

    try:
        target_set = SpecifierSet(target_spec)
        candidate_set = SpecifierSet(candidate_spec)
    except (ValueError, TypeError):
        return None
    if not target_set or not candidate_set:
        return None

    candidates: list[str] = ["3.10", "3.11", "3.12"]
    for spec_set in (target_set, candidate_set):
        for spec in spec_set:
            if spec.version is not None:
                candidates.append(str(spec.version))
            if spec.version and "*" in str(spec.version):
                continue
    seen: set[str] = set()
    ordered: list[str] = []
    for v in candidates:
        if v not in seen:
            seen.add(v)
            ordered.append(v)

    for version in ordered:
        try:
            if version in target_set and version in candidate_set:
                return False
        except Exception:
            continue
    # If unsupported composite/glob operators make bucket testing unreliable,
    # be conservative; simple lower/upper bounds are handled above.
    return True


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
            return None
        # Indeterminate python comparison: flag unverified if node evidence is
        # present, otherwise remain silent rather than inventing conflict.
        if any_node:
            return Finding(
                code="runtime_unverified",
                severity="warning",
                detail="Node runtime range requires manual review.",
                source="runtime_finding",
            )
        return None

    if any_node:
        return Finding(
            code="runtime_unverified",
            severity="warning",
            detail="Node runtime range requires manual review.",
            source="runtime_finding",
        )
    return None
