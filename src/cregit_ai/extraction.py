"""Bounded, read-only evidence extraction from an in-memory file mapping."""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from .compatibility import license_finding, runtime_finding
from .manifests import WARNING_REMOTE_DEPENDENCY
from .models import (
    Constraints,
    EntryPoint,
    EnvVar,
    Finding,
    ManifestSummary,
    RuntimeFact,
    SetupStep,
    TextExcerpt,
)

WARNING_PYTHON_PARSE_ERROR = "python_parse_error"
WARNING_NPM_PARSE_ERROR = "npm_parse_error"
WARNING_ENTRYPOINTS_TRUNCATED = "entrypoints_truncated"
WARNING_MISSING_ENTRYPOINT_PATH = "missing_entrypoint_path"
WARNING_INVALID_ENTRYPOINT_PATH = "invalid_entrypoint_path"

_README_PRIORITY = {
    "readme.md": 0,
    "readme.rst": 1,
    "readme.txt": 2,
    "readme": 3,
}
_ENV_EXAMPLE_BASENAMES = frozenset({".env.example", ".env.sample"})
_HEADING_KEYWORDS = (
    "install",
    "setup",
    "quickstart",
    "usage",
    "configuration",
    "environment",
    "development",
    "build",
)

_MD_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)[ \t]*#*[ \t]*$")
_RST_UNDERLINE_RE = re.compile(r"^([=\-~^\"'+*#`<>_:.])\1{2,}[ \t]*$")
_RST_LEVELS = {
    "=": 1,
    "-": 2,
    "~": 3,
    "^": 4,
    '"': 5,
    "'": 6,
    "+": 7,
    "*": 7,
    "#": 7,
    "`": 7,
    "<": 7,
    ">": 7,
    "_": 7,
    ":": 7,
    ".": 7,
}

_FENCE_RE = re.compile(r"^(`{3,}|~{3,})(.*)$")
_ENV_KEY_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_ASSIGN_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Z][A-Z0-9_]*)[ \t]*=")
_GETENV_RE = re.compile(
    r"os\.getenv\(\s*[\"']([A-Z][A-Z0-9_]*)[\"']\s*(?:,|\))"
)
_ENVIRON_RE = re.compile(
    r"os\.environ\[\s*[\"']([A-Z][A-Z0-9_]*)[\"']\s*\]"
)
_PROCESS_ENV_RE = re.compile(
    r"process\.env\.([A-Z][A-Z0-9_]*)(?![A-Za-z0-9_])"
)

# Hard internal bounds keep evidence compact; these are deliberately not
# caller-configurable.
_MAX_COMMANDS = 200
_MAX_ENV_VARS = 100
_MAX_PURPOSE_CHARS = 120
_MAX_ENTRYPOINTS = 20
_MAX_WARNINGS = 50

_SKIPPED_PY_SEGMENTS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        ".venv",
        "venv",
        "env",
        ".tox",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".cache",
        "dist",
        "build",
        "vendor",
        "vendored",
        "third_party",
        "third-party",
        "target",
        ".next",
        "coverage",
        "tests",
        "test",
        "examples",
        "example",
    }
)
_NPM_ENTRYPOINT_FIELDS: tuple[tuple[str, str], ...] = (
    ("main", "module"),
    ("module", "module"),
    ("types", "module"),
)
_NPM_LIFECYCLE_SCRIPTS = frozenset(
    {
        "preinstall",
        "install",
        "postinstall",
        "prepare",
        "prepublish",
        "prepublishonly",
        "prepack",
        "postpack",
        "preversion",
        "version",
        "postversion",
    }
)
_NATIVE_BUILD_MARKERS = frozenset(
    {
        "binding.gyp",
        "cmakelists.txt",
        "meson.build",
        "configure.ac",
        "makefile",
    }
)
_REMOTE_DEPENDENCY_RE = re.compile(
    r"(?:git\+|hg\+|svn\+|bzr\+|git://|git@[^:\s]+:|ssh://|https?://|"
    r"github:|gitlab:|bitbucket:)",
    re.IGNORECASE,
)
_NPM_SHORTHAND_RE = re.compile(
    r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:#[A-Za-z0-9_.-]+)?$"
)
_CURL_PIPE_RE = re.compile(
    r"\b(?:curl|wget)\b[^\n|]*\|\s*(?:sudo\s+)?"
    r"(?:sh|bash|zsh|dash|ksh|python[0-9.]*)\b",
    re.IGNORECASE,
)
_GIT_PLUS_RE = re.compile(r"\bgit\+", re.IGNORECASE)
_RAW_URL_INSTALL_RE = re.compile(
    r"\b(?:pip3?|uv\s+pip|python[0-9.]*\s+-m\s+pip|npm|yarn|pnpm)\b"
    r"[^\n]*\b(?:install|add)\b[^\n]*"
    r"(?:\b(?:https?|ftp)://|\b(?:github|gitlab|bitbucket):)",
    re.IGNORECASE,
)
_EDITABLE_INSTALL_RE = re.compile(
    r"\b(?:pip3?|uv\s+pip|python[0-9.]*\s+-m\s+pip)\b"
    r"[^\n]*\s(?:-e|--editable)(?=\s|=|$)",
    re.IGNORECASE,
)


def _dedupe_warnings(warnings: set[str]) -> list[str]:
    return sorted(warnings)[:_MAX_WARNINGS]


def _add_warning(warnings: set[str], code: str) -> None:
    warnings.add(code)


def _posix_path(path: str) -> str:
    return path.replace("\\", "/")


def _should_skip_python_path(path: str) -> bool:
    parts = [part for part in _posix_path(path).split("/") if part]
    return any(part.lower() in _SKIPPED_PY_SEGMENTS for part in parts[:-1])


def _python_module_name(path: str) -> str:
    normalized = _posix_path(path)
    while normalized.startswith("./"):
        normalized = normalized[2:]
    parts = [part for part in normalized.split("/") if part and part != "."]
    if parts and parts[0] == "src":
        parts = parts[1:]
    if not parts:
        return ""
    filename = parts[-1]
    directories = parts[:-1]
    if filename == "__init__.py":
        return ".".join(directories)
    stem = filename[:-3] if filename.endswith(".py") else filename
    return ".".join([*directories, stem]) if directories else stem


def _python_signature(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> str:
    signature = f"({ast.unparse(node.args)})"
    if node.returns is not None:
        signature += f" -> {ast.unparse(node.returns)}"
    return signature


def _literal_all_names(tree: ast.Module) -> list[tuple[str, int]]:
    names: list[tuple[str, int]] = []
    for node in tree.body:
        value: ast.expr | None = None
        if isinstance(node, ast.Assign):
            if any(
                isinstance(target, ast.Name) and target.id == "__all__"
                for target in node.targets
            ):
                value = node.value
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == "__all__":
                value = node.value
        if value is None or not isinstance(value, (ast.List, ast.Tuple)):
            continue
        literals: list[str] = []
        literal_only = True
        for element in value.elts:
            if isinstance(element, ast.Constant) and isinstance(element.value, str):
                literals.append(element.value.strip())
            else:
                literal_only = False
                break
        if not literal_only:
            continue
        for name in literals:
            if name:
                names.append((name, node.lineno))
    return names


def _python_entrypoints(
    path: str, content: str, warnings: set[str]
) -> list[EntryPoint]:
    try:
        tree = ast.parse(content, filename=path)
    except (SyntaxError, ValueError, TypeError, RecursionError):
        _add_warning(warnings, WARNING_PYTHON_PARSE_ERROR)
        return []
    module = _python_module_name(path)
    entries: list[EntryPoint] = []
    seen: set[str] = set()

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("_"):
                continue
            qualified = f"{module}.{node.name}" if module else node.name
            if qualified in seen:
                continue
            seen.add(qualified)
            entries.append(
                EntryPoint(
                    name=qualified,
                    kind="function",
                    path=path,
                    line=node.lineno,
                    signature=_python_signature(node),
                )
            )
        elif isinstance(node, ast.ClassDef):
            if node.name.startswith("_"):
                continue
            qualified = f"{module}.{node.name}" if module else node.name
            if qualified in seen:
                continue
            seen.add(qualified)
            entries.append(
                EntryPoint(
                    name=qualified,
                    kind="class",
                    path=path,
                    line=node.lineno,
                    signature=None,
                )
            )

    if _basename(path) == "__init__.py":
        for name, line_number in _literal_all_names(tree):
            qualified = f"{module}.{name}" if module else name
            if qualified in seen:
                continue
            seen.add(qualified)
            entries.append(
                EntryPoint(
                    name=qualified,
                    kind="export",
                    path=path,
                    line=line_number,
                    signature=None,
                )
            )
    return entries


def _normalize_npm_relative(target: str) -> str | None:
    normalized = _posix_path(target.strip())
    if not normalized:
        return None
    if normalized.startswith("/"):
        return None
    if re.match(r"^[A-Za-z]:/", normalized):
        return None
    if "://" in normalized:
        return None
    parts: list[str] = []
    for part in normalized.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            return None
        parts.append(part)
    if not parts:
        return None
    return "/".join(parts)


def _classify_npm_target(
    base_dir: str, raw: Any, files: Mapping[str, str]
) -> tuple[str, str | None]:
    if not isinstance(raw, str) or not raw.strip():
        return "missing", None
    normalized = _normalize_npm_relative(raw)
    if normalized is None:
        return "invalid", None
    resolved = f"{base_dir}/{normalized}" if base_dir else normalized
    if resolved in files:
        return "ok", resolved
    return "missing", None


def _iter_export_targets(value: Any, key: str) -> list[tuple[str, Any]]:
    if isinstance(value, list):
        collected: list[tuple[str, Any]] = []
        for item in value:
            collected.extend(_iter_export_targets(item, key))
        return collected
    if isinstance(value, dict):
        collected = []
        for subkey in sorted(value):
            subvalue = value[subkey]
            if isinstance(subkey, str) and subkey.startswith("."):
                collected.extend(_iter_export_targets(subvalue, subkey))
            else:
                collected.extend(_iter_export_targets(subvalue, key))
        return collected
    return [(key, value)]


def _package_dir(path: str) -> str:
    parts = [part for part in _posix_path(path).split("/") if part]
    return "/".join(parts[:-1])


def _npm_entrypoints(
    files: Mapping[str, str],
    manifests: Sequence[ManifestSummary],
    warnings: set[str],
    seen: set[tuple[str, str, str]],
) -> list[EntryPoint]:
    manifest_names = {
        manifest.path: manifest.name
        for manifest in manifests
        if manifest.name
    }
    entries: list[EntryPoint] = []
    package_paths = sorted(
        path
        for path in files
        if _basename(path).lower() == "package.json"
    )

    for path in package_paths:
        try:
            data = json.loads(files[path])
        except (json.JSONDecodeError, ValueError, TypeError, RecursionError):
            _add_warning(warnings, WARNING_NPM_PARSE_ERROR)
            continue
        if not isinstance(data, dict):
            _add_warning(warnings, WARNING_NPM_PARSE_ERROR)
            continue

        raw_name = data.get("name")
        if isinstance(raw_name, str) and raw_name.strip():
            package_name = raw_name.strip()
        else:
            package_name = manifest_names.get(path)
        base_dir = _package_dir(path)

        def record(
            name: str,
            kind: str,
            target: Any,
        ) -> None:
            state, resolved = _classify_npm_target(base_dir, target, files)
            if state == "invalid":
                _add_warning(warnings, WARNING_INVALID_ENTRYPOINT_PATH)
                return
            if state != "ok" or resolved is None:
                _add_warning(warnings, WARNING_MISSING_ENTRYPOINT_PATH)
                return
            key = (kind, name, resolved)
            if key in seen:
                return
            seen.add(key)
            entries.append(
                EntryPoint(
                    name=name,
                    kind=kind,  # type: ignore[arg-type]
                    path=resolved,
                    line=None,
                    signature=None,
                )
            )

        for field, kind in _NPM_ENTRYPOINT_FIELDS:
            if field not in data:
                continue
            record(package_name or field, kind, data[field])

        if "bin" in data:
            bin_value = data["bin"]
            if isinstance(bin_value, dict):
                for bin_name in sorted(bin_value):
                    record(str(bin_name), "bin", bin_value[bin_name])
            else:
                record(package_name or "bin", "bin", bin_value)

        if "exports" in data:
            for export_key, target in _iter_export_targets(data["exports"], "."):
                name = package_name if export_key == "." and package_name else export_key
                record(name, "export", target)

    return entries


def extract_entrypoints(
    files: Mapping[str, str],
    manifests: Sequence[ManifestSummary],
) -> tuple[list[EntryPoint], list[str]]:
    """Extract bounded static Python and npm entry points from a file mapping.

    Candidate source is parsed with ``ast.parse`` or ``json.loads`` only; no
    candidate code is imported, compiled, or executed.
    """

    warnings: set[str] = set()
    python_paths = sorted(
        path
        for path in files
        if _posix_path(path).lower().endswith(".py")
        and not _should_skip_python_path(path)
    )
    collected: list[EntryPoint] = []
    seen_names: set[str] = set()
    for path in python_paths:
        for entry in _python_entrypoints(path, files[path], warnings):
            if entry.name in seen_names:
                continue
            seen_names.add(entry.name)
            collected.append(entry)

    seen_npm: set[tuple[str, str, str]] = set()
    collected.extend(_npm_entrypoints(files, manifests, warnings, seen_npm))

    collected.sort(
        key=lambda entry: (
            entry.path,
            entry.line if entry.line is not None else 0,
            entry.kind,
            entry.name,
        )
    )
    if len(collected) > _MAX_ENTRYPOINTS:
        _add_warning(warnings, WARNING_ENTRYPOINTS_TRUNCATED)
        collected = collected[:_MAX_ENTRYPOINTS]

    return collected, _dedupe_warnings(warnings)


def _bounded_detail(value: str, limit: int = 240) -> str:
    text = value.replace("\r", " ").replace("\n", " ")
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _is_remote_dependency(dependency: Any) -> bool:
    spec = (
        dependency.spec.strip()
        if isinstance(dependency.spec, str)
        else None
    )
    if spec is not None:
        lowered = spec.lower()
        if lowered.startswith((".", "/", "file:", "link:", "workspace:")):
            return False
    for value in (dependency.name, dependency.spec):
        if isinstance(value, str) and _REMOTE_DEPENDENCY_RE.search(value):
            return True
    return (
        dependency.ecosystem == "npm"
        and spec is not None
        and _NPM_SHORTHAND_RE.match(spec) is not None
    )


def _is_remote_command(command: str) -> bool:
    return any(
        pattern.search(command)
        for pattern in (
            _CURL_PIPE_RE,
            _GIT_PLUS_RE,
            _RAW_URL_INSTALL_RE,
            _EDITABLE_INSTALL_RE,
        )
    )


_REVIEW_WORD_RE = re.compile(r"\breview\b", re.IGNORECASE)


def _with_review(finding: Finding) -> Finding:
    if _REVIEW_WORD_RE.search(finding.detail):
        return finding
    return finding.model_copy(
        update={"detail": f"{finding.detail} Review required before use."}
    )


def build_findings(
    *,
    files: Mapping[str, str],
    manifests: Sequence[ManifestSummary],
    license_expression: str | None,
    constraints: Constraints,
    target_runtimes: Sequence[RuntimeFact],
    commands: Sequence[SetupStep],
) -> list[Finding]:
    """Build deterministic, deduplicated risk findings from static evidence."""

    manifest_list = list(manifests)
    findings: list[Finding] = []

    license_result = license_finding(license_expression, constraints)
    if license_result is not None:
        findings.append(_with_review(license_result))

    candidate_runtimes = [
        runtime
        for manifest in manifest_list
        for runtime in manifest.runtimes
    ]
    runtime_result = runtime_finding(target_runtimes, candidate_runtimes)
    if runtime_result is not None:
        findings.append(_with_review(runtime_result))

    if not manifest_list:
        findings.append(
            Finding(
                code="missing_manifest",
                severity="warning",
                detail=(
                    "No supported manifest was observed; package metadata, "
                    "dependencies, and install behavior require manual review."
                ),
                source="manifests",
            )
        )

    for manifest in manifest_list:
        if manifest.build_backend:
            findings.append(
                Finding(
                    code="build_runs_code",
                    severity="warning",
                    detail=(
                        f"Manifest declares build backend "
                        f"'{_bounded_detail(manifest.build_backend)}'; "
                        "build-time code may run during build or install; review required."
                    ),
                    source=manifest.path,
                )
            )

        remote_emitted = False
        for dependency in manifest.dependencies:
            if not _is_remote_dependency(dependency):
                continue
            remote_emitted = True
            target = dependency.spec or dependency.name
            findings.append(
                Finding(
                    code="unpinned_remote_dependency",
                    severity="warning",
                    detail=(
                        f"Dependency '{_bounded_detail(dependency.name)}' references "
                        f"remote source '{_bounded_detail(target)}'; review whether "
                        "it is pinned to an immutable source before installing."
                    ),
                    source=dependency.source or manifest.path,
                )
            )
        if WARNING_REMOTE_DEPENDENCY in manifest.warnings and not remote_emitted:
            findings.append(
                Finding(
                    code="unpinned_remote_dependency",
                    severity="warning",
                    detail=(
                        "Manifest reports remote/git dependency evidence "
                        "(remote_dependency); review dependency pinning before installing."
                    ),
                    source=manifest.path,
                )
            )

        if manifest.ecosystem == "npm":
            for script in manifest.scripts:
                if script.name.lower() not in _NPM_LIFECYCLE_SCRIPTS:
                    continue
                findings.append(
                    Finding(
                        code="install_script_runs_code",
                        severity="warning",
                        detail=(
                            f"npm lifecycle script '{_bounded_detail(script.name)}' "
                            f"executes `{_bounded_detail(script.command)}`; "
                            "review before running package installation."
                        ),
                        source=script.source or manifest.path,
                    )
                )

    for path in sorted(files):
        basename = _basename(path)
        if basename.lower() == "setup.py":
            findings.append(
                Finding(
                    code="build_runs_code",
                    severity="warning",
                    detail=(
                        f"setup.py present at '{_bounded_detail(path)}'; Python "
                        "packaging may run build-time code during install; review required."
                    ),
                    source=path,
                )
            )
        if basename.lower() in _NATIVE_BUILD_MARKERS:
            findings.append(
                Finding(
                    code="native_build_marker",
                    severity="warning",
                    detail=(
                        f"Native build marker file '{_bounded_detail(basename)}' "
                        "observed; native build tooling may run; review required."
                    ),
                    source=path,
                )
            )

    for step in commands:
        if not _is_remote_command(step.command):
            continue
        findings.append(
            Finding(
                code="remote_code_instruction",
                severity="warning",
                detail=(
                    "Setup command may download or install remote or editable "
                    f"code: `{_bounded_detail(step.command)}`; review before running."
                ),
                source=step.source or "commands",
            )
        )

    rank = {"blocking": 0, "warning": 1, "info": 2}
    unique: dict[tuple[str, str, str], Finding] = {}
    for finding in findings:
        key = (finding.code, finding.source, finding.detail)
        if key not in unique:
            unique[key] = finding
    return sorted(
        unique.values(),
        key=lambda finding: (
            rank[finding.severity],
            finding.code,
            finding.source,
            finding.detail,
        ),
    )


def _basename(path: str) -> str:
    return path.replace("\\", "/").rsplit("/", 1)[-1]


def _select_readme(files: Mapping[str, str]) -> tuple[str, str] | None:
    """Select one README deterministically by basename priority then path."""

    candidates: list[tuple[int, str]] = []
    for path in files:
        priority = _README_PRIORITY.get(_basename(path).lower())
        if priority is not None:
            candidates.append((priority, path))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    path = candidates[0][1]
    return path, files[path]


def _is_rst_underline(line: str) -> bool:
    return _RST_UNDERLINE_RE.match(line) is not None


def _find_headings(lines: list[str]) -> list[tuple[int, int, str]]:
    """Return ``(zero_based_index, level, title)`` for Markdown/reST headings."""

    headings: list[tuple[int, int, str]] = []
    fence_char: str | None = None
    fence_len = 0
    for index, line in enumerate(lines):
        fence = _FENCE_RE.match(line.strip())
        if fence_char is None:
            if fence is not None:
                fence_char = fence.group(1)[0]
                fence_len = len(fence.group(1))
                continue
        else:
            if (
                fence is not None
                and fence.group(1)[0] == fence_char
                and len(fence.group(1)) >= fence_len
                and not fence.group(2).strip()
            ):
                fence_char = None
                fence_len = 0
            continue
        markdown = _MD_HEADING_RE.match(line)
        if markdown:
            title = markdown.group(2).strip()
            if title:
                headings.append((index, len(markdown.group(1)), title))
            continue
        if index == 0 or not _is_rst_underline(line):
            continue
        previous = lines[index - 1]
        title = previous.strip()
        if (
            not title
            or _MD_HEADING_RE.match(previous)
            or _is_rst_underline(previous)
            or _FENCE_RE.match(previous.strip())
        ):
            continue
        level = _RST_LEVELS.get(line.strip()[0], 7)
        headings.append((index - 1, level, title))
    return headings


def _heading_matches(title: str) -> bool:
    lowered = title.lower()
    compact = re.sub(r"[\s_-]+", "", lowered)
    return any(
        keyword in lowered or keyword in compact for keyword in _HEADING_KEYWORDS
    )


def _matched_sections(
    lines: list[str], headings: list[tuple[int, int, str]]
) -> list[tuple[int, int, str]]:
    sections: list[tuple[int, int, str]] = []
    covered_until = -1
    for position, (index, level, title) in enumerate(headings):
        if not _heading_matches(title):
            continue
        # A nested matched heading is already contained in the parent excerpt.
        if index < covered_until:
            continue
        end = len(lines)
        for next_index, next_level, _ in headings[position + 1 :]:
            if next_level <= level:
                end = next_index
                break
        sections.append((index, end, title))
        covered_until = end
    return sections


def _make_excerpt(
    path: str,
    lines: list[str],
    start: int,
    end: int,
    max_chars: int,
) -> TextExcerpt | None:
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    if start >= end:
        return None

    text = "\n".join(lines[start:end])
    line_start = start + 1
    truncated = False
    if len(text) > max_chars:
        text = text[:max_chars]
        truncated = True
        newline_count = text.count("\n")
        if text.endswith("\n"):
            line_end = line_start + max(0, newline_count - 1)
        else:
            line_end = line_start + newline_count
        line_end = min(line_end, end)
    else:
        line_end = end
    return TextExcerpt(
        path=path,
        text=text,
        line_start=line_start,
        line_end=line_end,
        truncated=truncated,
    )


def readme_excerpts(
    files: Mapping[str, str],
    *,
    max_sections: int = 2,
    max_chars: int = 400,
) -> list[TextExcerpt]:
    """Slice bounded installation/usage/configuration sections from a README."""

    if max_sections <= 0 or max_chars <= 0:
        return []
    selected = _select_readme(files)
    if selected is None:
        return []
    path, content = selected
    lines = content.splitlines()
    if not lines:
        return []

    headings = _find_headings(lines)
    sections = _matched_sections(lines, headings)
    if sections:
        capped = sections[:max_sections]
        section_cut = len(sections) > max_sections
        excerpts: list[TextExcerpt] = []
        for position, (start, end, _title) in enumerate(capped):
            excerpt = _make_excerpt(path, lines, start, end, max_chars)
            if excerpt is None:
                continue
            if section_cut and position == len(capped) - 1:
                excerpt = excerpt.model_copy(update={"truncated": True})
            excerpts.append(excerpt)
        if excerpts:
            return excerpts

    excerpt = _make_excerpt(path, lines, 0, len(lines), max_chars)
    return [excerpt] if excerpt is not None else []


def extract_commands(files: Mapping[str, str]) -> list[SetupStep]:
    """Extract fenced README code lines as observed setup-step evidence."""

    selected = _select_readme(files)
    if selected is None:
        return []
    path, content = selected
    steps: list[SetupStep] = []
    fence_char: str | None = None
    fence_len = 0
    for line_number, raw in enumerate(content.splitlines(), start=1):
        stripped = raw.strip()
        fence = _FENCE_RE.match(stripped)
        if fence_char is None:
            if fence is not None:
                fence_char = fence.group(1)[0]
                fence_len = len(fence.group(1))
            continue
        if (
            fence is not None
            and fence.group(1)[0] == fence_char
            and len(fence.group(1)) >= fence_len
            and not fence.group(2).strip()
        ):
            fence_char = None
            fence_len = 0
            continue
        command = raw
        lstripped = command.lstrip()
        if lstripped.startswith("$ "):
            command = lstripped[2:]
        if not command.strip():
            continue
        steps.append(
            SetupStep(
                command=command,
                source=f"{path}:{line_number}",
                origin="readme",
            )
        )
        if len(steps) >= _MAX_COMMANDS:
            break
    return steps


def _env_example_occurrences(
    path: str, content: str
) -> list[tuple[str, int, int, str, str | None]]:
    occurrences: list[tuple[str, int, int, str, str | None]] = []
    for line_number, line in enumerate(content.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            continue
        key = line.split("=", 1)[0].strip()
        if key.startswith("export "):
            key = key[len("export ") :].strip()
        if _ENV_KEY_RE.fullmatch(key):
            occurrences.append((path, line_number, 0, key, None))
    return occurrences


def _safe_purpose(title: str) -> str | None:
    """Return bounded heading text only when it cannot contain an RHS value."""

    text = title.strip()
    if not text or "=" in text or "://" in text:
        return None
    return text[:_MAX_PURPOSE_CHARS]


def _readme_env_occurrences(
    path: str, content: str
) -> list[tuple[str, int, int, str, str | None]]:
    lines = content.splitlines()
    headings_by_line = {
        index: title for index, _level, title in _find_headings(lines)
    }
    occurrences: list[tuple[str, int, int, str, str | None]] = []
    current_heading: str | None = None
    for index, line in enumerate(lines):
        found: list[tuple[int, str]] = []
        for pattern in (_ASSIGN_RE, _GETENV_RE, _ENVIRON_RE, _PROCESS_ENV_RE):
            for match in pattern.finditer(line):
                found.append((match.start(), match.group(1)))
        found.sort(key=lambda item: item[0])
        for column, name in found:
            occurrences.append(
                (path, index + 1, column, name, current_heading)
            )
        # Update purpose only after matching this line, so a heading line can
        # never use its own title as purpose for variables it declares.
        if index in headings_by_line:
            current_heading = _safe_purpose(headings_by_line[index])
    return occurrences


def extract_env_vars(files: Mapping[str, str]) -> list[EnvVar]:
    """Extract environment variable names only, with source path and line."""

    occurrences: list[tuple[str, int, int, str, str | None]] = []
    env_paths = sorted(
        path
        for path in files
        if _basename(path).lower() in _ENV_EXAMPLE_BASENAMES
    )
    for path in env_paths:
        occurrences.extend(_env_example_occurrences(path, files[path]))
    selected = _select_readme(files)
    if selected is not None:
        path, content = selected
        occurrences.extend(_readme_env_occurrences(path, content))

    occurrences.sort(key=lambda item: (item[0], item[1], item[2]))
    env_vars: list[EnvVar] = []
    seen: set[str] = set()
    for path, line_number, _column, name, purpose in occurrences:
        if name in seen:
            continue
        seen.add(name)
        env_vars.append(
            EnvVar(
                name=name,
                required=None,
                purpose=purpose,
                source=f"{path}:{line_number}",
            )
        )
        if len(env_vars) >= _MAX_ENV_VARS:
            break
    return env_vars
