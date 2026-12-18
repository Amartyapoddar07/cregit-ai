"""Pure manifest parsers for cregit-ai.

Every parser takes the manifest path and its already-decoded text. Parsers are
pure: they never read or write the filesystem, never execute project code, and
never raise for malformed input. Malformed or unsupported content degrades to
stable warning codes in ``ManifestSummary.warnings``.
"""

from __future__ import annotations

import fnmatch
import json
import re
from typing import Any

from packaging.requirements import InvalidRequirement, Requirement

from .models import DependencyFact, DependencyScope, ManifestSummary, RuntimeFact, ScriptFact

try:  # pragma: no cover - exercised on Python 3.10
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib

WARNING_INVALID_TOML = "invalid_toml"
WARNING_INVALID_JSON = "invalid_json"
WARNING_UNSUPPORTED_PYPROJECT_LAYOUT = "unsupported_pyproject_layout"
WARNING_INVALID_REQUIREMENT = "invalid_requirement"
WARNING_UNSUPPORTED_REQUIREMENT_DIRECTIVE = "unsupported_requirement_directive"
WARNING_REMOTE_DEPENDENCY = "remote_dependency"
WARNING_INVALID_MANIFEST_FIELD = "invalid_manifest_field"
WARNING_UNSUPPORTED_ENGINE = "unsupported_engine"

_MAX_FACT_NAME_LENGTH = 200
_MAX_FACT_SPEC_LENGTH = 512

_URL_REQUIREMENT_RE = re.compile(
    r"^(?:[A-Za-z][A-Za-z0-9+.-]*://|(?:git|hg|svn|bzr)\+|git@[^:]+:)"
)
_NPM_REMOTE_RE = re.compile(
    r"^(?:git\+|git://|https?://|ssh://|github:|gitlab:|bitbucket:|git@|"
    r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:#[A-Za-z0-9_.-]+)?$)"
)
_SHORT_DIRECTIVES = frozenset({"-r", "-c", "-e", "-f", "-i"})
_HASH_OPTION_RE = re.compile(r"(?:^|\s)--hash(?:=|\s+)(?P<value>\S+)")
_PARSED_PROJECT_FIELDS = frozenset(
    {
        "name",
        "version",
        "dependencies",
        "optional-dependencies",
        "scripts",
        "requires-python",
    }
)
_PACKAGE_DEPENDENCY_GROUPS: tuple[tuple[str, DependencyScope], ...] = (
    ("dependencies", "runtime"),
    ("devDependencies", "dev"),
    ("optionalDependencies", "optional"),
    ("peerDependencies", "peer"),
)


def _warn(warnings: list[str], code: str) -> None:
    if code not in warnings:
        warnings.append(code)


def _bounded(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[: limit - 3] + "..."


def _basename(path: str) -> str:
    return path.replace("\\", "/").rsplit("/", 1)[-1].lower()


def _is_requirements_name(name: str) -> bool:
    return fnmatch.fnmatchcase(name.lower(), "requirements*.txt")


def is_manifest_path(path: str) -> bool:
    """Return True when *path* names a manifest understood by this module."""

    name = _basename(path)
    return name in {"pyproject.toml", "package.json"} or _is_requirements_name(name)


def _strip_bom(text: str) -> str:
    return text[1:] if text.startswith("\ufeff") else text


def _looks_remote_requirement(value: str) -> bool:
    return bool(_URL_REQUIREMENT_RE.match(value.strip()))


def _looks_remote_npm_spec(value: str) -> bool:
    spec = value.strip()
    lowered = spec.lower()
    if lowered.startswith((".", "/", "file:", "link:", "workspace:")):
        return False
    return bool(_NPM_REMOTE_RE.match(spec))


def _strip_inline_comment(line: str) -> str:
    for index, char in enumerate(line):
        if char == "#" and (index == 0 or line[index - 1].isspace()):
            return line[:index]
    return line


def _split_hash_options(line: str) -> tuple[str, list[str]]:
    parts: list[str] = []
    values: list[str] = []
    last = 0
    for match in _HASH_OPTION_RE.finditer(line):
        parts.append(line[last : match.start()])
        last = match.end()
        values.append(match.group("value"))
    if not values:
        return line, []
    parts.append(line[last:])
    requirement = " ".join(part.strip() for part in parts if part.strip())
    return requirement, values


def _parse_python_requirement(
    line: str,
    *,
    source: str,
    scope: DependencyScope,
    warnings: list[str],
) -> DependencyFact:
    try:
        requirement = Requirement(line)
    except (InvalidRequirement, ValueError, TypeError):
        if _looks_remote_requirement(line):
            _warn(warnings, WARNING_REMOTE_DEPENDENCY)
        else:
            _warn(warnings, WARNING_INVALID_REQUIREMENT)
        return DependencyFact(
            name=_bounded(line, _MAX_FACT_NAME_LENGTH),
            spec=None,
            ecosystem="python",
            scope=scope,
            source=source,
        )

    if requirement.url:
        _warn(warnings, WARNING_REMOTE_DEPENDENCY)

    parts: list[str] = []
    if requirement.url:
        parts.append(requirement.url)
    else:
        specifier = str(requirement.specifier)
        if specifier:
            parts.append(specifier)
    if requirement.marker:
        parts.append(str(requirement.marker))
    spec = "; ".join(parts) or None
    return DependencyFact(
        name=_bounded(requirement.name, _MAX_FACT_NAME_LENGTH),
        spec=_bounded(spec, _MAX_FACT_SPEC_LENGTH) if spec is not None else None,
        ecosystem="python",
        scope=scope,
        source=source,
    )


def _split_directive(line: str) -> tuple[str, str | None]:
    parts = line.split(None, 1)
    token = parts[0]
    arg = parts[1].strip() if len(parts) > 1 else None
    if token.startswith("--") and "=" in token:
        name, _, value = token.partition("=")
        token = name
        value = value.strip()
        if arg:
            arg = f"{value} {arg}".strip() if value else arg
        else:
            arg = value or None
    elif len(token) > 2 and token[:2] in _SHORT_DIRECTIVES:
        rest = token[2:]
        token = token[:2]
        arg = f"{rest} {arg}".strip() if arg else rest
    return token, arg


def _parse_requirements_directive(
    line: str, *, source: str, warnings: list[str]
) -> DependencyFact:
    token, arg = _split_directive(line)
    _warn(warnings, WARNING_UNSUPPORTED_REQUIREMENT_DIRECTIVE)
    if arg is not None and _looks_remote_requirement(arg):
        _warn(warnings, WARNING_REMOTE_DEPENDENCY)
    return DependencyFact(
        name=_bounded(token, _MAX_FACT_NAME_LENGTH),
        spec=_bounded(arg, _MAX_FACT_SPEC_LENGTH) if arg is not None else None,
        ecosystem="python",
        scope="unknown",
        source=source,
    )


def _parse_dependency_list(
    items: Any,
    *,
    source: str,
    scope: DependencyScope,
    warnings: list[str],
    dependencies: list[DependencyFact],
) -> None:
    if not isinstance(items, list):
        _warn(warnings, WARNING_INVALID_MANIFEST_FIELD)
        return
    for item in items:
        if not isinstance(item, str):
            _warn(warnings, WARNING_INVALID_MANIFEST_FIELD)
            continue
        line = item.strip()
        if not line:
            _warn(warnings, WARNING_INVALID_REQUIREMENT)
            continue
        dependencies.append(
            _parse_python_requirement(
                line, source=source, scope=scope, warnings=warnings
            )
        )


def _poetry_has_dependency_groups(poetry: Any) -> bool:
    if not isinstance(poetry, dict):
        return False
    for key in ("dependencies", "dev-dependencies"):
        if key in poetry and poetry[key] is not None:
            return True
    group = poetry.get("group")
    if isinstance(group, dict):
        for group_table in group.values():
            if (
                isinstance(group_table, dict)
                and group_table.get("dependencies") is not None
            ):
                return True
    return False


def parse_pyproject(path: str, text: str) -> ManifestSummary:
    """Parse a ``pyproject.toml`` into a manifest summary without raising."""

    summary = ManifestSummary(path=path, ecosystem="python")
    if not isinstance(text, str):
        _warn(summary.warnings, WARNING_INVALID_TOML)
        return summary
    try:
        data = tomllib.loads(_strip_bom(text))
    except (tomllib.TOMLDecodeError, ValueError, TypeError, RecursionError):
        _warn(summary.warnings, WARNING_INVALID_TOML)
        return summary
    if not isinstance(data, dict):
        _warn(summary.warnings, WARNING_INVALID_TOML)
        return summary

    project = data.get("project")
    build_system = data.get("build-system")
    tool = data.get("tool")
    poetry = tool.get("poetry") if isinstance(tool, dict) else None
    has_project = isinstance(project, dict)
    has_build_system = isinstance(build_system, dict)
    if project is not None and not has_project:
        _warn(summary.warnings, WARNING_INVALID_MANIFEST_FIELD)
    if build_system is not None and not has_build_system:
        _warn(summary.warnings, WARNING_INVALID_MANIFEST_FIELD)
    if isinstance(poetry, dict):
        if not has_project or _poetry_has_dependency_groups(poetry):
            _warn(summary.warnings, WARNING_UNSUPPORTED_PYPROJECT_LAYOUT)
    elif not has_project and not has_build_system:
        _warn(summary.warnings, WARNING_UNSUPPORTED_PYPROJECT_LAYOUT)

    if has_project:
        _parse_pyproject_project(project, path, summary)
    if has_build_system:
        _parse_pyproject_build_system(build_system, path, summary)
    return summary


def _parse_pyproject_project(
    project: dict[str, Any], path: str, summary: ManifestSummary
) -> None:
    dynamic = project.get("dynamic")
    if isinstance(dynamic, list):
        for field in dynamic:
            if isinstance(field, str) and field.strip() in _PARSED_PROJECT_FIELDS:
                _warn(summary.warnings, WARNING_UNSUPPORTED_PYPROJECT_LAYOUT)
                break

    name = project.get("name")
    if isinstance(name, str):
        stripped = name.strip()
        if stripped:
            summary.name = stripped
    elif name is not None:
        _warn(summary.warnings, WARNING_INVALID_MANIFEST_FIELD)

    version = project.get("version")
    if isinstance(version, str):
        stripped = version.strip()
        if stripped:
            summary.version = stripped
    elif version is not None:
        _warn(summary.warnings, WARNING_INVALID_MANIFEST_FIELD)

    requires_python = project.get("requires-python")
    if requires_python is not None:
        if isinstance(requires_python, str):
            spec = requires_python.strip()
            if spec:
                summary.runtimes.append(
                    RuntimeFact(name="python", spec=spec, source=path)
                )
        else:
            _warn(summary.warnings, WARNING_INVALID_MANIFEST_FIELD)

    dependencies = project.get("dependencies")
    if dependencies is not None:
        _parse_dependency_list(
            dependencies,
            source=path,
            scope="runtime",
            warnings=summary.warnings,
            dependencies=summary.dependencies,
        )

    optional = project.get("optional-dependencies")
    if optional is not None:
        if not isinstance(optional, dict):
            _warn(summary.warnings, WARNING_INVALID_MANIFEST_FIELD)
        else:
            for items in optional.values():
                _parse_dependency_list(
                    items,
                    source=path,
                    scope="optional",
                    warnings=summary.warnings,
                    dependencies=summary.dependencies,
                )

    scripts = project.get("scripts")
    if scripts is not None:
        if not isinstance(scripts, dict):
            _warn(summary.warnings, WARNING_INVALID_MANIFEST_FIELD)
        else:
            for name in sorted(scripts):
                command = scripts[name]
                if (
                    not isinstance(name, str)
                    or not isinstance(command, str)
                    or not command.strip()
                ):
                    _warn(summary.warnings, WARNING_INVALID_MANIFEST_FIELD)
                    continue
                summary.scripts.append(
                    ScriptFact(name=name, command=command, source=path)
                )


def _parse_pyproject_build_system(
    build_system: dict[str, Any], path: str, summary: ManifestSummary
) -> None:
    backend = build_system.get("build-backend")
    if backend is not None:
        if isinstance(backend, str):
            stripped = backend.strip()
            if stripped:
                summary.build_backend = stripped
        else:
            _warn(summary.warnings, WARNING_INVALID_MANIFEST_FIELD)

    requires = build_system.get("requires")
    if requires is not None:
        _parse_dependency_list(
            requires,
            source=path,
            scope="dev",
            warnings=summary.warnings,
            dependencies=summary.dependencies,
        )


def parse_requirements(path: str, text: str) -> ManifestSummary:
    """Parse a ``requirements*.txt`` file into a manifest summary without raising."""

    summary = ManifestSummary(path=path, ecosystem="python")
    if not isinstance(text, str):
        _warn(summary.warnings, WARNING_INVALID_MANIFEST_FIELD)
        return summary

    logical_lines: list[str] = []
    buffer = ""
    for raw_line in _strip_bom(text).splitlines():
        line = raw_line.rstrip()
        if line.endswith("\\"):
            buffer += line[:-1] + " "
            continue
        buffer += raw_line
        logical_lines.append(buffer)
        buffer = ""
    if buffer:
        logical_lines.append(buffer)

    for raw_line in logical_lines:
        line = _strip_inline_comment(raw_line).strip()
        if not line:
            continue
        if line.startswith("-"):
            summary.dependencies.append(
                _parse_requirements_directive(
                    line, source=path, warnings=summary.warnings
                )
            )
        else:
            requirement_line, hash_values = _split_hash_options(line)
            if requirement_line:
                summary.dependencies.append(
                    _parse_python_requirement(
                        requirement_line,
                        source=path,
                        scope="unknown",
                        warnings=summary.warnings,
                    )
                )
            for value in hash_values:
                summary.dependencies.append(
                    _parse_requirements_directive(
                        f"--hash={value}", source=path, warnings=summary.warnings
                    )
                )
    return summary


def parse_package_json(path: str, text: str) -> ManifestSummary:
    """Parse a ``package.json`` into a manifest summary without raising."""

    summary = ManifestSummary(path=path, ecosystem="npm")
    if not isinstance(text, str):
        _warn(summary.warnings, WARNING_INVALID_JSON)
        return summary
    try:
        data = json.loads(_strip_bom(text))
    except (json.JSONDecodeError, ValueError, TypeError, RecursionError):
        _warn(summary.warnings, WARNING_INVALID_JSON)
        return summary
    if not isinstance(data, dict):
        _warn(summary.warnings, WARNING_INVALID_JSON)
        return summary

    name = data.get("name")
    if isinstance(name, str):
        stripped = name.strip()
        if stripped:
            summary.name = stripped
    elif name is not None:
        _warn(summary.warnings, WARNING_INVALID_MANIFEST_FIELD)

    version = data.get("version")
    if isinstance(version, str):
        stripped = version.strip()
        if stripped:
            summary.version = stripped
    elif version is not None:
        _warn(summary.warnings, WARNING_INVALID_MANIFEST_FIELD)

    for field, scope in _PACKAGE_DEPENDENCY_GROUPS:
        group = data.get(field)
        if group is None:
            continue
        if not isinstance(group, dict):
            _warn(summary.warnings, WARNING_INVALID_MANIFEST_FIELD)
            continue
        for name in sorted(group):
            raw_spec = group[name]
            if not isinstance(name, str) or not name.strip():
                _warn(summary.warnings, WARNING_INVALID_MANIFEST_FIELD)
                continue
            if isinstance(raw_spec, str):
                spec: str | None = raw_spec.strip() or None
                if spec is not None and _looks_remote_npm_spec(spec):
                    _warn(summary.warnings, WARNING_REMOTE_DEPENDENCY)
            else:
                _warn(summary.warnings, WARNING_INVALID_MANIFEST_FIELD)
                spec = None
            summary.dependencies.append(
                DependencyFact(
                    name=_bounded(name.strip(), _MAX_FACT_NAME_LENGTH),
                    spec=_bounded(spec, _MAX_FACT_SPEC_LENGTH)
                    if spec is not None
                    else None,
                    ecosystem="npm",
                    scope=scope,
                    source=path,
                )
            )

    scripts = data.get("scripts")
    if scripts is not None:
        if not isinstance(scripts, dict):
            _warn(summary.warnings, WARNING_INVALID_MANIFEST_FIELD)
        else:
            for name in sorted(scripts):
                command = scripts[name]
                if (
                    not isinstance(name, str)
                    or not isinstance(command, str)
                    or not command.strip()
                ):
                    _warn(summary.warnings, WARNING_INVALID_MANIFEST_FIELD)
                    continue
                summary.scripts.append(
                    ScriptFact(name=name, command=command, source=path)
                )

    engines = data.get("engines")
    if engines is not None:
        if not isinstance(engines, dict):
            _warn(summary.warnings, WARNING_INVALID_MANIFEST_FIELD)
        else:
            for name in sorted(engines):
                raw_spec = engines[name]
                if name == "node":
                    if isinstance(raw_spec, str):
                        spec = raw_spec.strip() or None
                        summary.runtimes.append(
                            RuntimeFact(name="node", spec=spec, source=path)
                        )
                    else:
                        _warn(summary.warnings, WARNING_INVALID_MANIFEST_FIELD)
                else:
                    _warn(summary.warnings, WARNING_UNSUPPORTED_ENGINE)
    return summary


def parse_manifest(path: str, text: str) -> ManifestSummary | None:
    """Parse a supported manifest by basename, or return None when unsupported."""

    name = _basename(path)
    if name == "pyproject.toml":
        return parse_pyproject(path, text)
    if name == "package.json":
        return parse_package_json(path, text)
    if _is_requirements_name(name):
        return parse_requirements(path, text)
    return None


__all__ = [
    "WARNING_INVALID_JSON",
    "WARNING_INVALID_MANIFEST_FIELD",
    "WARNING_INVALID_REQUIREMENT",
    "WARNING_INVALID_TOML",
    "WARNING_REMOTE_DEPENDENCY",
    "WARNING_UNSUPPORTED_ENGINE",
    "WARNING_UNSUPPORTED_PYPROJECT_LAYOUT",
    "WARNING_UNSUPPORTED_REQUIREMENT_DIRECTIVE",
    "is_manifest_path",
    "parse_manifest",
    "parse_package_json",
    "parse_pyproject",
    "parse_requirements",
]
