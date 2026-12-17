"""Bounded, read-only evidence extraction from an in-memory file mapping."""

from __future__ import annotations

import re
from collections.abc import Mapping

from .models import EnvVar, SetupStep, TextExcerpt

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
