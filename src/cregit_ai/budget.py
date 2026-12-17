"""Deterministic compact-JSON byte ceilings and compaction helpers."""

from __future__ import annotations

from pydantic import BaseModel

from .models import DiscoveryResult, InspectResult, ProfileResult

PROFILE_MAX_BYTES = 650
DISCOVERY_MAX_BYTES = 650
INSPECT_MAX_BYTES = 1350
PREPARE_MAX_BYTES = 1350


def compact_json(model: BaseModel) -> bytes:
    """Return compact UTF-8 JSON bytes for a Pydantic model."""

    return model.model_dump_json().encode("utf-8")


def _within(model: BaseModel, ceiling: int) -> bool:
    return len(compact_json(model)) <= ceiling


def fit_profile(result: ProfileResult) -> ProfileResult:
    """Drop dependency facts from the end until within the profile ceiling."""

    current = result.model_copy(deep=True)
    if _within(current, PROFILE_MAX_BYTES):
        return current
    dependencies = list(current.dependencies)
    while dependencies and not _within(current, PROFILE_MAX_BYTES):
        dependencies = dependencies[:-1]
        current = current.model_copy(update={"dependencies": dependencies})
    return current


def fit_discovery(result: DiscoveryResult) -> DiscoveryResult:
    """Shorten descriptions, then trim candidates from the end, keeping warnings."""

    current = result.model_copy(deep=True)
    if _within(current, DISCOVERY_MAX_BYTES):
        return current

    if any(candidate.description for candidate in current.candidates):
        candidates = [
            candidate.model_copy(update={"description": ""})
            if candidate.description
            else candidate
            for candidate in current.candidates
        ]
        current = current.model_copy(update={"candidates": candidates})
        if _within(current, DISCOVERY_MAX_BYTES):
            return current

    candidates = list(current.candidates)
    while len(candidates) > 1 and not _within(current, DISCOVERY_MAX_BYTES):
        candidates = candidates[:-1]
        current = current.model_copy(update={"candidates": candidates})

    if (
        not _within(current, DISCOVERY_MAX_BYTES)
        and len(candidates) == 1
        and not candidates[0].warnings
    ):
        without_candidate = current.model_copy(update={"candidates": []})
        if _within(without_candidate, DISCOVERY_MAX_BYTES):
            current = without_candidate
    return current


def _truncate_excerpt(excerpt, max_chars: int):
    if len(excerpt.text) <= max_chars:
        return excerpt
    if max_chars <= 3:
        text = excerpt.text[:max_chars]
    else:
        text = excerpt.text[: max_chars - 3] + "..."
    return excerpt.model_copy(update={"text": text, "truncated": True})


def fit_inspect(result: InspectResult) -> InspectResult:
    """Shorten/drop README excerpts, then trim dependency tails, keeping warnings."""

    current = result.model_copy(deep=True)
    if _within(current, INSPECT_MAX_BYTES):
        return current

    if current.readme:
        for max_chars in (120, 40):
            if _within(current, INSPECT_MAX_BYTES):
                return current
            readme = [
                _truncate_excerpt(excerpt, max_chars)
                for excerpt in current.readme
            ]
            current = current.model_copy(update={"readme": readme})
            if _within(current, INSPECT_MAX_BYTES):
                return current

        readme = list(current.readme)
        while readme and not _within(current, INSPECT_MAX_BYTES):
            readme = readme[:-1]
            current = current.model_copy(update={"readme": readme})
            if _within(current, INSPECT_MAX_BYTES):
                return current

    while not _within(current, INSPECT_MAX_BYTES):
        trimmed = False
        manifests = list(current.manifests)
        for index in range(len(manifests) - 1, -1, -1):
            dependencies = manifests[index].dependencies
            if dependencies:
                manifests[index] = manifests[index].model_copy(
                    update={"dependencies": dependencies[:-1]}
                )
                current = current.model_copy(update={"manifests": manifests})
                trimmed = True
                break
        if not trimmed:
            break

    while not _within(current, INSPECT_MAX_BYTES):
        trimmed = False
        manifests = list(current.manifests)
        for index in range(len(manifests) - 1, -1, -1):
            scripts = manifests[index].scripts
            if scripts:
                manifests[index] = manifests[index].model_copy(
                    update={"scripts": scripts[:-1]}
                )
                current = current.model_copy(update={"manifests": manifests})
                trimmed = True
                break
        if not trimmed:
            break

    return current


__all__ = [
    "DISCOVERY_MAX_BYTES",
    "INSPECT_MAX_BYTES",
    "PREPARE_MAX_BYTES",
    "PROFILE_MAX_BYTES",
    "compact_json",
    "fit_discovery",
    "fit_inspect",
    "fit_profile",
]
