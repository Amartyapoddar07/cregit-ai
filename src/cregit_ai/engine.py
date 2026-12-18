"""Profiling, discovery, and inspection orchestration for cregit-ai."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from inspect import isawaitable
from pathlib import Path
from typing import Any

from .budget import fit_discovery, fit_inspect, fit_prepare, fit_profile
from .cache import (
    CacheError,
    CandidateExpired,
    CandidateNotFound,
    CandidateStore,
    new_candidate_id,
)
from .compatibility import license_status
from .config import Settings
from .extraction import (
    build_findings,
    extract_commands,
    extract_env_vars,
    extract_entrypoints,
    readme_excerpts,
)
from .github import (
    BudgetExhausted,
    GitHubClient,
    GitHubError,
    GitHubNotFound,
    RateLimited,
    RequestBudget,
    ResolvedRepo,
    SearchRepo,
    TreeEntry,
    TreeResult,
)
from .manifests import is_manifest_path, parse_manifest
from .models import (
    ActivityEvidence,
    Candidate,
    CandidateRecord,
    Constraints,
    DependencyFact,
    DiscoveryResult,
    Ecosystem,
    InspectResult,
    LicenseEvidence,
    ManifestSummary,
    PackageRef,
    PreparedResult,
    ProfileResult,
    SetupStep,
    TargetProfile,
    validate_queries,
)
from .profiler import InvalidWorkspaceRoot, profile_workspace
from .staging import (
    CloneError,
    GitUnavailable,
    RepoSnapshotCache,
    SnapshotTooLarge,
    StagingError,
    SubprocessGitRunner,
)

_INVALID_TARGET_MESSAGE = "target_component_path must be an existing directory."
_CANDIDATE_NOT_FOUND_MESSAGE = (
    "Unknown candidate_id; it may have expired or come from another cache. "
    "Call cregit_discover again."
)
_CANDIDATE_EXPIRED_MESSAGE = "Candidate expired; call cregit_discover again."
_CACHE_ERROR_MESSAGE = "Candidate cache operation failed."
_GIT_UNAVAILABLE_MESSAGE = "git is required for preparation but was not found."
_CLONE_FAILED_MESSAGE = "Repository snapshot could not be fetched."
_SNAPSHOT_TOO_LARGE_MESSAGE = "Repository snapshot exceeds the cache size limit."
_MULTIPLE_PACKAGES_WARNING = "multiple_packages"
_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")

_MAX_CANDIDATES = 3
_MAX_RESOLVE = 8
_MAX_DESCRIPTION_CHARS = 160
_MAX_INSPECT_FILES = 64
_MAX_INSPECT_FILE_BYTES = 64 * 1024
_README_NAMES = frozenset({"readme.md", "readme.rst", "readme.txt", "readme"})
_ENV_EXAMPLE_NAMES = frozenset({".env.example", ".env.sample"})
_REGULAR_MODES = frozenset({"100644", "100755"})


class EngineError(Exception):
    """Safe domain error carrying a stable code and recovery message."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _invalid_target() -> EngineError:
    return EngineError("invalid_target", _INVALID_TARGET_MESSAGE)


def _resolve_target(target_component_path: str) -> Path:
    if not isinstance(target_component_path, str) or not target_component_path:
        raise _invalid_target()
    try:
        resolved = Path(target_component_path).resolve(strict=True)
        if not resolved.is_dir():
            raise _invalid_target()
    except EngineError:
        raise
    except (OSError, RuntimeError, ValueError):
        raise _invalid_target() from None
    return resolved


def _github_warning(exc: GitHubError) -> str:
    if isinstance(exc, BudgetExhausted):
        return "budget_exhausted"
    if isinstance(exc, RateLimited):
        return "rate_limited"
    if isinstance(exc, GitHubNotFound):
        return "github_not_found"
    return "github_error"


def _clean_spdx(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or text.upper() in {"NOASSERTION", "NONE"}:
        return None
    return text


def _bounded_description(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    text = value.strip()
    if len(text) <= _MAX_DESCRIPTION_CHARS:
        return text
    return text[: _MAX_DESCRIPTION_CHARS - 3] + "..."


class Engine:
    """Coordinate local profiling, bounded discovery, and pinned inspection."""

    def __init__(
        self,
        store: CandidateStore,
        github: GitHubClient,
        snapshots: RepoSnapshotCache,
        settings: Settings,
    ) -> None:
        self.store = store
        self.github = github
        self.snapshots = snapshots
        self.settings = settings

    async def profile(self, target_component_path: str) -> ProfileResult:
        root = _resolve_target(target_component_path)
        try:
            workspace = profile_workspace(root)
        except InvalidWorkspaceRoot:
            raise _invalid_target() from None

        manifests = sorted(workspace.manifests, key=lambda manifest: manifest.path)
        manifest_paths = sorted({manifest.path for manifest in manifests})
        ecosystems = sorted({manifest.ecosystem for manifest in manifests})
        runtimes = sorted(
            {
                runtime.name
                for manifest in manifests
                for runtime in manifest.runtimes
            }
        )
        dependencies = [
            DependencyFact(
                name=dependency.name,
                spec=dependency.spec,
                ecosystem=dependency.ecosystem,
                scope=dependency.scope,
                source=dependency.source,
            )
            for manifest in manifests
            for dependency in manifest.dependencies
        ]
        warnings = sorted(
            set(workspace.warnings)
            | {
                warning
                for manifest in manifests
                for warning in manifest.warnings
            }
        )
        return fit_profile(
            ProfileResult(
                manifest_paths=manifest_paths,
                ecosystems=ecosystems,
                runtimes=runtimes,
                dependencies=dependencies,
                warnings=warnings,
            )
        )

    async def discover(
        self,
        queries,
        ecosystem: Ecosystem,
        constraints: Constraints | None = None,
    ) -> DiscoveryResult:
        try:
            normalized_queries = validate_queries(queries)
        except (TypeError, ValueError) as exc:
            raise EngineError("invalid_queries", str(exc)) from None
        if ecosystem not in ("python", "npm"):
            raise EngineError(
                "invalid_ecosystem", "ecosystem must be 'python' or 'npm'."
            )
        if constraints is None:
            constraints = Constraints()
        if not isinstance(constraints, Constraints):
            raise EngineError(
                "invalid_constraints", "constraints must be a Constraints object."
            )

        budget = RequestBudget(
            self.settings.max_http_requests,
            self.settings.operation_timeout_seconds,
        )
        warnings: set[str] = set()
        search_batches: list[list[SearchRepo]] = []
        for query in normalized_queries:
            try:
                batch = await self.github.search(query, budget=budget)
            except GitHubError as exc:
                warnings.add(_github_warning(exc))
                search_batches.append([])
                continue
            search_batches.append(list(batch))

        shortlist: list[SearchRepo] = []
        seen_search_ids: set[int] = set()
        max_batch = max((len(batch) for batch in search_batches), default=0)
        for index in range(max_batch):
            for batch in search_batches:
                if index >= len(batch):
                    continue
                repo = batch[index]
                if bool(getattr(repo, "private", False)) or bool(
                    getattr(repo, "fork", False)
                ):
                    continue
                repo_id = getattr(repo, "repo_id", None)
                if repo_id in seen_search_ids:
                    continue
                seen_search_ids.add(repo_id)
                shortlist.append(repo)

        license_excluded = False
        filtered_inputs: list[tuple[SearchRepo, bool]] = []
        for repo in shortlist:
            raw_spdx = getattr(repo, "license_spdx", None)
            spdx = raw_spdx if isinstance(raw_spdx, str) else None
            status = license_status(spdx, constraints)
            if status == "violated":
                license_excluded = True
                continue
            unknown = status == "unknown"
            if unknown:
                warnings.add("license_unknown")
            filtered_inputs.append((repo, unknown))
        if license_excluded:
            warnings.add("filtered_by_license")

        selected_inputs = filtered_inputs[:_MAX_RESOLVE]
        search_unknown = {
            getattr(repo, "repo_id", None): unknown
            for repo, unknown in selected_inputs
        }
        repos_to_resolve = [repo for repo, _ in selected_inputs]
        resolved_items: list[ResolvedRepo] = []
        if repos_to_resolve:
            try:
                resolved_items = list(
                    await self.github.resolve(repos_to_resolve, budget=budget)
                )
            except GitHubError as exc:
                warnings.add(_github_warning(exc))

        records: list[CandidateRecord] = []
        seen_resolved_ids: set[int] = set()
        for resolved_repo in resolved_items:
            if bool(getattr(resolved_repo, "private", False)) or bool(
                getattr(resolved_repo, "fork", False)
            ):
                warnings.add("filtered_invalid")
                continue
            sha = getattr(resolved_repo, "commit_sha", None)
            if not isinstance(sha, str) or not _SHA_RE.fullmatch(sha):
                warnings.add("unresolved_candidate")
                continue
            repo_id = getattr(resolved_repo, "repo_id", None)
            if not isinstance(repo_id, int) or isinstance(repo_id, bool):
                warnings.add("filtered_invalid")
                continue
            if repo_id in seen_resolved_ids:
                continue
            seen_resolved_ids.add(repo_id)
            full_name = getattr(resolved_repo, "full_name", None)
            if (
                not isinstance(full_name, str)
                or not _REPO_RE.fullmatch(full_name)
            ):
                warnings.add("filtered_invalid")
                continue

            final_spdx = _clean_spdx(getattr(resolved_repo, "license_spdx", None))
            final_status = license_status(final_spdx, constraints)
            if final_status == "violated":
                warnings.add("filtered_by_license")
                continue
            final_unknown = final_status == "unknown"
            if final_unknown:
                warnings.add("license_unknown")

            candidate_warnings: set[str] = set()
            if search_unknown.get(repo_id, False) or final_unknown:
                candidate_warnings.add("license_unknown")

            stars = getattr(resolved_repo, "stars", 0)
            if not isinstance(stars, int) or isinstance(stars, bool):
                stars = 0
            last_push = getattr(resolved_repo, "last_push", "")
            if not isinstance(last_push, str):
                last_push = ""
            archived = getattr(resolved_repo, "archived", False) is True
            description = _bounded_description(
                getattr(resolved_repo, "description", None)
            )
            candidate_id = new_candidate_id()
            candidate = Candidate(
                candidate_id=candidate_id,
                repo=full_name,
                description=description,
                stars=stars,
                license=LicenseEvidence(
                    spdx=final_spdx,
                    source="github" if final_spdx is not None else "unknown",
                ),
                activity=ActivityEvidence(
                    last_push=last_push,
                    archived=archived,
                ),
                warnings=sorted(candidate_warnings),
            )
            expires_at = datetime.now(timezone.utc) + timedelta(
                seconds=self.settings.candidate_ttl_seconds
            )
            record = CandidateRecord(
                candidate_id=candidate_id,
                repo_id=repo_id,
                repo=full_name,
                commit_sha=sha,
                ecosystem=ecosystem,
                constraints=constraints.model_copy(deep=True),
                candidate=candidate,
                expires_at=expires_at,
            )
            try:
                self.store.put(record)
            except CacheError:
                raise EngineError("cache_error", _CACHE_ERROR_MESSAGE) from None
            records.append(record)
            if len(records) >= _MAX_CANDIDATES:
                break

        if constraints.runtime:
            warnings.add("runtime_unverified")
        result = DiscoveryResult(
            ecosystem=ecosystem,
            candidates=[record.candidate for record in records],
            warnings=sorted(warnings),
        )
        return fit_discovery(result)

    async def inspect(self, candidate_id: str) -> InspectResult:
        try:
            record = self.store.get(candidate_id)
        except CandidateNotFound:
            raise EngineError(
                "candidate_not_found", _CANDIDATE_NOT_FOUND_MESSAGE
            ) from None
        except CandidateExpired:
            raise EngineError(
                "candidate_expired", _CANDIDATE_EXPIRED_MESSAGE
            ) from None
        except CacheError:
            raise EngineError("cache_error", _CACHE_ERROR_MESSAGE) from None

        budget = RequestBudget(
            self.settings.max_http_requests,
            self.settings.operation_timeout_seconds,
        )
        warnings: set[str] = set()
        entries: list[TreeEntry] = []
        tree_available = True
        try:
            tree_result = await self.github.tree(
                record.repo, record.commit_sha, budget=budget
            )
        except GitHubError as exc:
            warnings.add(_github_warning(exc))
            tree_available = False
        else:
            entries = list(getattr(tree_result, "entries", []) or [])
            if getattr(tree_result, "truncated", False) is True:
                warnings.add("tree_truncated")

        selected_paths: list[str] = []
        if tree_available:
            selected_paths, skipped = _select_inspect_paths(entries)
            if skipped:
                warnings.add("file_selection_truncated")

        fetched: dict[str, str] = {}
        if selected_paths:
            try:
                raw_fetched = await self.github.files(
                    record.repo,
                    record.commit_sha,
                    selected_paths,
                    budget=budget,
                )
            except GitHubError as exc:
                warnings.add(_github_warning(exc))
            else:
                if isinstance(raw_fetched, dict):
                    for path in selected_paths:
                        text = raw_fetched.get(path)
                        if isinstance(text, str):
                            fetched[path] = text
                if any(path not in fetched for path in selected_paths):
                    warnings.add("missing_files")

        manifest_paths = sorted(
            path for path in fetched if is_manifest_path(path)
        )
        manifests: list[ManifestSummary] = []
        for path in manifest_paths:
            summary = parse_manifest(path, fetched[path])
            if summary is None:
                continue
            if summary.warnings:
                summary = summary.model_copy(
                    update={"warnings": sorted(set(summary.warnings))}
                )
            manifests.append(summary)
        manifests.sort(key=lambda manifest: manifest.path)
        if not manifests:
            warnings.add("missing_manifest")
        for manifest in manifests:
            warnings.update(manifest.warnings)

        result = InspectResult(
            candidate_id=record.candidate_id,
            repo=record.repo,
            commit_sha=record.commit_sha,
            ecosystem=record.ecosystem,
            manifests=manifests,
            readme=readme_excerpts(fetched),
            warnings=sorted(warnings),
        )
        return fit_inspect(result)

    async def prepare(
        self, candidate_id: str, target_component_path: str
    ) -> PreparedResult:
        try:
            record = self.store.get(candidate_id)
        except CandidateNotFound:
            raise EngineError(
                "candidate_not_found", _CANDIDATE_NOT_FOUND_MESSAGE
            ) from None
        except CandidateExpired:
            raise EngineError(
                "candidate_expired", _CANDIDATE_EXPIRED_MESSAGE
            ) from None
        except CacheError:
            raise EngineError("cache_error", _CACHE_ERROR_MESSAGE) from None

        root = _resolve_target(target_component_path)
        try:
            workspace = profile_workspace(root)
        except InvalidWorkspaceRoot:
            raise _invalid_target() from None

        target_manifests = sorted(
            workspace.manifests, key=lambda manifest: manifest.path
        )
        target_ecosystems = sorted(
            {manifest.ecosystem for manifest in target_manifests}
        )
        target_runtimes = sorted(
            {
                runtime.name
                for manifest in target_manifests
                for runtime in manifest.runtimes
            }
        )
        target = TargetProfile(
            manifests=target_manifests,
            ecosystems=target_ecosystems,
            runtimes=target_runtimes,
        )

        try:
            snapshot = self.snapshots.load(
                record.repo_id, record.repo, record.commit_sha
            )
            if isawaitable(snapshot):
                snapshot = await snapshot
        except GitUnavailable:
            raise EngineError(
                "git_unavailable", _GIT_UNAVAILABLE_MESSAGE
            ) from None
        except SnapshotTooLarge:
            raise EngineError(
                "snapshot_too_large", _SNAPSHOT_TOO_LARGE_MESSAGE
            ) from None
        except CloneError:
            raise EngineError("clone_failed", _CLONE_FAILED_MESSAGE) from None
        except StagingError:
            raise EngineError("clone_failed", _CLONE_FAILED_MESSAGE) from None

        files = snapshot.files
        manifest_paths = sorted(
            path for path in files if is_manifest_path(path)
        )
        manifests: list[ManifestSummary] = []
        for path in manifest_paths:
            summary = parse_manifest(path, files[path])
            if summary is None:
                continue
            if summary.warnings:
                summary = summary.model_copy(
                    update={"warnings": sorted(set(summary.warnings))}
                )
            manifests.append(summary)
        manifests.sort(key=lambda manifest: manifest.path)

        warnings: set[str] = set(workspace.warnings)
        for manifest in target_manifests:
            warnings.update(manifest.warnings)
        for manifest in manifests:
            warnings.update(manifest.warnings)
        warnings.update(snapshot.warnings)
        warnings.update(record.candidate.warnings)

        env = extract_env_vars(files)

        setup_steps: list[SetupStep] = []
        seen_steps: set[tuple[str, str, str]] = set()
        for step in extract_commands(files):
            key = (step.command, step.source, step.origin)
            if key in seen_steps:
                continue
            seen_steps.add(key)
            setup_steps.append(step)
        for manifest in manifests:
            for script in manifest.scripts:
                step = SetupStep(
                    command=script.command,
                    source=script.source,
                    origin="manifest",
                )
                key = (step.command, step.source, step.origin)
                if key in seen_steps:
                    continue
                seen_steps.add(key)
                setup_steps.append(step)

        entrypoints, entrypoint_warnings = extract_entrypoints(files, manifests)
        warnings.update(entrypoint_warnings)

        packages = [_package_ref(manifest) for manifest in manifests]
        if len(packages) > 2:
            warnings.add(_MULTIPLE_PACKAGES_WARNING)

        target_runtime_facts = [
            runtime
            for manifest in target_manifests
            for runtime in manifest.runtimes
        ]
        findings = build_findings(
            files=files,
            manifests=manifests,
            license_expression=record.candidate.license.spdx,
            constraints=record.constraints,
            target_runtimes=target_runtime_facts,
            commands=setup_steps,
        )

        result = PreparedResult(
            candidate_id=record.candidate_id,
            repo=record.repo,
            commit_sha=record.commit_sha,
            license=record.candidate.license.model_copy(deep=True),
            packages=packages,
            target=target,
            install=setup_steps,
            env=env,
            entrypoints=entrypoints,
            findings=findings,
            warnings=sorted(warnings),
            untrusted=True,
        )
        return fit_prepare(result)

    async def aclose(self) -> None:
        close = getattr(self.github, "aclose", None)
        if not callable(close):
            return
        try:
            result = close()
            if isawaitable(result):
                await result
        except Exception:
            return


def _package_ref(manifest: ManifestSummary) -> PackageRef:
    name = manifest.name
    if not name:
        normalized = manifest.path.replace("\\", "/")
        parts = [part for part in normalized.split("/") if part and part != "."]
        if len(parts) > 1:
            name = parts[-2]
        else:
            stem = parts[-1] if parts else normalized
            for suffix in (".toml", ".json", ".txt"):
                if stem.lower().endswith(suffix):
                    stem = stem[: -len(suffix)]
                    break
            name = stem or manifest.path or "package"
    return PackageRef(
        name=name,
        version=manifest.version,
        ecosystem=manifest.ecosystem,
        manifest=manifest.path,
    )


def _is_safe_tree_path(path: Any) -> bool:
    if not isinstance(path, str) or not path:
        return False
    if path.startswith("/") or path.endswith("/") or "\\" in path:
        return False
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in path):
        return False
    return all(part not in {"", ".", ".."} for part in path.split("/"))


def _is_relevant_inspect_path(path: str) -> bool:
    if is_manifest_path(path):
        return True
    name = path.rsplit("/", 1)[-1].lower()
    if name in _README_NAMES:
        return True
    if name in {"license", "copying", "notice"}:
        return True
    if name.startswith("license.") or name.startswith("copying."):
        return True
    return name in _ENV_EXAMPLE_NAMES


def _select_inspect_paths(
    entries: list[TreeEntry],
) -> tuple[list[str], bool]:
    skipped = False
    candidates: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        path = getattr(entry, "path", None)
        if not isinstance(path, str) or not path:
            skipped = True
            continue
        if not _is_relevant_inspect_path(path):
            continue
        if not _is_safe_tree_path(path):
            skipped = True
            continue
        if path in seen:
            skipped = True
            continue
        if (
            getattr(entry, "kind", None) != "file"
            or getattr(entry, "mode", None) not in _REGULAR_MODES
        ):
            skipped = True
            continue
        size = getattr(entry, "size", None)
        if (
            not isinstance(size, int)
            or isinstance(size, bool)
            or size < 0
            or size > _MAX_INSPECT_FILE_BYTES
        ):
            skipped = True
            continue
        seen.add(path)
        candidates.append(path)
    candidates.sort()
    if len(candidates) > _MAX_INSPECT_FILES:
        skipped = True
        candidates = candidates[:_MAX_INSPECT_FILES]
    return candidates, skipped


def create_engine(settings: Settings) -> Engine:
    github = GitHubClient(
        token=settings.github_token, timeout=settings.request_timeout_seconds
    )
    store = CandidateStore(settings.cache_root / "candidates.db")
    snapshots = RepoSnapshotCache(
        settings.cache_root,
        settings.clone_max_bytes,
        SubprocessGitRunner(),
        timeout=settings.git_timeout_seconds,
    )
    return Engine(store, github, snapshots, settings)


__all__ = ["Engine", "EngineError", "create_engine"]
