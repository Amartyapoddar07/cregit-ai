"""Bounded, public-only GitHub retrieval client for cregit-ai."""

from __future__ import annotations

import re
from dataclasses import dataclass
from time import monotonic
from typing import Any, Callable, Sequence

import httpx

BASE_URL = "https://api.github.com"
RESOLVE_BATCH_SIZE = 10
FILES_BATCH_SIZE = 8

_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")

_STRIPPED_QUALIFIER_VALUES = frozenset(
    {"private", "public", "fork", "true", "false", "only"}
)


class GitHubError(Exception):
    """Base error for bounded GitHub client failures."""


class BudgetExhausted(GitHubError):
    """Raised when a request budget is exhausted before a request is sent."""


class RateLimited(GitHubError):
    """Raised when GitHub rejects a request because of rate limiting."""


class GitHubNotFound(GitHubError):
    """Raised when GitHub reports a missing public resource."""


class RequestBudget:
    """Caps requests and elapsed wall time for one operation."""

    def __init__(
        self,
        max_requests: int,
        timeout_seconds: float,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self.max_requests = max_requests
        self.timeout_seconds = timeout_seconds
        self._clock = clock
        self._started = clock()
        self._used = 0

    @property
    def used(self) -> int:
        return self._used

    @property
    def remaining(self) -> int:
        return max(0, self.max_requests - self._used)

    def take(self) -> None:
        if self._used >= self.max_requests:
            raise BudgetExhausted("GitHub request budget exhausted")
        if self._clock() - self._started >= self.timeout_seconds:
            raise BudgetExhausted("GitHub request budget exhausted")
        self._used += 1


@dataclass(frozen=True)
class SearchRepo:
    repo_id: int
    full_name: str
    description: str | None
    stars: int
    license_spdx: str | None
    archived: bool
    last_push: str
    fork: bool
    private: bool
    primary_language: str | None


@dataclass(frozen=True)
class ResolvedRepo:
    repo_id: int
    full_name: str
    description: str | None
    stars: int
    license_spdx: str | None
    archived: bool
    last_push: str
    private: bool
    fork: bool
    commit_sha: str


@dataclass(frozen=True)
class TreeEntry:
    path: str
    size: int
    mode: str
    kind: str


@dataclass(frozen=True)
class TreeResult:
    entries: list[TreeEntry]
    truncated: bool


def _is_valid_repo(value: Any) -> bool:
    if not isinstance(value, str) or not _REPO_RE.fullmatch(value):
        return False
    owner, name = value.split("/", 1)
    return owner not in {".", ".."} and name not in {".", ".."}


def _validate_repo(value: str) -> str:
    if not _is_valid_repo(value):
        raise ValueError("invalid repository name")
    return value


def _validate_sha(value: str) -> str:
    if not isinstance(value, str) or not _SHA_RE.fullmatch(value):
        raise ValueError("invalid commit sha")
    return value


def _validate_path(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("invalid path")
    if value.startswith("/") or value.endswith("/") or "\\" in value:
        raise ValueError("invalid path")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError("invalid path")
    parts = value.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError("invalid path")
    return value


def _tokenize_query(query: str) -> list[str]:
    tokens: list[str] = []
    buffer: list[str] = []
    in_quote = False
    escaped = False
    for ch in query:
        if escaped:
            buffer.append(ch)
            escaped = False
        elif in_quote and ch == "\\":
            buffer.append(ch)
            escaped = True
        elif ch == '"':
            buffer.append(ch)
            in_quote = not in_quote
        elif ch.isspace() and not in_quote:
            if buffer:
                tokens.append("".join(buffer))
                buffer = []
        else:
            buffer.append(ch)
    if buffer:
        tokens.append("".join(buffer))
    return tokens


def _is_stripped_qualifier(token: str) -> bool:
    candidate = token[1:] if token.startswith("-") else token
    if '"' in candidate:
        return False
    key, separator, value = candidate.partition(":")
    if not separator:
        return False
    key_lower = key.lower()
    if key_lower == "fork":
        return True
    if key_lower != "is" or not value:
        return False
    for segment in value.split(","):
        normalized = segment.lstrip("-").strip().lower()
        if not normalized:
            continue
        if normalized in _STRIPPED_QUALIFIER_VALUES:
            return True
        if any(normalized.startswith(part) for part in _STRIPPED_QUALIFIER_VALUES):
            return True
        if normalized.startswith(("is:", "fork:")):
            return True
    return False


def public_query(query: str) -> str:
    """Strip conflicting visibility/fork qualifiers and enforce public non-forks."""

    tokens = [
        token for token in _tokenize_query(query) if not _is_stripped_qualifier(token)
    ]
    tokens.extend(["fork:false", "is:public"])
    return " ".join(tokens)


def _iso_date(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    text = value.strip()
    if len(text) >= 10 and text[4] == "-" and text[7] == "-":
        return text[:10]
    return text


def _extract_license(value: Any, *, key: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, dict):
        raw = value.get(key)
        if raw is None and key != "spdx_id":
            raw = value.get("spdx_id")
        if raw is None:
            raw = value.get("spdxId")
    elif isinstance(value, str):
        raw = value
    else:
        return None
    if not isinstance(raw, str):
        return None
    spdx = raw.strip()
    if not spdx or spdx.upper() in {"NOASSERTION", "NONE"}:
        return None
    return spdx


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _optional_explicit_false(item: dict[str, Any], *keys: str) -> bool:
    for key in keys:
        if key in item and item[key] is not False:
            return False
    return True


def _looks_rate_limited(response: httpx.Response) -> bool:
    remaining = response.headers.get("x-ratelimit-remaining")
    if remaining is not None and remaining.strip() == "0":
        return True
    if "retry-after" in response.headers:
        return True
    try:
        payload = response.json()
    except ValueError:
        return False
    message = payload.get("message") if isinstance(payload, dict) else None
    return isinstance(message, str) and "rate limit" in message.lower()


def _resolve_query(count: int) -> str:
    definitions: list[str] = []
    fields: list[str] = []
    for index in range(count):
        definitions.append(f"$o{index}: String!, $n{index}: String!")
        fields.append(
            f"  r{index}: repository(owner: $o{index}, name: $n{index}) {{ "
            "databaseId nameWithOwner description stargazerCount "
            "licenseInfo { spdxId } isArchived pushedAt isPrivate isFork "
            "defaultBranchRef { target { oid } } }"
        )
    return "query(" + ", ".join(definitions) + ") {\n" + "\n".join(fields) + "\n}"


def _files_query(
    owner: str, name: str, sha: str, paths: Sequence[str]
) -> tuple[str, dict[str, str]]:
    definitions = ["$owner: String!", "$name: String!"]
    variables: dict[str, str] = {"owner": owner, "name": name}
    fields: list[str] = []
    for index, path in enumerate(paths):
        definitions.append(f"$expr{index}: String!")
        variables[f"expr{index}"] = f"{sha}:{path}"
        fields.append(
            f"    f{index}: object(expression: $expr{index}) "
            "{ ... on Blob { text isBinary } }"
        )
    query = (
        "query("
        + ", ".join(definitions)
        + ") {\n  repository(owner: $owner, name: $name) {\n"
        + "\n".join(fields)
        + "\n  }\n}"
    )
    return query, variables


def _graphql_data(payload: dict[str, Any]) -> dict[str, Any]:
    errors = payload.get("errors")
    data = payload.get("data")
    if isinstance(errors, list) and errors:
        if not isinstance(data, dict):
            if any(
                isinstance(error, dict) and error.get("type") == "NOT_FOUND"
                for error in errors
            ):
                raise GitHubNotFound("GitHub resource not found")
            raise GitHubError("GitHub GraphQL request failed")
    if not isinstance(data, dict):
        raise GitHubError("GitHub returned an invalid response")
    return data


class GitHubClient:
    """Async GitHub client using only fixed api.github.com endpoints."""

    def __init__(
        self,
        *,
        token: str | None = None,
        timeout: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "cregit-ai",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self._client = httpx.AsyncClient(
            base_url=BASE_URL,
            headers=headers,
            timeout=timeout,
            follow_redirects=False,
            transport=transport,
            trust_env=False,
        )

    async def _request_json(
        self,
        method: str,
        path: str,
        *,
        budget: RequestBudget,
        params: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        budget.take()
        try:
            response = await self._client.request(
                method, path, params=params, json=json_body
            )
        except httpx.TimeoutException:
            raise GitHubError("GitHub request timed out") from None
        except httpx.HTTPError:
            raise GitHubError("GitHub request failed") from None

        status = response.status_code
        if status == 429 or (status == 403 and _looks_rate_limited(response)):
            raise RateLimited("GitHub API rate limit exceeded")
        if status == 404:
            raise GitHubNotFound("GitHub resource not found")
        if 200 <= status < 300:
            try:
                payload = response.json()
            except ValueError:
                raise GitHubError("GitHub returned an invalid response") from None
            if not isinstance(payload, dict):
                raise GitHubError("GitHub returned an invalid response")
            return payload
        if 300 <= status < 400:
            raise GitHubError("GitHub redirect was not followed")
        raise GitHubError(f"GitHub request failed with status {status}")

    async def search(
        self, query: str, *, budget: RequestBudget
    ) -> list[SearchRepo]:
        query_text = public_query(query)
        payload = await self._request_json(
            "GET",
            "/search/repositories",
            budget=budget,
            params={"q": query_text},
        )
        items = payload.get("items")
        if not isinstance(items, list):
            raise GitHubError("GitHub returned an invalid search response")
        results: list[SearchRepo] = []
        for item in items:
            if not isinstance(item, dict):
                raise GitHubError("GitHub returned an invalid search response")
            if item.get("private") is not False or item.get("fork") is not False:
                continue
            if not _optional_explicit_false(item, "isPrivate", "isFork"):
                continue
            repo_id = item.get("id")
            full_name = item.get("full_name")
            stars = item.get("stargazers_count", 0)
            if (
                not _is_int(repo_id)
                or not isinstance(full_name, str)
                or not _is_valid_repo(full_name)
                or not _is_int(stars)
            ):
                raise GitHubError("GitHub returned an invalid search response")
            description = item.get("description")
            language = item.get("language")
            results.append(
                SearchRepo(
                    repo_id=repo_id,
                    full_name=full_name,
                    description=description if isinstance(description, str) else None,
                    stars=stars,
                    license_spdx=_extract_license(item.get("license"), key="spdx_id"),
                    archived=item.get("archived") is True,
                    last_push=_iso_date(item.get("pushed_at")),
                    fork=False,
                    private=False,
                    primary_language=language if isinstance(language, str) else None,
                )
            )
        return results

    async def resolve(
        self, repos: Sequence[SearchRepo], *, budget: RequestBudget
    ) -> list[ResolvedRepo]:
        repo_list = list(repos)
        for repo in repo_list:
            _validate_repo(repo.full_name)
        resolved: list[ResolvedRepo] = []
        for start in range(0, len(repo_list), RESOLVE_BATCH_SIZE):
            batch = repo_list[start : start + RESOLVE_BATCH_SIZE]
            resolved.extend(await self._resolve_batch(batch, budget=budget))
        return resolved

    async def _resolve_batch(
        self, batch: Sequence[SearchRepo], *, budget: RequestBudget
    ) -> list[ResolvedRepo]:
        query = _resolve_query(len(batch))
        variables: dict[str, str] = {}
        for index, repo in enumerate(batch):
            owner, name = repo.full_name.split("/", 1)
            variables[f"o{index}"] = owner
            variables[f"n{index}"] = name
        payload = await self._request_json(
            "POST",
            "/graphql",
            budget=budget,
            json_body={"query": query, "variables": variables},
        )
        data = _graphql_data(payload)
        results: list[ResolvedRepo] = []
        for index, repo in enumerate(batch):
            node = data.get(f"r{index}")
            if not isinstance(node, dict):
                continue
            if node.get("isPrivate") is not False or node.get("isFork") is not False:
                continue
            if not _optional_explicit_false(node, "private", "fork"):
                continue
            full_name = node.get("nameWithOwner", repo.full_name)
            if not isinstance(full_name, str) or not _is_valid_repo(full_name):
                continue
            branch = node.get("defaultBranchRef")
            target = branch.get("target") if isinstance(branch, dict) else None
            sha = target.get("oid") if isinstance(target, dict) else None
            if not isinstance(sha, str) or not _SHA_RE.fullmatch(sha):
                continue
            repo_id = node.get("databaseId")
            if not _is_int(repo_id):
                repo_id = repo.repo_id
            stars = node.get("stargazerCount")
            if not _is_int(stars):
                stars = repo.stars
            if "description" in node:
                description = node.get("description")
                description = description if isinstance(description, str) else None
            else:
                description = repo.description
            if "licenseInfo" in node:
                license_spdx = _extract_license(node.get("licenseInfo"), key="spdxId")
            else:
                license_spdx = repo.license_spdx
            if "isArchived" in node:
                archived = node.get("isArchived") is True
            else:
                archived = repo.archived
            if "pushedAt" in node:
                last_push = _iso_date(node.get("pushedAt"))
            else:
                last_push = repo.last_push
            results.append(
                ResolvedRepo(
                    repo_id=repo_id,
                    full_name=full_name,
                    description=description,
                    stars=stars,
                    license_spdx=license_spdx,
                    archived=archived,
                    last_push=last_push,
                    private=False,
                    fork=False,
                    commit_sha=sha,
                )
            )
        return results

    async def tree(
        self, repo: str, sha: str, *, budget: RequestBudget
    ) -> TreeResult:
        _validate_repo(repo)
        _validate_sha(sha)
        payload = await self._request_json(
            "GET",
            f"/repos/{repo}/git/trees/{sha}",
            budget=budget,
            params={"recursive": "1"},
        )
        raw_entries = payload.get("tree")
        if not isinstance(raw_entries, list):
            raise GitHubError("GitHub returned an invalid tree response")
        entries: list[TreeEntry] = []
        for raw in raw_entries:
            if not isinstance(raw, dict):
                raise GitHubError("GitHub returned an invalid tree response")
            path = raw.get("path")
            if not isinstance(path, str):
                raise GitHubError("GitHub returned an invalid tree response")
            mode = raw.get("mode")
            if not isinstance(mode, str):
                mode = ""
            size = raw.get("size", 0)
            if not _is_int(size) or size < 0:
                size = 0
            entry_type = raw.get("type")
            if entry_type == "tree":
                kind = "dir"
            elif entry_type == "commit":
                kind = "submodule"
            elif mode == "120000":
                kind = "symlink"
            elif entry_type == "blob":
                kind = "file"
            elif isinstance(entry_type, str) and entry_type:
                kind = entry_type
            else:
                kind = "unknown"
            entries.append(
                TreeEntry(path=path, size=size, mode=mode, kind=kind)
            )
        return TreeResult(entries=entries, truncated=payload.get("truncated") is True)

    async def files(
        self,
        repo: str,
        sha: str,
        paths: Sequence[str],
        *,
        budget: RequestBudget,
    ) -> dict[str, str]:
        _validate_repo(repo)
        _validate_sha(sha)
        ordered_paths: list[str] = []
        seen: set[str] = set()
        for path in paths:
            _validate_path(path)
            if path not in seen:
                seen.add(path)
                ordered_paths.append(path)
        if not ordered_paths:
            return {}
        owner, name = repo.split("/", 1)
        contents: dict[str, str] = {}
        for start in range(0, len(ordered_paths), FILES_BATCH_SIZE):
            chunk = ordered_paths[start : start + FILES_BATCH_SIZE]
            query, variables = _files_query(owner, name, sha, chunk)
            payload = await self._request_json(
                "POST",
                "/graphql",
                budget=budget,
                json_body={"query": query, "variables": variables},
            )
            data = _graphql_data(payload)
            repository = data.get("repository")
            if repository is None:
                continue
            if not isinstance(repository, dict):
                raise GitHubError("GitHub returned an invalid response")
            for index, path in enumerate(chunk):
                blob = repository.get(f"f{index}")
                if not isinstance(blob, dict):
                    continue
                if blob.get("isBinary") is True:
                    continue
                text = blob.get("text")
                if not isinstance(text, str) or "\x00" in text:
                    continue
                contents[path] = text
        return contents

    async def aclose(self) -> None:
        await self._client.aclose()


__all__ = [
    "BudgetExhausted",
    "GitHubClient",
    "GitHubError",
    "GitHubNotFound",
    "RateLimited",
    "RequestBudget",
    "ResolvedRepo",
    "SearchRepo",
    "TreeEntry",
    "TreeResult",
    "public_query",
]
