import json

import httpx
import pytest

from cregit_ai.github import (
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
    public_query,
)

SHA = "a" * 40


def make_search(
    full_name: str = "ok/public",
    *,
    repo_id: int = 42,
    description: str | None = "A public repo",
    stars: int = 10,
    license_spdx: str | None = "MIT",
    archived: bool = False,
    last_push: str = "2026-12-15",
    fork: bool = False,
    private: bool = False,
    primary_language: str | None = "Python",
) -> SearchRepo:
    return SearchRepo(
        repo_id=repo_id,
        full_name=full_name,
        description=description,
        stars=stars,
        license_spdx=license_spdx,
        archived=archived,
        last_push=last_push,
        fork=fork,
        private=private,
        primary_language=primary_language,
    )


def public_search(full_name: str = "ok/public", **overrides) -> SearchRepo:
    return make_search(full_name, **overrides)


def private_search(full_name: str) -> SearchRepo:
    return make_search(full_name, repo_id=43, private=True)


def fork_search(full_name: str) -> SearchRepo:
    return make_search(full_name, repo_id=44, fork=True)


SAMPLE_SEARCH_ITEM = {
    "id": 42,
    "full_name": "ok/public",
    "description": "A public repo",
    "stargazers_count": 10,
    "license": {"spdx_id": "MIT"},
    "archived": False,
    "pushed_at": "2026-12-15T12:34:56Z",
    "fork": False,
    "private": False,
    "language": "Python",
}


def make_resolved(
    full_name: str,
    *,
    sha: str | None = SHA,
    repo_id: int = 42,
    is_private: object = False,
    is_fork: object = False,
    license_spdx: object = "MIT",
    description: str | None = "Resolved description",
    stars: int = 99,
    archived: bool = False,
    pushed_at: str | None = "2026-12-15T12:34:56Z",
) -> dict:
    node = {
        "databaseId": repo_id,
        "nameWithOwner": full_name,
        "description": description,
        "stargazerCount": stars,
        "licenseInfo": None if license_spdx is None else {"spdxId": license_spdx},
        "isArchived": archived,
        "pushedAt": pushed_at,
        "isPrivate": is_private,
        "isFork": is_fork,
        "defaultBranchRef": None if sha is None else {"target": {"oid": sha}},
    }
    return node


SAMPLE_RESOLVED = make_resolved("a/b")


def search_handler(items, seen=None):
    def handler(request):
        if seen is not None:
            seen.append(request)
        return httpx.Response(200, json={"items": items})

    return handler


def resolve_batch_handler(seen=None, *, overrides=None):
    """Build GraphQL nodes for every alias variable pair in the request."""

    overrides = overrides or {}

    def handler(request):
        body = json.loads(request.content)
        if seen is not None:
            seen.append(body)
        variables = body["variables"]
        data = {}
        index = 0
        while f"o{index}" in variables:
            owner = variables[f"o{index}"]
            name = variables[f"n{index}"]
            full_name = f"{owner}/{name}"
            data[f"r{index}"] = make_resolved(full_name, **overrides.get(index, {}))
            index += 1
        return httpx.Response(200, json={"data": data})

    return handler


# --- RequestBudget ---------------------------------------------------------


def test_request_budget_counts_requests_and_rejects_over_limit():
    budget = RequestBudget(2, 5)
    budget.take()
    budget.take()
    with pytest.raises(BudgetExhausted):
        budget.take()


def test_request_budget_uses_clock_for_deadline():
    now = [10.0]
    budget = RequestBudget(5, 5, clock=lambda: now[0])
    budget.take()
    now[0] = 14.9
    budget.take()
    now[0] = 15.0
    with pytest.raises(BudgetExhausted):
        budget.take()


async def test_exhausted_budget_raises_before_sending_request():
    calls = []
    handler = search_handler([SAMPLE_SEARCH_ITEM], seen=calls)
    client = GitHubClient(token="secret", transport=httpx.MockTransport(handler))
    with pytest.raises(BudgetExhausted):
        await client.search("x", budget=RequestBudget(0, 5))
    assert calls == []


async def test_exhausted_budget_after_one_request_sends_no_second_request():
    calls = []
    handler = search_handler([SAMPLE_SEARCH_ITEM], seen=calls)
    client = GitHubClient(token="secret", transport=httpx.MockTransport(handler))
    budget = RequestBudget(1, 5)
    await client.search("x", budget=budget)
    with pytest.raises(BudgetExhausted):
        await client.search("y", budget=budget)
    assert len(calls) == 1


async def test_expired_budget_timeout_raises_before_sending_request():
    now = [0.0]
    calls = []
    handler = search_handler([], seen=calls)
    client = GitHubClient(transport=httpx.MockTransport(handler))
    budget = RequestBudget(5, 5, clock=lambda: now[0])
    now[0] = 6.0
    with pytest.raises(BudgetExhausted):
        await client.search("x", budget=budget)
    assert calls == []


# --- Search ---------------------------------------------------------------


async def test_search_uses_token_header_and_no_redirects():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"items": [SAMPLE_SEARCH_ITEM]})

    client = GitHubClient(token="secret", transport=httpx.MockTransport(handler))
    budget = RequestBudget(max_requests=5, timeout_seconds=5)
    repos = await client.search("vector database", budget=budget)
    assert repos[0].repo_id == 42
    assert seen[0].url.host == "api.github.com"
    assert seen[0].headers["authorization"] == "Bearer secret"
    assert seen[0].url.params["q"] == "vector database fork:false is:public"
    assert "secret" not in str(seen[0].url)
    assert seen[0].method == "GET"
    assert seen[0].url.path == "/search/repositories"


async def test_search_parses_public_repo_fields_and_date():
    seen = []
    item = {
        **SAMPLE_SEARCH_ITEM,
        "archived": True,
        "language": None,
        "license": {"spdx_id": "Apache-2.0"},
    }
    client = GitHubClient(transport=httpx.MockTransport(search_handler([item], seen)))
    repos = await client.search("vector database", budget=RequestBudget(5, 5))
    assert seen[0].headers.get("authorization") is None
    assert repos == [
        SearchRepo(
            repo_id=42,
            full_name="ok/public",
            description="A public repo",
            stars=10,
            license_spdx="Apache-2.0",
            archived=True,
            last_push="2026-12-15",
            fork=False,
            private=False,
            primary_language=None,
        )
    ]


async def test_qualifiers_are_stripped_and_private_fork_objects_dropped():
    seen = []
    items = [
        {**SAMPLE_SEARCH_ITEM, "id": 1, "full_name": "ok/public"},
        {**SAMPLE_SEARCH_ITEM, "id": 2, "full_name": "no/private", "private": True},
        {**SAMPLE_SEARCH_ITEM, "id": 3, "full_name": "no/fork", "fork": True},
    ]
    handler = search_handler(items, seen)
    client = GitHubClient(transport=httpx.MockTransport(handler))
    repos = await client.search(
        "vector db Fork:true is:private -is:public", budget=RequestBudget(5, 5)
    )
    assert seen[0].url.params["q"] == "vector db fork:false is:public"
    assert [r.full_name for r in repos] == ["ok/public"]


async def test_qualifier_stripping_handles_comma_lists_and_keeps_quoted_phrases():
    seen = []
    query = (
        'vector "is:private phrase" is:private,public fork:only -is:FORK '
        'is:true is:false is:only Fork:False "exact phrase" python'
    )
    client = GitHubClient(transport=httpx.MockTransport(search_handler([], seen)))
    await client.search(query, budget=RequestBudget(5, 5))
    assert seen[0].url.params["q"] == (
        'vector "is:private phrase" "exact phrase" python fork:false is:public'
    )


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("x is:private,archived", "x fork:false is:public"),
        ("x fork:false,is:public", "x fork:false is:public"),
        ("x is:private,is:public", "x fork:false is:public"),
        ("x is:private,something", "x fork:false is:public"),
        ("x is:public,something", "x fork:false is:public"),
        ("x is:fork,something", "x fork:false is:public"),
        ("x is:true,something", "x fork:false is:public"),
        ("x is:false,something", "x fork:false is:public"),
        ("x is:only,something", "x fork:false is:public"),
        ("x is:privateer", "x fork:false is:public"),
        ("x fork:anything", "x fork:false is:public"),
        ("x -Fork:true,only", "x fork:false is:public"),
        ("x fork:", "x fork:false is:public"),
        ("x is:archived", "x is:archived fork:false is:public"),
        ("x is:archived,license:mit", "x is:archived,license:mit fork:false is:public"),
        ('x "is:private,archived"', 'x "is:private,archived" fork:false is:public'),
    ],
)
def test_public_query_strips_mixed_comma_and_prefixed_forms(query, expected):
    assert public_query(query) == expected


async def test_search_strips_mixed_comma_qualifiers_before_sending():
    seen = []
    query = (
        'x is:private,archived fork:false,is:public is:private,is:public '
        'is:public,something fork:only,something is:privateer '
        'is:archived is:archived,license:mit "is:private,archived" -fork:true,is:fork'
    )
    client = GitHubClient(transport=httpx.MockTransport(search_handler([], seen)))
    await client.search(query, budget=RequestBudget(5, 5))
    assert seen[0].url.params["q"] == (
        'x is:archived is:archived,license:mit "is:private,archived" '
        "fork:false is:public"
    )


async def test_search_returns_only_explicitly_public_non_fork_objects():
    seen = []
    base = SAMPLE_SEARCH_ITEM
    items = [
        {**base, "id": 1, "full_name": "ok/one"},
        {k: v for k, v in base.items() if k != "private"} | {"id": 2, "full_name": "no/missing"},
        {k: v for k, v in base.items() if k != "fork"} | {"id": 3, "full_name": "no/missing"},
        {**base, "id": 4, "full_name": "no/null", "private": None},
        {**base, "id": 5, "full_name": "no/isprivate", "isPrivate": True},
        {**base, "id": 6, "full_name": "no/isfork", "isFork": True},
        {**base, "id": 7, "full_name": "ok/two", "isPrivate": False, "isFork": False},
    ]
    client = GitHubClient(transport=httpx.MockTransport(search_handler(items, seen)))
    repos = await client.search("query", budget=RequestBudget(5, 5))
    assert [r.full_name for r in repos] == ["ok/one", "ok/two"]


async def test_search_noassertion_none_and_missing_licenses_become_none():
    seen = []
    items = [
        {**SAMPLE_SEARCH_ITEM, "id": 1, "full_name": "ok/noassertion", "license": {"spdx_id": "NOASSERTION"}},
        {**SAMPLE_SEARCH_ITEM, "id": 2, "full_name": "ok/none", "license": {"spdx_id": "NONE"}},
        {**SAMPLE_SEARCH_ITEM, "id": 3, "full_name": "ok/null", "license": None},
        {k: v for k, v in SAMPLE_SEARCH_ITEM.items() if k != "license"} | {"id": 4, "full_name": "ok/missing"},
        {**SAMPLE_SEARCH_ITEM, "id": 5, "full_name": "ok/mit", "license": {"spdx_id": "MIT"}},
    ]
    client = GitHubClient(transport=httpx.MockTransport(search_handler(items, seen)))
    repos = await client.search("query", budget=RequestBudget(5, 5))
    assert [(r.full_name, r.license_spdx) for r in repos] == [
        ("ok/noassertion", None),
        ("ok/none", None),
        ("ok/null", None),
        ("ok/missing", None),
        ("ok/mit", "MIT"),
    ]


async def test_search_malformed_response_is_safe_error():
    marker = "SECRET_BODY_MARKER"
    client = GitHubClient(
        token="secret",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"items": marker})),
    )
    with pytest.raises(GitHubError) as exc:
        await client.search("query", budget=RequestBudget(5, 5))
    assert marker not in str(exc.value)
    assert "secret" not in str(exc.value)


# --- Errors / transport ---------------------------------------------------


async def test_rate_limit_does_not_retry_or_leak_token():
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        return httpx.Response(403, headers={"x-ratelimit-remaining": "0"}, json={"message": "limited"})

    client = GitHubClient(token="secret", transport=httpx.MockTransport(handler))
    with pytest.raises(RateLimited) as exc:
        await client.search("x", budget=RequestBudget(5, 5))
    assert calls == 1 and "secret" not in str(exc.value)
    assert "limited" not in str(exc.value)


async def test_429_maps_to_rate_limited_without_retry():
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        return httpx.Response(429, json={"message": "slow down"})

    client = GitHubClient(token="secret", transport=httpx.MockTransport(handler))
    with pytest.raises(RateLimited) as exc:
        await client.search("x", budget=RequestBudget(5, 5))
    assert calls == 1
    assert "secret" not in str(exc.value) and "slow down" not in str(exc.value)


async def test_403_rate_limit_message_maps_to_rate_limited_without_retry():
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        return httpx.Response(403, json={"message": "API rate limit exceeded for acct-9876"})

    client = GitHubClient(token="secret", transport=httpx.MockTransport(handler))
    with pytest.raises(RateLimited) as exc:
        await client.search("x", budget=RequestBudget(5, 5))
    assert calls == 1
    assert "secret" not in str(exc.value)
    assert "acct-9876" not in str(exc.value)


async def test_redirect_is_not_followed():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(
            302,
            headers={"location": "https://evil.example/redirected", "x-secret": "secret"},
        )

    client = GitHubClient(token="secret", transport=httpx.MockTransport(handler))
    with pytest.raises(GitHubError) as exc:
        await client.search("x", budget=RequestBudget(5, 5))
    assert len(calls) == 1
    assert str(calls[0].url).startswith("https://api.github.com/")
    assert "evil.example" not in str(exc.value)
    assert "secret" not in str(exc.value)


@pytest.mark.parametrize(
    ("status", "headers", "expected"),
    [
        (403, {}, GitHubError),
        (404, {}, GitHubNotFound),
        (500, {}, GitHubError),
        (502, {}, GitHubError),
    ],
)
async def test_http_statuses_map_to_typed_errors_without_body_or_token(status, headers, expected):
    marker = "RESPONSE_BODY_SECRET"
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        return httpx.Response(status, headers=headers, json={"message": marker})

    client = GitHubClient(token="secret", transport=httpx.MockTransport(handler))
    with pytest.raises(expected) as exc:
        await client.search("x", budget=RequestBudget(5, 5))
    assert calls == 1
    assert marker not in str(exc.value)
    assert "secret" not in str(exc.value)
    assert isinstance(exc.value, GitHubError)


def test_error_hierarchy():
    assert issubclass(BudgetExhausted, GitHubError)
    assert issubclass(RateLimited, GitHubError)
    assert issubclass(GitHubNotFound, GitHubError)


async def test_transport_errors_become_safe_github_error():
    def handler(request):
        raise httpx.ConnectError("secret connect detail", request=request)

    client = GitHubClient(token="secret", transport=httpx.MockTransport(handler))
    with pytest.raises(GitHubError) as exc:
        await client.search("x", budget=RequestBudget(5, 5))
    assert "secret" not in str(exc.value)
    assert "connect detail" not in str(exc.value)


async def test_timeout_errors_become_safe_github_error():
    def handler(request):
        raise httpx.ReadTimeout("secret timeout detail", request=request)

    client = GitHubClient(token="secret", transport=httpx.MockTransport(handler))
    with pytest.raises(GitHubError) as exc:
        await client.search("x", budget=RequestBudget(5, 5))
    assert "secret" not in str(exc.value)
    assert "timeout detail" not in str(exc.value)


# --- Resolve --------------------------------------------------------------


async def test_resolve_drops_private_and_fork_nodes():
    payload = {
        "data": {
            "r0": SAMPLE_RESOLVED,
            "r1": {**SAMPLE_RESOLVED, "isPrivate": True},
            "r2": {**SAMPLE_RESOLVED, "isFork": True},
        }
    }
    client = GitHubClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    )
    resolved = await client.resolve(
        [public_search("a/b"), private_search("c/d"), fork_search("e/f")],
        budget=RequestBudget(5, 5),
    )
    assert [r.full_name for r in resolved] == ["a/b"]


async def test_resolve_parses_fields_and_noassertion_license():
    payload = {
        "data": {
            "r0": make_resolved(
                "a/b",
                sha="b" * 40,
                repo_id=77,
                license_spdx="NOASSERTION",
                description="desc",
                stars=55,
                archived=True,
                pushed_at="2026-12-14T23:59:59Z",
            )
        }
    }
    client = GitHubClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    )
    resolved = await client.resolve([public_search("a/b")], budget=RequestBudget(5, 5))
    assert resolved == [
        ResolvedRepo(
            repo_id=77,
            full_name="a/b",
            description="desc",
            stars=55,
            license_spdx=None,
            archived=True,
            last_push="2026-12-14",
            private=False,
            fork=False,
            commit_sha="b" * 40,
        )
    ]


async def test_resolve_drops_missing_sha_bad_sha_and_missing_or_true_flags():
    names = [
        "ok/good",
        "no/missing-private",
        "no/missing-fork",
        "no/no-sha",
        "no/empty-sha",
        "no/bad-sha",
        "no/null-private",
        "no/private-flag",
        "no/fork-flag",
        "no/short-sha",
    ]
    good_node = make_resolved("ok/good", sha="c" * 40)
    missing_private = {k: v for k, v in make_resolved("no/missing-private").items() if k != "isPrivate"}
    missing_fork = {k: v for k, v in make_resolved("no/missing-fork").items() if k != "isFork"}
    payload = {
        "data": {
            "r0": good_node,
            "r1": missing_private,
            "r2": missing_fork,
            "r3": make_resolved("no/no-sha", sha=None),
            "r4": make_resolved("no/empty-sha", sha=""),
            "r5": make_resolved("no/bad-sha", sha="g" * 40),
            "r6": make_resolved("no/null-private", is_private=None),
            "r7": make_resolved("no/private-flag", is_private=True),
            "r8": make_resolved("no/fork-flag", is_fork=True),
            "r9": make_resolved("no/short-sha", sha="abc123"),
        }
    }
    payload["data"]["r3"].pop("defaultBranchRef")
    client = GitHubClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    )
    resolved = await client.resolve(
        [public_search(name) for name in names], budget=RequestBudget(5, 5)
    )
    assert [r.full_name for r in resolved] == ["ok/good"]
    assert resolved[0].commit_sha == "c" * 40


async def test_resolve_uses_graphql_variables_for_owner_and_name():
    seen = []
    handler = resolve_batch_handler(seen)
    client = GitHubClient(
        token="secret", transport=httpx.MockTransport(handler)
    )
    resolved = await client.resolve(
        [public_search("acme/rocket"), public_search("orbit/toolkit")],
        budget=RequestBudget(5, 5),
    )
    assert [r.full_name for r in resolved] == ["acme/rocket", "orbit/toolkit"]
    body = seen[0]
    assert body["query"].count("$o0") == 2
    assert "$n0" in body["query"] and "$o1" in body["query"] and "$n1" in body["query"]
    for literal in ("acme", "rocket", "orbit", "toolkit"):
        assert literal not in body["query"]
    assert body["variables"] == {"o0": "acme", "n0": "rocket", "o1": "orbit", "n1": "toolkit"}


async def test_resolve_batches_at_most_ten_repositories_per_request():
    seen = []
    handler = resolve_batch_handler(seen)
    client = GitHubClient(
        token="secret", transport=httpx.MockTransport(handler)
    )
    repos = [public_search(f"org{i}/repo{i}", repo_id=i + 1) for i in range(11)]
    resolved = await client.resolve(repos, budget=RequestBudget(2, 5))
    assert len(seen) == 2
    counts = [
        sum(1 for key in body["variables"] if key.startswith("o")) for body in seen
    ]
    assert counts == [10, 1]
    assert [r.full_name for r in resolved] == [f"org{i}/repo{i}" for i in range(11)]


async def test_resolve_graphql_not_found_and_error_mapping():
    marker = "GRAPHQL_SECRET_MARKER"
    payload = {"errors": [{"type": "NOT_FOUND", "message": marker}], "data": None}
    client = GitHubClient(
        token="secret",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload)),
    )
    with pytest.raises(GitHubNotFound) as exc:
        await client.resolve([public_search("a/b")], budget=RequestBudget(5, 5))
    assert marker not in str(exc.value) and "secret" not in str(exc.value)

    payload = {"errors": [{"message": marker}], "data": None}
    client = GitHubClient(
        token="secret",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload)),
    )
    with pytest.raises(GitHubError) as exc:
        await client.resolve([public_search("a/b")], budget=RequestBudget(5, 5))
    assert marker not in str(exc.value) and "secret" not in str(exc.value)


async def test_resolve_missing_nodes_are_dropped():
    payload = {"data": {"r0": None}}
    client = GitHubClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload)),
    )
    assert await client.resolve([public_search("a/b")], budget=RequestBudget(5, 5)) == []


@pytest.mark.parametrize(
    "bad_repo",
    [
        "a",
        "a/b/c",
        "a b/c",
        "a/b?x=1",
        "/a/b",
        "a/",
        "./b",
        "a/..",
        "../b",
        ". /b",
        "a/.",
    ],
)
async def test_invalid_repo_names_rejected_before_any_request(bad_repo):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"data": {}})

    client = GitHubClient(token="secret", transport=httpx.MockTransport(handler))
    with pytest.raises(ValueError):
        await client.resolve([public_search(bad_repo)], budget=RequestBudget(5, 5))
    with pytest.raises(ValueError):
        await client.tree(bad_repo, SHA, budget=RequestBudget(5, 5))
    with pytest.raises(ValueError):
        await client.files(bad_repo, SHA, ["README.md"], budget=RequestBudget(5, 5))
    assert calls == []


# --- Tree -----------------------------------------------------------------


async def test_tree_uses_recursive_endpoint_and_maps_entries():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "sha": SHA,
                "truncated": True,
                "tree": [
                    {"path": "README.md", "mode": "100644", "type": "blob", "size": 12},
                    {"path": "bin/run", "mode": "100755", "type": "blob", "size": 5},
                    {"path": "link", "mode": "120000", "type": "blob", "size": 4},
                    {"path": "src", "mode": "040000", "type": "tree"},
                    {"path": "sub", "mode": "160000", "type": "commit", "sha": "c" * 40},
                ],
            },
        )

    client = GitHubClient(transport=httpx.MockTransport(handler))
    result = await client.tree("acme/rocket", SHA, budget=RequestBudget(5, 5))
    assert result == TreeResult(
        entries=[
            TreeEntry("README.md", 12, "100644", "file"),
            TreeEntry("bin/run", 5, "100755", "file"),
            TreeEntry("link", 4, "120000", "symlink"),
            TreeEntry("src", 0, "040000", "dir"),
            TreeEntry("sub", 0, "160000", "submodule"),
        ],
        truncated=True,
    )
    assert seen[0].method == "GET"
    assert seen[0].url.path == f"/repos/acme/rocket/git/trees/{SHA}"
    assert seen[0].url.params["recursive"] == "1"
    assert seen[0].headers.get("authorization") is None


async def test_tree_truncated_defaults_to_false_and_rejects_bad_sha():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"tree": []})

    client = GitHubClient(transport=httpx.MockTransport(handler))
    result = await client.tree("acme/rocket", SHA, budget=RequestBudget(5, 5))
    assert result == TreeResult(entries=[], truncated=False)
    assert len(calls) == 1
    for bad_sha in ("", "abc", "g" * 40, "a" * 40 + "/evil", "a" * 41):
        with pytest.raises(ValueError):
            await client.tree("acme/rocket", bad_sha, budget=RequestBudget(5, 5))
    assert len(calls) == 1


# --- Files ----------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        ".",
        "..",
        "/abs/path",
        "../secret.txt",
        "a/../b.txt",
        "a/./b.txt",
        "a//b.txt",
        "a/",
        "a\\b.txt",
        "a\x00b.txt",
        "a\nb.txt",
    ],
)
async def test_files_rejects_traversal_and_unsafe_paths_before_network(bad_path):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"data": {"repository": {}}})

    client = GitHubClient(token="secret", transport=httpx.MockTransport(handler))
    with pytest.raises(ValueError):
        await client.files("acme/rocket", SHA, ["README.md", bad_path], budget=RequestBudget(5, 5))
    assert calls == []


async def test_files_rejects_bad_sha_before_network():
    calls = []
    client = GitHubClient(
        token="secret",
        transport=httpx.MockTransport(
            lambda request: calls.append(request) or httpx.Response(200, json={})
        ),
    )
    with pytest.raises(ValueError):
        await client.files("acme/rocket", "not-a-sha", ["README.md"], budget=RequestBudget(5, 5))
    assert calls == []


async def test_files_empty_paths_makes_no_request_even_with_exhausted_budget():
    calls = []
    client = GitHubClient(
        transport=httpx.MockTransport(
            lambda request: calls.append(request) or httpx.Response(200, json={})
        ),
    )
    result = await client.files("acme/rocket", SHA, [], budget=RequestBudget(0, 0))
    assert result == {}
    assert calls == []


async def test_files_chunks_eight_uses_variables_and_filters_binary():
    seen = []
    sha = "d" * 40
    paths = [f"src/file{i}.py" for i in range(7)] + ["binary.bin", "missing.txt"]

    def handler(request):
        assert request.method == "POST"
        assert str(request.url) == "https://api.github.com/graphql"
        assert request.headers["authorization"] == "Bearer secret"
        body = json.loads(request.content)
        seen.append(body)
        variables = body["variables"]
        nodes = {}
        index = 0
        while f"expr{index}" in variables:
            expression = variables[f"expr{index}"]
            assert expression.startswith(f"{sha}:")
            path = expression.split(":", 1)[1]
            if path == "binary.bin":
                nodes[f"f{index}"] = {"text": "not text", "isBinary": True}
            elif path == "missing.txt":
                nodes[f"f{index}"] = None
            else:
                nodes[f"f{index}"] = {"text": f"content:{path}", "isBinary": False}
            index += 1
        return httpx.Response(200, json={"data": {"repository": nodes}})

    client = GitHubClient(token="secret", transport=httpx.MockTransport(handler))
    result = await client.files(
        "acme/rocket", sha, paths, budget=RequestBudget(5, 5)
    )
    assert result == {f"src/file{i}.py": f"content:src/file{i}.py" for i in range(7)}
    assert len(seen) == 2
    counts = [
        sum(1 for key in body["variables"] if key.startswith("expr")) for body in seen
    ]
    assert counts == [8, 1]
    for body in seen:
        query = body["query"]
        assert "acme" not in query and "rocket" not in query
        assert "file0.py" not in query and "binary.bin" not in query
        assert "$expr0" in query
        assert "secret" not in query
        assert body["variables"]["owner"] == "acme"
        assert body["variables"]["name"] == "rocket"
        assert "secret" not in json.dumps(body["variables"])
    assert seen[0]["variables"]["expr0"] == f"{sha}:src/file0.py"
    assert seen[1]["variables"]["expr0"] == f"{sha}:missing.txt"


async def test_files_skips_null_and_malformed_blobs():
    payload = {
        "data": {
            "repository": {
                "f0": {"text": "ok", "isBinary": False},
                "f1": {"text": None, "isBinary": False},
                "f2": {"text": "hidden", "isBinary": True},
                "f3": None,
                "f4": "not-a-dict",
            }
        }
    }
    client = GitHubClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    )
    result = await client.files(
        "acme/rocket",
        SHA,
        ["a.txt", "b.txt", "c.txt", "d.txt", "e.txt"],
        budget=RequestBudget(5, 5),
    )
    assert result == {"a.txt": "ok"}


async def test_files_requires_graphql_errors_handling():
    marker = "BLOB_SECRET_MARKER"
    payload = {"errors": [{"message": marker}], "data": None}
    client = GitHubClient(
        token="secret",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload)),
    )
    with pytest.raises(GitHubError) as exc:
        await client.files("acme/rocket", SHA, ["a.txt"], budget=RequestBudget(5, 5))
    assert marker not in str(exc.value) and "secret" not in str(exc.value)


async def test_aclose_closes_client():
    client = GitHubClient(transport=httpx.MockTransport(search_handler([])))
    await client.aclose()
