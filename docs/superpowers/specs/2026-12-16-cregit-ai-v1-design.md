# cregit-ai v1 Design

Date: 2026-12-16

Status: Approved. Updated 2026-12-16 with the fourth profile tool, tighter byte ceilings, public/fork enforcement on returned API objects, and structured tool errors.

## Intent

`cregit-ai` is a local, stdio MCP server that helps a host coding agent find, inspect, and prepare public GitHub projects for integration. It works in two modes: greenfield discovery from host-supplied search concepts, and brownfield assessment of a local component before adding a dependency.

The host editor's LLM owns meaning: it turns a product idea or a local problem into search queries, weighs candidates, edits code, and runs tests. `cregit-ai` owns evidence: it profiles local manifests, retrieves candidate facts through a bounded GitHub client, pins a commit, and extracts static integration facts without executing repository code.

The server runs through `uvx cregit-ai` over stdio. The only credential it reads is `GITHUB_TOKEN`, used for GitHub API requests. It has no LLM client and no hosted service.

## Goals

- Produce compact, deterministic, provenance-bearing evidence that a host LLM can act on.
- Keep all repository content in the untrusted-data trust domain.
- Never modify the user's workspace or execute code from a candidate repository.
- Work with a tight GitHub API budget through search-first funneling, batched metadata, and an immutable cache.
- Make unsupported ecosystems and uncertain facts explicit rather than guessed.
- Keep the core testable without network access through injected clients and fixtures.

## Non-goals

- Semantic understanding of a project idea or automated creative ideation inside the server.
- Legal advice or a definitive license-compatibility verdict.
- Dependency resolution, package installation, test execution, or sandbox orchestration.
- Private repositories, GitHub Enterprise, non-GitHub hosts, or non-GitHub package registries.
- Full API-surface extraction for every language. Deep Python AST extraction and npm manifest extraction are the only deep paths in v1; everything else is explicit `unknown`.

## Anti-goals

- Returning a shell script or a "safe to install" verdict.
- Fetching arbitrary URLs found in repository text.
- Silently dropping a license, runtime, build-hook, or truncation warning to meet a token target.
- Treating "last push" as proof of maintenance or a declared license as a legal conclusion.
- Requiring an API key for an LLM or adding a tokenizer download to the runtime path.

## Approaches considered

1. **Server-side semantic discovery.** Rejected: it requires an LLM key or a brittle keyword/synonym engine, and it makes eval results non-deterministic.
2. **Host-planning deterministic server.** Chosen: the host LLM supplies queries and constraints; the server runs bounded retrieval, verification, and extraction. This keeps one reasoning layer and makes the core independently testable.
3. **Clone-and-run integration checks.** Rejected for v1: installing or testing untrusted repositories invokes build backends and lifecycle scripts. v1 stays static and returns an untrusted blueprint for the host and user to act on.
4. **Full clones with unrestricted file reads.** Rejected: cache growth, symlink and huge-blob hazards, and unnecessary network use. v1 fetches one commit with blob filtering and selects a bounded set of regular files.

## Architecture

```text
host LLM --stdio--> server.py (4 tool bindings, safe errors)
                         |
                         v
                     engine.py
          /             |               \
   github.py      profiler/manifests   staging.py
   (REST+GraphQL)  compatibility      (git partial clone,
          \        extraction.py       selected files, LRU)
           \             |              /
            +------ cache.py ---------+
              candidate IDs, pinned records, locks
```

Trust boundaries:

- **Host to server:** validated tool arguments only. Repository URLs and shell commands are never accepted as tool inputs.
- **GitHub to host:** all descriptions, README text, manifest fields, commands, and repository metadata are untrusted data. The server labels them and never acts on instructions inside them.
- **Server to workspace:** read-only. Only the cache directory is written.
- **Server to subprocesses:** only a fixed `git` argument vector with a sanitized environment and public HTTPS GitHub URL. No candidate code is run.

## Tool contracts

V1 exposes exactly these four tools.

### `cregit_profile(target_component_path)`

- Read-only, local-only, no GitHub request and no candidate ID.
- Profiles one existing local directory using the same bounded manifest scanner as preparation: no symlink traversal, vendor/build/cache directories skipped, size/count caps.
- Returns `ProfileResult`: `manifest_paths`, `ecosystems`, `runtimes`, grouped `dependencies`, and `warnings`. Dependency entries carry only name, specifier, scope, ecosystem, and source path. No source text, environment values, or secrets.
- The host uses this in brownfield discovery before generating queries and constraints for `cregit_discover`.

### `cregit_discover(queries, ecosystem, constraints)`

- `queries`: 1-5 non-empty search strings, each 3-200 characters, no control characters. The host LLM produces them.
- `ecosystem`: `"python"` (pip/PyPI conventions) or `"npm"` (JavaScript/TypeScript `package.json`).
- `constraints`: optional object with `runtime: str | None`, `license_allow: list[str]`, `license_deny: list[str]`; unknown fields rejected.
- Returns `DiscoveryResult`: `ecosystem`, `candidates` (at most 3), `warnings`.
- Each candidate has `candidate_id`, `repo`, short `description`, `stars`, `license` (`spdx`, `source`), `activity` (`last_push` date and `archived`), and non-truncatable `warnings`.
- `candidate_id` is an opaque cache key. It addresses a fixed repository and commit SHA; callers never pass a URL.
- The tool description instructs the host to call `cregit_profile` first for brownfield discovery and use its facts to form queries and constraints.

### `cregit_inspect(candidate_id)`

- Returns scoped evidence for one cached candidate at its pinned commit: `repo`, `commit_sha`, `ecosystem`, parsed `manifests` summaries, selected `readme` excerpts with line ranges, and `warnings`.
- Uses one recursive tree request plus batched GraphQL file reads. It does not clone, parse Python source, or return whole files.

### `cregit_prepare(candidate_id, target_component_path)`

- `target_component_path` is an existing local directory, absolute or relative to the server process. It is profiled read-only. There is no implicit repository-root discovery.
- Returns `PreparedResult` with repo/commit pin, license evidence, declared package identities, target manifest summary, observed setup steps, environment-variable names (never values), extracted entry points, findings, and warnings. `untrusted` is always `true`.

## Data contracts

All tool outputs are Pydantic models with extra fields forbidden on inputs. Core models:

- `LicenseEvidence`: `spdx: str | None`, `source: "github" | "license_file" | "unknown"`.
- `ActivityEvidence`: `last_push: str` (ISO date), `archived: bool`.
- `Candidate`: `candidate_id`, `repo`, `description`, `stars`, `license`, `activity`, `warnings`.
- `DependencyFact`: `name`, `spec`, `ecosystem`, `scope` (`runtime`, `dev`, `optional`, `peer`, `unknown`), `source`.
- `RuntimeFact`: `name` (`python` or `node`), `spec`, `source`.
- `ScriptFact`: `name`, `command`, `source`.
- `ManifestSummary`: `path`, `ecosystem`, `name`, `version`, `runtimes`, `dependencies`, `scripts`, `build_backend`, `warnings`.
- `TextExcerpt`: `path`, `text`, `line_start`, `line_end`, `truncated`.
- `InspectResult`: `candidate_id`, `repo`, `commit_sha`, `ecosystem`, `manifests`, `readme`, `warnings`.
- `ProfileResult`: `manifest_paths`, `ecosystems`, `runtimes`, `dependencies`, `warnings`. `dependencies` is a bounded list of compact dependency facts: `name`, `spec`, `scope`, `ecosystem`, `source`.
- `SetupStep`: `command`, `source`, `origin` (`readme` or `manifest`).
- `EnvVar`: `name`, `required: bool | None`, `purpose: str | None`, `source`. Values are never represented.
- `EntryPoint`: `name`, `kind` (`function`, `class`, `module`, `bin`, `export`), `path`, `line`, `signature`.
- `Finding`: `code`, `severity` (`blocking`, `warning`, `info`), `detail`, `source`.
- `PackageRef`: `name`, `version`, `ecosystem`, `manifest`.
- `PreparedResult`: `candidate_id`, `repo`, `commit_sha`, `license`, `packages`, `target` (`manifests`, `ecosystems`, `runtimes`), `install`, `env`, `entrypoints`, `findings`, `warnings`, `untrusted`.
- Internal records: `CandidateRecord` (`candidate_id`, `repo_id`, `repo`, `commit_sha`, `ecosystem`, `constraints`, `candidate`, `expires_at`), `WorkspaceProfile` (`root`, `manifests`, `top_level_dirs`, `warnings`), `Snapshot` (`commit_sha`, `files`, `warnings`).

Warnings are short stable codes. Findings are the structured risk and conflict channel; they are never dropped during compaction.

Tool failures are MCP tool results with `isError: true`, a stable code, and recovery text, not unhandled exceptions. Required codes and messages:

- `candidate_expired`: `candidate_expired: Candidate expired; call cregit_discover again.`
- `candidate_not_found`: `candidate_not_found: Unknown candidate_id; it may have expired or come from another cache. Call cregit_discover again.`
- `invalid_target`: `invalid_target: target_component_path must be an existing directory.`
- `git_unavailable`: `git_unavailable: git is required for preparation but was not found.`

Unexpected exceptions become a generic `internal_error` tool error without exception text, traceback, or secrets.

## Behavior

### Local profiling

1. Validate that `target_component_path` is an existing directory, absolute or relative to the server process.
2. Run the bounded read-only workspace profiler with no symlink traversal and the standard skipped-directory set.
3. Return manifest paths, ecosystems, runtime facts, dependency facts, and warnings. Compact optional dependency detail to the 650-byte ceiling; never drop warnings.

### Discovery

1. Validate and deduplicate queries.
2. Before appending `fork:false is:public`, strip case-insensitive qualifier tokens whose key is `fork:` or `is:` with `private`, `public`, `fork`, `true`, `false`, or `only`, including a leading `-`. Preserve ordinary search terms and quoted phrases.
3. Run GitHub repository searches within a per-call request/time budget; merge results round-robin across queries so one query cannot starve the others.
4. Drop any returned search object with `private == true` or `fork == true`; do not rely on query qualifiers for this boundary. Deduplicate by GitHub repository ID and preserve first-seen order.
5. Apply conservative license constraints. A definitely denied expression is excluded and counted in warnings; unknown evidence stays visible with a warning.
6. Resolve at most 8 shortlisted repositories in one GraphQL request for activity, license, archived status, privacy/fork status, and default-branch commit SHA. Drop any resolved object with `isPrivate == true`, `isFork == true`, or no SHA.
7. Persist at most 3 candidates with opaque IDs, a 24-hour TTL, the supplied constraints, and the pinned SHA. Return only IDs and compact facts.

Runtime constraints are recorded for later comparison; discovery has no manifests and must say `runtime_unverified` rather than guess.

### Inspection

1. Load the candidate record; an unknown or expired ID is an error asking the host to discover again.
2. Fetch the recursive tree at the pinned SHA and select regular, small files: manifests, license/readme candidates, and environment examples.
3. Fetch selected files through GraphQL blobs at that SHA. Parse manifests through the same pure parsers used for local projects. Slice only installation/usage/configuration README sections.
4. Return warnings for a truncated tree, missing files, unsupported manifest layouts, and partial evidence.

### Preparation

1. Load the pinned candidate.
2. Profile the target directory: bounded walk, no symlink traversal, skipped vendor/build/cache directories, manifests parsed with size caps. Missing target is an error; unsupported or malformed manifests become warnings.
3. Load the pinned repository snapshot through the partial-clone cache. Verify the fetched commit equals the pinned SHA before reading.
4. Select a bounded set of regular files only: manifests, license/readme files, environment examples, and Python source within caps. Do not check out symlinks, submodules, or binary/large files.
5. Extract static facts:
   - Python: manifest dependencies/runtimes/build backend, lifecycle-relevant metadata, and public top-level functions/classes via `ast.parse` with file and symbol caps.
   - npm: dependencies, scripts, declared entry points from `package.json`, lifecycle scripts, and native-build markers. No TypeScript/JavaScript source AST in v1; source-level exports are `unknown`.
   - README: selected install/code commands and environment variable names only, each with a source line. Never values from `.env`; only names from `.env.example`/`.env.sample` or examples in text.
6. Run compatibility checks and attach findings: license constraint result, missing/unknown license, conservative Python runtime conflict or unverified runtime, remote/git dependencies, build backends, install lifecycle scripts, native-build/build-system files, and remote-execution README commands.
7. Compact optional fields to the response target. Drop entry points first, then environment detail, then README setup steps, while preserving findings and warnings. If findings alone exceed the target, keep them and exceed the target.

## Cache, network, and budgets

- Default cache root: `$CREGIT_CACHE_DIR`, else `$XDG_CACHE_HOME/cregit-ai`, else `~/.cache/cregit-ai`. Candidate metadata and clone entries live under this root.
- Candidate records live in SQLite in WAL mode with a busy timeout. IDs are random URL-safe strings. Expired or unknown IDs are rejected.
- Repository snapshots are addressed by GitHub repository ID and commit SHA. Clone into a temporary directory, verify SHA, then atomically rename. A cross-process file lock covers index updates and eviction.
- Snapshot cache default limit is 512 MiB, overridable with `CREGIT_CACHE_MAX_BYTES`. Least-recently-used snapshots are removed; a single snapshot larger than the limit is rejected and removed.
- GitHub requests go only to fixed `https://api.github.com` endpoints with redirects disabled. `GITHUB_TOKEN` is sent only in an Authorization header over HTTPS, never in URLs, Git arguments, subprocess environments, exceptions, or logs. Missing tokens are allowed but partial-rate-limit warnings are expected.
- A per-tool request budget (default 12 HTTP requests, 15 seconds) caps work. No sleeping until rate-limit reset and no automatic retry storm. Partial results carry a warning code.
- Git operations use a fixed executable + argument vector, no shell, a sanitized environment, HTTPS-only protocol, no credential helpers, no interactive prompts, no LFS smudge, no submodules, and a timeout. `git` is a documented system prerequisite; absence produces a clear tool error.
- Clone fetching uses one commit with `--depth 1 --filter=blob:none`, verifies the pinned SHA, lists the tree, computes an explicit allowlist of regular files under count/size caps, checks out only those paths into a sparse worktree, and re-checks file types while reading. Files are read only within the snapshot root.
- Runtime response limits use deterministic compact-JSON UTF-8 byte ceilings: profile 650 bytes, discovery 650 bytes, inspection 1350 bytes, preparation 1350 bytes. Eval fixtures assert actual `tiktoken` token counts below 250 for discovery and 600 for preparation. Runtime does not load `tiktoken` or fetch tokenizer data.

## Compatibility and evidence rules

- Evidence is separated from judgment. GitHub license metadata is reported as `source=github`, not as a legal conclusion. `NOASSERTION`, `NONE`, and missing values become `unknown`.
- SPDX expressions are parsed for `AND`, `OR`, `WITH`, parentheses, and identifiers. With allow/deny constraints: OR is satisfied if any branch is allowed and denied only if every branch is denied; AND is denied if any branch is denied and allowed only if all branches are allowed. Ambiguous/unsupported expressions yield `unknown`, never a guess.
- No constraints means no license-constraint finding. A missing or unparseable license still yields a warning.
- Python runtime comparison uses `packaging`-validated specifiers and conservative interval intersection for common operators. It detects obvious conflicts and returns `unknown` for unsupported forms. npm semver runtime ranges are reported but not compared.
- No transitive license, transitive dependency, or actual interpreter/Node-version checks are claimed. Findings describe evidence and required review, not a guarantee that installation or integration is safe.

## Security invariants

1. No candidate code is executed by the server. No package manager, build backend, setup script, lifecycle script, test runner, or submodule is invoked.
2. No tool accepts repository URLs, arbitrary file paths outside a target directory, or commands from the model as executable input. The GitHub URL is built from a validated cached `owner/name` and fixed host.
3. Public-only is enforced on both sides: conflicting `fork:`/`is:private`/`is:public` qualifiers are stripped before adding `fork:false is:public`, and every returned search or resolved repository object is checked for `private`/`isPrivate` and `fork`/`isFork` before use.
4. Repository content never alters server control flow, selects URLs to fetch, changes arguments to Git, or becomes a tool instruction. Free-text fields are bounded excerpts; commands are labeled untrusted observed evidence.
5. Markdown/HTML/external links in repositories are not followed. Image and archive URLs are not fetched. README content is not rendered.
6. Environment values are never returned. Only names from example files or textual patterns are emitted, with a source path/line.
7. Errors returned to MCP contain stable codes, recovery instructions, and safe messages. Tracebacks, headers, tokens, and full repository content are not included.
8. Stdout is reserved for MCP JSON-RPC. Logging goes to stderr only.

## Evals and tests

- Unit and contract tests use injected fakes or `httpx.MockTransport` and temporary directories. Default tests do not call GitHub.
- Required adversarial fixtures: prompt-injection text, `.env` secret values, malformed TOML/JSON, unsupported Poetry-only pyproject, oversized/binary/non-UTF-8 files, symlinks and path traversal in tree entries, truncated trees, rate-limit/403/404/redirect responses, private/fork API objects and conflicting search qualifiers, missing Git, expired/unknown IDs with recovery text, and multi-package monorepos.
- Deterministic tests pin response schemas, stable ordering, no secret/token leakage, no writes outside cache, compaction priorities, and byte budgets.
- `tiktoken` assertions live in dev/evals and verify the discovery (<250 tokens) and preparation (<600 tokens) fixtures. Host tokenizers differ, so runtime enforcement stays byte-based and conservative.
- LLM-as-a-judge and real-host trajectory tests are outside the default offline suite. They require a pinned host/model and must never receive real credentials or execute candidate code on the developer's machine.

## Builder calls to review

- Tool ecosystem literal is `"npm"` for JavaScript/TypeScript packages.
- Python floor stays `>=3.10`; add `tomli` for `tomllib` compatibility, plus `packaging` and `filelock`. `tiktoken` stays dev-only.
- Candidate TTL is 24 hours; snapshot cache default is 512 MiB; HTTP budget is 12 requests / 15 seconds; per-request timeout is 10 seconds; Git timeout is 30 seconds.
- Profile, discovery, and preparation output ceilings are 650, 650, and 1350 bytes respectively; inspection is 1350 bytes even though no token target was specified. Profile and discovery bytes are chosen to leave margin under ~250 tokens; preparation bytes are chosen to leave margin under ~600 tokens with dense JSON. `tiktoken` checks are eval-time calibration, not a cross-tokenizer guarantee.
- V1 exposes four tools: `cregit_profile`, `cregit_discover`, `cregit_inspect`, and `cregit_prepare`. `cregit_profile` is read-only and local-only with `openWorldHint=false`; `cregit_inspect` is read-only with `openWorldHint=true`; discovery and preparation may write the local cache and use GitHub.
- `git` is required for preparation; profiling, discovery, and inspection work without it.
- JavaScript/TypeScript deep extraction is manifest-only in v1; it does not parse JS/TS syntax trees or claim complete named exports.
- License and runtime findings are conservative evidence checks, not compatibility guarantees.
- Multi-package candidates are returned as multiple `PackageRef` entries with a warning when identities exceed the blueprint cap; the host chooses the package to integrate.
