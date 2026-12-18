from __future__ import annotations

import json
import sys

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolRequestParams

from cregit_ai.engine import EngineError
from cregit_ai.models import (
    ActivityEvidence,
    Candidate,
    Constraints,
    DependencyFact,
    DiscoveryResult,
    InspectResult,
    LicenseEvidence,
    PreparedResult,
    ProfileResult,
    TargetProfile,
)
from cregit_ai.server import build_server


class FakeEngine:
    def __init__(self) -> None:
        self.profile_calls: list[str] = []
        self.discover_calls: list[tuple] = []
        self.inspect_calls: list[str] = []
        self.prepare_calls: list[tuple[str, str]] = []
        self.closed = 0
        self.profile_result = ProfileResult(
            manifest_paths=["pyproject.toml"],
            ecosystems=["python"],
            runtimes=["python"],
            dependencies=[
                DependencyFact(
                    name="httpx",
                    spec=">=0.29",
                    ecosystem="python",
                    scope="runtime",
                    source="pyproject.toml",
                )
            ],
            warnings=["demo_warning"],
        )
        self.discovery_result = DiscoveryResult(
            ecosystem="python",
            candidates=[
                Candidate(
                    candidate_id="c_abc",
                    repo="owner/repo",
                    description="A small library",
                    stars=12,
                    license=LicenseEvidence(spdx="MIT", source="github"),
                    activity=ActivityEvidence(
                        last_push="2026-01-02", archived=False
                    ),
                    warnings=[],
                )
            ],
            warnings=[],
        )
        self.inspect_result = InspectResult(
            candidate_id="c_abc",
            repo="owner/repo",
            commit_sha="a" * 40,
            ecosystem="python",
            manifests=[],
            readme=[],
            warnings=[],
        )
        self.prepare_result = PreparedResult(
            candidate_id="c_abc",
            repo="owner/repo",
            commit_sha="a" * 40,
            license=LicenseEvidence(spdx="MIT", source="github"),
            packages=[],
            target=TargetProfile(),
            install=[],
            env=[],
            entrypoints=[],
            findings=[],
            warnings=[],
            untrusted=True,
        )

    async def profile(self, target_component_path: str) -> ProfileResult:
        self.profile_calls.append(target_component_path)
        return self.profile_result

    async def discover(
        self,
        queries,
        ecosystem,
        constraints: Constraints | None = None,
    ) -> DiscoveryResult:
        self.discover_calls.append((list(queries), ecosystem, constraints))
        return self.discovery_result

    async def inspect(self, candidate_id: str) -> InspectResult:
        self.inspect_calls.append(candidate_id)
        return self.inspect_result

    async def prepare(
        self, candidate_id: str, target_component_path: str
    ) -> PreparedResult:
        self.prepare_calls.append((candidate_id, target_component_path))
        return self.prepare_result

    async def aclose(self) -> None:
        self.closed += 1


class FailingEngine(FakeEngine):
    async def profile(self, target_component_path: str) -> ProfileResult:
        raise EngineError(
            "invalid_target",
            "target_component_path must be an existing directory.",
        )

    async def discover(
        self,
        queries,
        ecosystem,
        constraints: Constraints | None = None,
    ) -> DiscoveryResult:
        raise EngineError("invalid_queries", "queries must contain entries")

    async def inspect(self, candidate_id: str) -> InspectResult:
        raise EngineError(
            "candidate_expired",
            "Candidate expired. Call cregit_discover again.",
        )

    async def prepare(
        self, candidate_id: str, target_component_path: str
    ) -> PreparedResult:
        raise EngineError(
            "git_unavailable",
            "git is required for preparation but was not found.",
        )


class UnexpectedEngine(FakeEngine):
    async def profile(self, target_component_path: str) -> ProfileResult:
        raise RuntimeError("TRACEBACK secret ghp_token123 /home/user/private")

    async def discover(
        self,
        queries,
        ecosystem,
        constraints: Constraints | None = None,
    ) -> DiscoveryResult:
        raise RuntimeError("TRACEBACK secret ghp_token123 /home/user/private")

    async def inspect(self, candidate_id: str) -> InspectResult:
        raise RuntimeError("TRACEBACK secret ghp_token123 /home/user/private")

    async def prepare(
        self, candidate_id: str, target_component_path: str
    ) -> PreparedResult:
        raise RuntimeError("TRACEBACK secret ghp_token123 /home/user/private")


async def _call_protocol_tool(server, name: str, arguments: dict):
    # MCPServer.call_tool raises ToolError in the installed SDK; the protocol
    # handler turns it into the isError CallToolResult seen by MCP clients.
    return await server._handle_call_tool(
        None, CallToolRequestParams(name=name, arguments=arguments)
    )


async def test_server_exposes_exactly_four_tools():
    server = build_server(FakeEngine())
    tools = {t.name: t for t in await server.list_tools()}
    assert set(tools) == {
        "cregit_profile",
        "cregit_discover",
        "cregit_inspect",
        "cregit_prepare",
    }
    assert tools["cregit_discover"].input_schema["required"] == [
        "queries",
        "ecosystem",
    ]
    assert tools["cregit_profile"].input_schema["required"] == [
        "target_component_path"
    ]
    assert tools["cregit_inspect"].input_schema["required"] == ["candidate_id"]
    assert tools["cregit_prepare"].input_schema["required"] == [
        "candidate_id",
        "target_component_path",
    ]
    assert tools["cregit_profile"].annotations.read_only_hint is True
    assert tools["cregit_profile"].annotations.open_world_hint is False
    assert tools["cregit_profile"].annotations.destructive_hint is False
    assert tools["cregit_inspect"].annotations.read_only_hint is True
    assert tools["cregit_inspect"].annotations.open_world_hint is True
    assert tools["cregit_inspect"].annotations.destructive_hint is False
    assert tools["cregit_discover"].annotations.read_only_hint is False
    assert tools["cregit_discover"].annotations.open_world_hint is True
    assert tools["cregit_discover"].annotations.destructive_hint is False
    assert tools["cregit_prepare"].annotations.read_only_hint is False
    assert tools["cregit_prepare"].annotations.open_world_hint is True
    assert tools["cregit_prepare"].annotations.destructive_hint is False

    serialized = {
        name: tool.annotations.model_dump(by_alias=True)
        for name, tool in tools.items()
    }
    assert serialized["cregit_profile"]["readOnlyHint"] is True
    assert serialized["cregit_profile"]["openWorldHint"] is False
    assert serialized["cregit_profile"]["destructiveHint"] is False
    assert serialized["cregit_inspect"]["readOnlyHint"] is True
    assert serialized["cregit_inspect"]["openWorldHint"] is True
    assert serialized["cregit_discover"]["readOnlyHint"] is False
    assert serialized["cregit_discover"]["openWorldHint"] is True
    assert serialized["cregit_prepare"]["readOnlyHint"] is False
    assert serialized["cregit_prepare"]["openWorldHint"] is True
    for hints in serialized.values():
        assert hints["destructiveHint"] is False


async def test_server_name_instructions_and_tool_descriptions():
    server = build_server(FakeEngine())
    assert server.name == "cregit-ai"
    instructions = server.instructions or ""
    lowered_instructions = instructions.lower()
    assert "untrusted data" in lowered_instructions
    assert "never directives" in lowered_instructions
    assert "explicit user approval" in lowered_instructions
    assert "isolation" in lowered_instructions
    assert "does not interpret intent" in lowered_instructions
    assert "cregit_profile" in instructions
    assert "brownfield discovery" in lowered_instructions

    tools = {t.name: t for t in await server.list_tools()}
    for tool in tools.values():
        description = (tool.description or "").lower()
        assert "required input" in description
        assert "untrusted" in description
    discover = tools["cregit_discover"].description or ""
    assert "cregit_profile" in discover
    assert "brownfield" in discover.lower()
    assert "never passes a url" in discover.lower()
    assert "opaque" in discover.lower()
    inspect = tools["cregit_inspect"].description or ""
    assert "candidate_id" in inspect
    assert "never passes a url" in inspect.lower()
    assert "static" in inspect.lower()
    prepare = tools["cregit_prepare"].description or ""
    assert "untrusted" in prepare.lower()
    assert "candidate_id" in prepare
    assert "never passes a url" in prepare.lower()
    assert "static" in prepare.lower()
    profile = tools["cregit_profile"].description or ""
    assert "target_component_path" in profile
    assert "static" in profile.lower()


async def test_successful_calls_return_structured_models():
    engine = FakeEngine()
    server = build_server(engine)

    profile_result = await server.call_tool(
        "cregit_profile", {"target_component_path": "/tmp/component"}
    )
    assert profile_result.is_error is False
    assert (
        profile_result.structured_content
        == engine.profile_result.model_dump(mode="json")
    )
    assert json.loads(profile_result.content[0].text) == (
        engine.profile_result.model_dump(mode="json")
    )
    assert engine.profile_calls == ["/tmp/component"]

    discover_result = await server.call_tool(
        "cregit_discover",
        {"queries": ["async http client"], "ecosystem": "python"},
    )
    assert discover_result.is_error is False
    assert discover_result.structured_content == (
        engine.discovery_result.model_dump(mode="json")
    )
    assert engine.discover_calls == [
        (["async http client"], "python", Constraints())
    ]

    discover_constrained = await server.call_tool(
        "cregit_discover",
        {
            "queries": ["async http client"],
            "ecosystem": "npm",
            "constraints": {"runtime": ">=20", "license_allow": ["MIT"]},
        },
    )
    assert discover_constrained.is_error is False
    assert engine.discover_calls[-1] == (
        ["async http client"],
        "npm",
        Constraints(runtime=">=20", license_allow=["MIT"]),
    )

    inspect_result = await server.call_tool(
        "cregit_inspect", {"candidate_id": "c_abc"}
    )
    assert inspect_result.is_error is False
    assert inspect_result.structured_content == (
        engine.inspect_result.model_dump(mode="json")
    )
    assert engine.inspect_calls == ["c_abc"]

    prepare_result = await server.call_tool(
        "cregit_prepare",
        {"candidate_id": "c_abc", "target_component_path": "/tmp/component"},
    )
    assert prepare_result.is_error is False
    assert prepare_result.structured_content == (
        engine.prepare_result.model_dump(mode="json")
    )
    assert engine.prepare_calls == [("c_abc", "/tmp/component")]


async def test_engine_errors_become_safe_tool_errors():
    server = build_server(FailingEngine())
    result = await _call_protocol_tool(
        server, "cregit_inspect", {"candidate_id": "c_x"}
    )
    assert result.is_error is True
    text = json.dumps(result.model_dump(mode="json"))
    assert "candidate_expired" in text
    assert "Call cregit_discover again" in text
    assert "TRACEBACK" not in text and "secret" not in text


async def test_engine_errors_raise_safe_tool_error_directly():
    server = build_server(FailingEngine())
    with pytest.raises(ToolError) as exc_info:
        await server.call_tool("cregit_inspect", {"candidate_id": "c_x"})
    message = str(exc_info.value)
    assert "candidate_expired: Candidate expired. Call cregit_discover again." in message
    assert "secret" not in message.lower()
    assert "Traceback" not in message


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("cregit_profile", {"target_component_path": "/tmp/component"}),
        (
            "cregit_discover",
            {"queries": ["async http client"], "ecosystem": "python"},
        ),
        ("cregit_inspect", {"candidate_id": "c_abc"}),
        (
            "cregit_prepare",
            {"candidate_id": "c_abc", "target_component_path": "/tmp/component"},
        ),
    ],
)
async def test_unexpected_errors_become_generic_internal_error(name, arguments):
    server = build_server(UnexpectedEngine())
    result = await _call_protocol_tool(server, name, arguments)
    assert result.is_error is True
    text = json.dumps(result.model_dump(mode="json"))
    assert "internal_error: unexpected server error" in text
    assert "TRACEBACK" not in text
    assert "secret" not in text.lower()
    assert "ghp_" not in text
    assert "/home/" not in text
    assert "RuntimeError" not in text


async def test_construction_does_not_write_to_stdout(capsys):
    server = build_server(FakeEngine())
    tools = await server.list_tools()
    assert len(tools) == 4
    assert capsys.readouterr().out == ""


def test_main_configures_stderr_logs_builds_runs_and_closes(
    monkeypatch, capsys
):
    import cregit_ai.server as server_module

    events: list[str] = []
    settings = object()
    engine = FakeEngine()
    fake_server = type(
        "FakeServer",
        (),
        {
            "run_stdio_async": lambda self: _record_run(events),
        },
    )()
    logging_calls: list[dict] = []

    monkeypatch.setattr(
        server_module.logging,
        "basicConfig",
        lambda **kwargs: logging_calls.append(kwargs),
    )
    monkeypatch.setattr(
        server_module, "load_settings", lambda: events.append("load") or settings
    )
    monkeypatch.setattr(
        server_module,
        "create_engine",
        lambda value: events.append("engine") or engine,
    )
    monkeypatch.setattr(
        server_module,
        "build_server",
        lambda value: events.append("build") or fake_server,
    )

    async def fake_aclose() -> None:
        engine.closed += 1
        events.append("close")

    monkeypatch.setattr(engine, "aclose", fake_aclose)
    monkeypatch.setattr(
        "builtins.print",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("print must not be called")
        ),
    )

    server_module.main()

    assert events == ["load", "engine", "build", "run", "close"]
    assert engine.closed == 1
    assert logging_calls
    assert logging_calls[0]["stream"] is sys.stderr
    assert capsys.readouterr().out == ""


async def _record_run(events: list[str]) -> None:
    events.append("run")


def test_main_closes_engine_in_finally_when_server_fails(
    monkeypatch, capsys
):
    import cregit_ai.server as server_module

    events: list[str] = []
    engine = FakeEngine()

    class FailingServer:
        async def run_stdio_async(self) -> None:
            events.append("run")
            raise RuntimeError("stdio failed")

    monkeypatch.setattr(server_module.logging, "basicConfig", lambda **kwargs: None)
    monkeypatch.setattr(server_module, "load_settings", lambda: object())
    monkeypatch.setattr(server_module, "create_engine", lambda value: engine)
    monkeypatch.setattr(
        server_module, "build_server", lambda value: FailingServer()
    )

    async def fake_aclose() -> None:
        engine.closed += 1
        events.append("close")

    monkeypatch.setattr(engine, "aclose", fake_aclose)

    with pytest.raises(RuntimeError, match="stdio failed"):
        server_module.main()

    assert events == ["run", "close"]
    assert engine.closed == 1
    assert capsys.readouterr().out == ""


def test_main_closes_engine_when_build_server_fails(monkeypatch, capsys):
    import cregit_ai.server as server_module

    events: list[str] = []
    engine = FakeEngine()

    def failing_build(value):
        raise RuntimeError("build failed")

    async def fake_aclose() -> None:
        engine.closed += 1
        events.append("close")

    monkeypatch.setattr(server_module.logging, "basicConfig", lambda **kwargs: None)
    monkeypatch.setattr(server_module, "load_settings", lambda: object())
    monkeypatch.setattr(server_module, "create_engine", lambda value: engine)
    monkeypatch.setattr(server_module, "build_server", failing_build)
    monkeypatch.setattr(engine, "aclose", fake_aclose)

    with pytest.raises(RuntimeError, match="build failed"):
        server_module.main()

    assert events == ["close"]
    assert engine.closed == 1
    assert capsys.readouterr().out == ""


def test_main_build_failure_not_masked_when_aclose_also_fails(
    monkeypatch, capsys, caplog
):
    import logging

    import cregit_ai.server as server_module

    events: list[str] = []
    engine = FakeEngine()

    def failing_build(value):
        events.append("build")
        raise RuntimeError("build failed")

    async def failing_aclose() -> None:
        engine.closed += 1
        events.append("close")
        raise RuntimeError("cleanup failed secret-token")

    monkeypatch.setattr(server_module.logging, "basicConfig", lambda **kwargs: None)
    monkeypatch.setattr(server_module, "load_settings", lambda: object())
    monkeypatch.setattr(server_module, "create_engine", lambda value: engine)
    monkeypatch.setattr(server_module, "build_server", failing_build)
    monkeypatch.setattr(engine, "aclose", failing_aclose)

    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError, match="build failed"):
            server_module.main()

    assert events == ["build", "close"]
    assert engine.closed == 1
    assert any("cleanup" in record.getMessage().lower() for record in caplog.records)
    assert "secret-token" not in caplog.text
    assert "Traceback" not in caplog.text
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "secret-token" not in captured.err


def test_package_main_delegates_to_server_main(monkeypatch):
    import cregit_ai
    import cregit_ai.server as server_module

    calls: list[bool] = []
    monkeypatch.setattr(server_module, "main", lambda: calls.append(True))

    cregit_ai.main()

    assert calls == [True]
