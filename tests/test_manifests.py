import builtins
from pathlib import Path

from cregit_ai.manifests import (
    is_manifest_path,
    parse_manifest,
    parse_package_json,
    parse_pyproject,
    parse_requirements,
)
from cregit_ai.models import DependencyFact, RuntimeFact, ScriptFact


def test_malformed_manifests_become_warnings():
    bad_toml = parse_pyproject("pyproject.toml", "[project\n")
    assert bad_toml.dependencies == [] and bad_toml.warnings
    assert bad_toml.path == "pyproject.toml"
    assert bad_toml.ecosystem == "python"
    assert "invalid_toml" in bad_toml.warnings

    bad_json = parse_package_json("package.json", "{not json")
    assert bad_json.dependencies == [] and bad_json.warnings
    assert bad_json.path == "package.json"
    assert bad_json.ecosystem == "npm"
    assert "invalid_json" in bad_json.warnings

    non_object = parse_package_json("package.json", "[]")
    assert non_object.dependencies == [] and non_object.warnings
    assert "invalid_json" in non_object.warnings

    deep_json = parse_package_json("package.json", "[" * 5000 + "]" * 5000)
    assert deep_json.dependencies == []
    assert "invalid_json" in deep_json.warnings


def test_poetry_only_is_explicitly_unsupported():
    summary = parse_pyproject(
        "pyproject.toml", '[tool.poetry]\nname = "x"\nversion = "1"\n'
    )
    assert "unsupported_pyproject_layout" in summary.warnings
    assert summary.dependencies == []
    assert summary.name is None and summary.version is None

    tool_only = parse_pyproject("pyproject.toml", "[tool.black]\nline-length = 88\n")
    assert "unsupported_pyproject_layout" in tool_only.warnings

    build_only = parse_pyproject(
        "pyproject.toml",
        '[build-system]\nrequires = ["hatchling"]\nbuild-backend = "hatchling.build"\n',
    )
    assert build_only.build_backend == "hatchling.build"
    assert "unsupported_pyproject_layout" not in build_only.warnings
    assert [(d.name, d.scope) for d in build_only.dependencies] == [
        ("hatchling", "dev")
    ]


def test_pyproject_parses_pep621_fields():
    text = """
[build-system]
requires = ["setuptools>=61", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "demo"
version = "1.2.3"
requires-python = ">=3.10"
dependencies = [
  "requests>=2,<3",
  "click",
]

[project.optional-dependencies]
test = ["pytest>=8"]
docs = ["sphinx"]

[project.scripts]
demo = "demo.cli:main"
"""
    summary = parse_pyproject("pyproject.toml", text)
    assert summary.path == "pyproject.toml"
    assert summary.ecosystem == "python"
    assert summary.name == "demo"
    assert summary.version == "1.2.3"
    assert summary.build_backend == "setuptools.build_meta"
    assert summary.runtimes == [
        RuntimeFact(name="python", spec=">=3.10", source="pyproject.toml")
    ]
    assert summary.scripts == [
        ScriptFact(name="demo", command="demo.cli:main", source="pyproject.toml")
    ]
    assert summary.dependencies == [
        DependencyFact(
            name="requests",
            spec="<3,>=2",
            ecosystem="python",
            scope="runtime",
            source="pyproject.toml",
        ),
        DependencyFact(
            name="click",
            spec=None,
            ecosystem="python",
            scope="runtime",
            source="pyproject.toml",
        ),
        DependencyFact(
            name="pytest",
            spec=">=8",
            ecosystem="python",
            scope="optional",
            source="pyproject.toml",
        ),
        DependencyFact(
            name="sphinx",
            spec=None,
            ecosystem="python",
            scope="optional",
            source="pyproject.toml",
        ),
        DependencyFact(
            name="setuptools",
            spec=">=61",
            ecosystem="python",
            scope="dev",
            source="pyproject.toml",
        ),
        DependencyFact(
            name="wheel",
            spec=None,
            ecosystem="python",
            scope="dev",
            source="pyproject.toml",
        ),
    ]
    assert summary.warnings == []


def test_pyproject_dynamic_version_and_malformed_fields():
    text = """
[project]
name = "x"
dynamic = ["version"]
requires-python = 311
dependencies = ["good>=1", "bad requirement !!!", 5]

[project.optional-dependencies]
broken = "not-a-list"

[project.scripts]
bad = 3
"""
    summary = parse_pyproject("pyproject.toml", text)
    assert summary.name == "x"
    assert summary.version is None
    assert summary.runtimes == []
    assert summary.scripts == []
    assert [(d.name, d.spec, d.scope) for d in summary.dependencies] == [
        ("good", ">=1", "runtime"),
        ("bad requirement !!!", None, "runtime"),
    ]
    assert "invalid_requirement" in summary.warnings
    assert "invalid_manifest_field" in summary.warnings
    assert "unsupported_pyproject_layout" in summary.warnings


def test_pyproject_hybrid_poetry_dependency_groups_warn_with_project():
    snippets = [
        '[tool.poetry.dependencies]\nhttpx = "^0.27"\npython = "^3.11"\n',
        '[tool.poetry.dev-dependencies]\npytest = "^8"\n',
        '[tool.poetry.group.dev.dependencies]\npytest = "^8"\n',
    ]
    for extra in snippets:
        summary = parse_pyproject(
            "pyproject.toml",
            '[project]\nname = "demo"\nversion = "1.0.0"\n\n' + extra,
        )
        assert summary.name == "demo"
        assert summary.dependencies == []
        assert "unsupported_pyproject_layout" in summary.warnings, extra

    metadata_only = parse_pyproject(
        "pyproject.toml",
        '[project]\nname = "demo"\n\n[tool.poetry]\nname = "demo"\n',
    )
    assert "unsupported_pyproject_layout" not in metadata_only.warnings


def test_pyproject_dynamic_parsed_fields_warn():
    for field in (
        "name",
        "version",
        "dependencies",
        "optional-dependencies",
        "scripts",
        "requires-python",
    ):
        summary = parse_pyproject(
            "pyproject.toml",
            f'[project]\nname = "x"\ndynamic = ["{field}"]\n',
        )
        assert "unsupported_pyproject_layout" in summary.warnings, field

    unrelated = parse_pyproject(
        "pyproject.toml",
        '[project]\nname = "x"\ndynamic = ["description", "readme"]\n',
    )
    assert "unsupported_pyproject_layout" not in unrelated.warnings


def test_pyproject_remote_dependency_is_recorded_with_warning():
    summary = parse_pyproject(
        "pyproject.toml",
        '[project]\nname = "x"\ndependencies = ["pkg @ https://example.com/pkg.whl"]\n',
    )
    assert summary.dependencies == [
        DependencyFact(
            name="pkg",
            spec="https://example.com/pkg.whl",
            ecosystem="python",
            scope="runtime",
            source="pyproject.toml",
        )
    ]
    assert summary.warnings == ["remote_dependency"]


def test_requirements_ignore_comments_and_parse_specifiers():
    text = (
        "\ufeff# top comment\n"
        "\n"
        "requests>=2.0,<3  # inline comment\n"
        "flask\n"
        'pkg[extra]==1.0; python_version >= "3.10"\n'
        "continued>=1, \\\n"
        "    <2\n"
    )
    summary = parse_requirements("requirements.txt", text)
    assert summary.path == "requirements.txt"
    assert summary.ecosystem == "python"
    assert summary.name is None and summary.version is None
    assert summary.dependencies == [
        DependencyFact(
            name="requests",
            spec="<3,>=2.0",
            ecosystem="python",
            scope="unknown",
            source="requirements.txt",
        ),
        DependencyFact(
            name="flask",
            spec=None,
            ecosystem="python",
            scope="unknown",
            source="requirements.txt",
        ),
        DependencyFact(
            name="pkg",
            spec='==1.0; python_version >= "3.10"',
            ecosystem="python",
            scope="unknown",
            source="requirements.txt",
        ),
        DependencyFact(
            name="continued",
            spec="<2,>=1",
            ecosystem="python",
            scope="unknown",
            source="requirements.txt",
        ),
    ]
    assert summary.warnings == []


def test_requirements_url_entries_are_recorded_with_warnings():
    summary = parse_requirements(
        "requirements.txt", "foo @ https://example.com/foo.whl\n"
    )
    assert [(d.name, d.spec, d.scope) for d in summary.dependencies] == [
        ("foo", "https://example.com/foo.whl", "unknown")
    ]
    assert summary.warnings == ["remote_dependency"]


def test_requirements_directives_and_invalid_lines_become_facts_and_warnings():
    text = (
        "-r requirements-dev.txt\n"
        "--index-url https://pypi.org/simple\n"
        "-e .\n"
        "-e git+https://example.com/repo.git#egg=demo\n"
        "https://example.com/pkg-1.0-py3-none-any.whl\n"
        "./localpkg\n"
        "not a valid requirement !!!\n"
    )
    summary = parse_requirements("requirements-dev.txt", text)
    assert [(d.name, d.spec) for d in summary.dependencies] == [
        ("-r", "requirements-dev.txt"),
        ("--index-url", "https://pypi.org/simple"),
        ("-e", "."),
        ("-e", "git+https://example.com/repo.git#egg=demo"),
        ("https://example.com/pkg-1.0-py3-none-any.whl", None),
        ("./localpkg", None),
        ("not a valid requirement !!!", None),
    ]
    assert all(
        d.ecosystem == "python"
        and d.scope == "unknown"
        and d.source == "requirements-dev.txt"
        for d in summary.dependencies
    )
    assert set(summary.warnings) == {
        "unsupported_requirement_directive",
        "remote_dependency",
        "invalid_requirement",
    }
    assert summary.warnings == [
        "unsupported_requirement_directive",
        "remote_dependency",
        "invalid_requirement",
    ]

    local_editable = parse_requirements("requirements.txt", "-e .\n")
    assert local_editable.warnings == ["unsupported_requirement_directive"]


def test_requirements_split_hashed_options_and_continuations():
    text = (
        "requests==2.0 --hash=sha256:aaaa\n"
        "flask==3.0 \\\n"
        "    --hash=sha256:bbbb \\\n"
        "    --hash=sha256:cccc\n"
        "werkzeug==3.0 --hash sha256:dddd\n"
    )
    summary = parse_requirements("requirements.txt", text)
    assert [(d.name, d.spec) for d in summary.dependencies] == [
        ("requests", "==2.0"),
        ("--hash", "sha256:aaaa"),
        ("flask", "==3.0"),
        ("--hash", "sha256:bbbb"),
        ("--hash", "sha256:cccc"),
        ("werkzeug", "==3.0"),
        ("--hash", "sha256:dddd"),
    ]
    assert all(
        d.ecosystem == "python"
        and d.scope == "unknown"
        and d.source == "requirements.txt"
        for d in summary.dependencies
    )
    assert summary.warnings == ["unsupported_requirement_directive"]


def test_package_json_parses_all_dependency_groups_scripts_and_engines():
    text = """{
      "name": "app",
      "version": "2.0.0",
      "dependencies": {
        "react": "^19",
        "@scope/pkg": "~1.2.3",
        "remote": "github:owner/repo"
      },
      "devDependencies": {"vitest": "^1"},
      "optionalDependencies": {"fsevents": "^2"},
      "peerDependencies": {"react": ">=18"},
      "scripts": {"test": "vitest run", "build": "tsc"},
      "engines": {"node": ">=20", "npm": ">=10"}
    }"""
    summary = parse_package_json("package.json", text)
    assert summary.path == "package.json"
    assert summary.ecosystem == "npm"
    assert summary.name == "app"
    assert summary.version == "2.0.0"
    assert summary.runtimes == [
        RuntimeFact(name="node", spec=">=20", source="package.json")
    ]
    assert summary.scripts == [
        ScriptFact(name="build", command="tsc", source="package.json"),
        ScriptFact(name="test", command="vitest run", source="package.json"),
    ]
    assert summary.dependencies == [
        DependencyFact(
            name="@scope/pkg",
            spec="~1.2.3",
            ecosystem="npm",
            scope="runtime",
            source="package.json",
        ),
        DependencyFact(
            name="react",
            spec="^19",
            ecosystem="npm",
            scope="runtime",
            source="package.json",
        ),
        DependencyFact(
            name="remote",
            spec="github:owner/repo",
            ecosystem="npm",
            scope="runtime",
            source="package.json",
        ),
        DependencyFact(
            name="vitest",
            spec="^1",
            ecosystem="npm",
            scope="dev",
            source="package.json",
        ),
        DependencyFact(
            name="fsevents",
            spec="^2",
            ecosystem="npm",
            scope="optional",
            source="package.json",
        ),
        DependencyFact(
            name="react",
            spec=">=18",
            ecosystem="npm",
            scope="peer",
            source="package.json",
        ),
    ]
    assert summary.warnings == ["remote_dependency", "unsupported_engine"]


def test_package_json_malformed_fields_are_warned_and_preserved():
    text = """{
      "dependencies": {"ok": "1.0", "bad": 3},
      "devDependencies": [],
      "scripts": {"x": 1},
      "engines": {"node": 18}
    }"""
    summary = parse_package_json("package.json", text)
    assert [(d.name, d.spec, d.scope) for d in summary.dependencies] == [
        ("bad", None, "runtime"),
        ("ok", "1.0", "runtime"),
    ]
    assert summary.scripts == []
    assert summary.runtimes == []
    assert summary.warnings == ["invalid_manifest_field"]


def test_parse_manifest_dispatches_known_manifest_basenames():
    assert parse_manifest("README.md", "text") is None
    assert parse_manifest("setup.py", "text") is None

    pyproject = parse_manifest("pkg/pyproject.toml", '[project]\nname = "x"\n')
    assert pyproject is not None
    assert pyproject.path == "pkg/pyproject.toml"
    assert pyproject.ecosystem == "python"

    package = parse_manifest("web/package.json", '{"name": "web"}')
    assert package is not None
    assert package.path == "web/package.json"
    assert package.ecosystem == "npm"

    requirements = parse_manifest("sub/requirements-dev.txt", "pytest>=8\n")
    assert requirements is not None
    assert requirements.path == "sub/requirements-dev.txt"
    assert requirements.ecosystem == "python"
    assert requirements.dependencies[0].source == "sub/requirements-dev.txt"


def test_is_manifest_path_matches_expected_names():
    assert is_manifest_path("pyproject.toml")
    assert is_manifest_path("pkg/pyproject.toml")
    assert is_manifest_path("package.json")
    assert is_manifest_path("requirements.txt")
    assert is_manifest_path("requirements-dev.txt")
    assert is_manifest_path("Requirements.TXT")
    assert not is_manifest_path("myrequirements.txt")
    assert not is_manifest_path("requirements.txt.bak")
    assert not is_manifest_path("README.md")


def test_package_json_accepts_bom_in_text():
    summary = parse_package_json("package.json", '\ufeff{"name": "bom"}')
    assert summary.name == "bom"
    assert summary.warnings == []


def test_parsers_never_touch_disk(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("manifest parsers must not access the filesystem")

    monkeypatch.setattr(builtins, "open", fail)
    monkeypatch.setattr(Path, "open", fail)
    monkeypatch.setattr(Path, "read_text", fail)
    monkeypatch.setattr(Path, "read_bytes", fail)

    assert parse_pyproject("pyproject.toml", '[project]\nname = "x"\n').name == "x"
    assert parse_package_json("package.json", '{"name": "x"}').name == "x"
    assert parse_requirements("requirements.txt", "flask\n").dependencies[0].name == "flask"
