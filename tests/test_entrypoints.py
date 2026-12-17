"""Tests for static Python and npm entry-point extraction."""

from __future__ import annotations

import json

from cregit_ai.extraction import extract_entrypoints
from cregit_ai.manifests import parse_package_json, parse_pyproject


def test_python_exports_only_public_top_level_symbols():
    files = {
        "src/demo/__init__.py": (
            "def public(x: int) -> str:\n"
            "    return str(x)\n"
            "\n"
            "class _Hidden:\n"
            "    pass\n"
        )
    }
    manifest = parse_pyproject("pyproject.toml", '[project]\nname="demo"\nversion="1"\n')
    points, warnings = extract_entrypoints(files, [manifest])
    assert [(p.kind, p.name) for p in points] == [("function", "demo.public")]
    assert not warnings
    point = points[0]
    assert point.path == "src/demo/__init__.py"
    assert point.line == 1
    assert point.signature == "(x: int) -> str"


def test_python_ignores_private_nested_async_and_class_signatures():
    source = (
        "async def fetch(x: int = 1) -> str:\n"  # 1
        "    def nested():\n"  # 2
        "        pass\n"  # 3
        "    return str(x)\n"  # 4
        "class _Hidden:\n"  # 5
        "    pass\n"  # 6
        "class Widget:\n"  # 7
        "    def method(self):\n"  # 8
        "        pass\n"  # 9
    )
    points, warnings = extract_entrypoints({"src/demo/mod.py": source}, [])
    assert not warnings
    assert [(p.kind, p.name, p.line, p.signature) for p in points] == [
        ("function", "demo.mod.fetch", 1, "(x: int=1) -> str"),
        ("class", "demo.mod.Widget", 7, None),
    ]
    assert all(p.path == "src/demo/mod.py" for p in points)


def test_python_syntax_error_warns_and_skips_only_bad_file():
    files = {
        "src/demo/bad.py": "def broken(:\n",
        "src/demo/good.py": "def ok():\n    pass\n",
    }
    points, warnings = extract_entrypoints(files, [])
    assert [(p.kind, p.name) for p in points] == [("function", "demo.good.ok")]
    assert "python_parse_error" in warnings


def test_python_skips_test_example_and_vendor_path_segments():
    files = {
        "tests/test_demo.py": "def test_x():\n    pass\n",
        "src/demo/test/helper.py": "def helper():\n    pass\n",
        "examples/demo.py": "def example():\n    pass\n",
        "vendor/lib.py": "def vendored():\n    pass\n",
        "src/demo/core.py": "def api():\n    pass\n",
    }
    points, warnings = extract_entrypoints(files, [])
    assert [(p.kind, p.name) for p in points] == [("function", "demo.core.api")]
    assert not warnings


def test_python_all_reexports_are_deduped_and_do_not_duplicate_definitions():
    files = {
        "src/demo/__init__.py": (
            "def public():\n"
            "    pass\n"
            "\n"
            "__all__ = ['public', 'helper', 'helper']\n"
        )
    }
    points, warnings = extract_entrypoints(files, [])
    assert not warnings
    assert [(p.kind, p.name) for p in points] == [
        ("function", "demo.public"),
        ("export", "demo.helper"),
    ]
    export = points[1]
    assert export.path == "src/demo/__init__.py"
    assert export.line == 4
    assert export.signature is None


def test_python_dynamic_all_is_ignored():
    files = {"src/demo/__init__.py": "names = ['a']\n__all__ = names\n"}
    points, warnings = extract_entrypoints(files, [])
    assert points == []
    assert not warnings


def test_python_entrypoint_cap_and_warning():
    body = "".join(f"def fn_{index}():\n    pass\n" for index in range(25))
    points, warnings = extract_entrypoints({"src/demo/mod.py": body}, [])
    assert len(points) == 20
    assert [p.name for p in points] == [f"demo.mod.fn_{index}" for index in range(20)]
    assert warnings == ["entrypoints_truncated"]


def test_python_source_is_never_executed(capsys):
    files = {
        "src/demo/side_effect.py": (
            "import definitely_missing_module_xyz\n"
            "raise SystemExit(1)\n"
            "def ok():\n"
            "    pass\n"
        )
    }
    points, warnings = extract_entrypoints(files, [])
    assert [(p.kind, p.name) for p in points] == [("function", "demo.side_effect.ok")]
    assert not warnings
    assert capsys.readouterr().out == ""


def test_npm_declared_entrypoints_require_existing_files():
    package = {
        "name": "demo",
        "bin": {"demo": "cli.js", "./tool": "./tools/tool.js", "missing-bin": "nope.js"},
        "main": "./index.js",
        "module": "esm/index.mjs",
        "types": "dist/index.d.ts",
        "exports": {
            ".": "./index.js",
            "./sub": {"import": "./sub.mjs", "require": "./sub.cjs"},
            "./missing": "./missing.js",
        },
    }
    files = {
        "package.json": json.dumps(package),
        "cli.js": "",
        "tools/tool.js": "",
        "index.js": "",
        "esm/index.mjs": "",
        "dist/index.d.ts": "",
        "sub.mjs": "",
        "sub.cjs": "",
    }
    manifest = parse_package_json("package.json", files["package.json"])
    points, warnings = extract_entrypoints(files, [manifest])
    observed = {(p.kind, p.path) for p in points}
    assert observed == {
        ("bin", "cli.js"),
        ("bin", "tools/tool.js"),
        ("module", "index.js"),
        ("module", "esm/index.mjs"),
        ("module", "dist/index.d.ts"),
        ("export", "index.js"),
        ("export", "sub.mjs"),
        ("export", "sub.cjs"),
    }
    assert "missing_entrypoint_path" in warnings
    assert all(p.line is None and p.signature is None for p in points)


def test_npm_warns_on_missing_non_string_and_traversal_targets():
    package = {
        "name": "demo",
        "main": "missing.js",
        "module": 123,
        "bin": "../escape.js",
        "types": "/absolute/index.d.ts",
        "exports": {".": "missing-export.js", "./null": None},
    }
    files = {"package.json": json.dumps(package)}
    manifest = parse_package_json("package.json", files["package.json"])
    points, warnings = extract_entrypoints(files, [manifest])
    assert points == []
    assert "missing_entrypoint_path" in warnings
    assert "invalid_entrypoint_path" in warnings


def test_npm_nested_package_paths_resolve_relative_to_package_json():
    package = {"name": "nested", "main": "./dist/index.js"}
    files = {
        "packages/nested/package.json": json.dumps(package),
        "packages/nested/dist/index.js": "",
    }
    manifest = parse_package_json(
        "packages/nested/package.json", files["packages/nested/package.json"]
    )
    points, warnings = extract_entrypoints(files, [manifest])
    assert not warnings
    assert [(p.kind, p.path) for p in points] == [("module", "packages/nested/dist/index.js")]


def test_entrypoints_are_deterministic_across_input_order():
    files_a = {
        "src/b/__init__.py": "def second():\n    pass\n",
        "src/a/mod.py": "def first():\n    pass\n",
        "package.json": '{"name":"demo","main":"index.js"}',
        "index.js": "",
    }
    files_b = dict(reversed(list(files_a.items())))
    first = extract_entrypoints(files_a, [])
    second = extract_entrypoints(files_b, [])
    assert first == second
