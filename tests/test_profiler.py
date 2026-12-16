import pytest

from cregit_ai.profiler import InvalidWorkspaceRoot, profile_workspace


def test_profile_skips_vendor_and_symlinks(tmp_path):
    (tmp_path / "package.json").write_text(
        '{"name":"app","dependencies":{"react":"^19"}}'
    )
    (tmp_path / "node_modules" / "x").mkdir(parents=True)
    (tmp_path / "node_modules" / "x" / "package.json").write_text("{}")
    outside = tmp_path.parent / "outside.json"
    outside.write_text("{}")
    (tmp_path / "linked").symlink_to(tmp_path.parent)
    profile = profile_workspace(tmp_path)
    assert [m.path for m in profile.manifests] == ["package.json"]
    assert profile.root == tmp_path
    assert "symlinks_skipped" in profile.warnings


def test_profile_walks_sorted_and_records_paths_and_top_level_dirs(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "node_modules").mkdir()
    (tmp_path / ".git").mkdir()
    (tmp_path / "z.txt").write_text("z")
    (tmp_path / "package.json").write_text('{"name":"app"}')
    (tmp_path / "src" / "pyproject.toml").write_text('[project]\nname = "lib"\n')
    (tmp_path / "tests" / "requirements-dev.txt").write_text("pytest>=8\n")
    outside = tmp_path.parent / "linked-dir"
    outside.mkdir()
    (tmp_path / "linked").symlink_to(outside)

    profile = profile_workspace(tmp_path)
    assert [m.path for m in profile.manifests] == [
        "package.json",
        "src/pyproject.toml",
        "tests/requirements-dev.txt",
    ]
    assert profile.top_level_dirs == ["src", "tests"]


@pytest.mark.parametrize(
    "dirname",
    [
        ".git",
        "node_modules",
        ".venv",
        "venv",
        "env",
        ".tox",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".cache",
        "dist",
        "build",
        "vendor",
        "target",
        ".next",
        "coverage",
    ],
)
def test_profile_skips_standard_directories(tmp_path, dirname):
    (tmp_path / "package.json").write_text('{"name":"app"}')
    (tmp_path / dirname).mkdir()
    (tmp_path / dirname / "package.json").write_text('{"name":"hidden"}')
    profile = profile_workspace(tmp_path)
    assert [m.path for m in profile.manifests] == ["package.json"]


def test_profile_caps_visited_files(tmp_path):
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "b.txt").write_text("b")
    (tmp_path / "package.json").write_text('{"name":"app"}')

    capped = profile_workspace(tmp_path, max_files=2)
    assert capped.manifests == []
    assert "file_limit_reached" in capped.warnings

    full = profile_workspace(tmp_path, max_files=3)
    assert [m.path for m in full.manifests] == ["package.json"]
    assert "file_limit_reached" not in full.warnings

    zero = profile_workspace(tmp_path, max_files=0)
    assert zero.manifests == []
    assert "file_limit_reached" in zero.warnings


def test_profile_enforces_manifest_size_cap(tmp_path):
    text = '{"name":"app"}'
    (tmp_path / "package.json").write_text(text)

    exact = profile_workspace(tmp_path, max_manifest_bytes=len(text.encode()))
    assert [(m.path, m.name) for m in exact.manifests] == [("package.json", "app")]
    assert exact.warnings == []

    too_small = profile_workspace(
        tmp_path, max_manifest_bytes=len(text.encode()) - 1
    )
    assert too_small.manifests == []
    assert "oversized_manifest" in too_small.warnings


def test_profile_default_manifest_size_cap(tmp_path):
    (tmp_path / "package.json").write_bytes(b"x" * 262145)
    profile = profile_workspace(tmp_path)
    assert profile.manifests == []
    assert "oversized_manifest" in profile.warnings


def test_profile_skips_non_utf8_and_binary_manifests_and_accepts_bom(tmp_path):
    (tmp_path / "latin1").mkdir()
    (tmp_path / "latin1" / "package.json").write_bytes(b'{"name": "caf\xe9"}')
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "requirements.txt").write_bytes(b"requests>=2\x00\x01")
    (tmp_path / "bom").mkdir()
    (tmp_path / "bom" / "package.json").write_bytes(b'\xef\xbb\xbf{"name": "bom"}')

    profile = profile_workspace(tmp_path)
    assert [m.path for m in profile.manifests] == ["bom/package.json"]
    assert profile.manifests[0].name == "bom"
    assert "non_utf8_manifest" in profile.warnings
    assert "binary_manifest" in profile.warnings


def test_profile_keeps_malformed_manifest_summaries_and_warnings(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project\n")
    (tmp_path / "package.json").write_text("{bad json")
    profile = profile_workspace(tmp_path)
    assert [m.path for m in profile.manifests] == ["package.json", "pyproject.toml"]
    assert all(m.warnings for m in profile.manifests)
    assert "invalid_json" in profile.warnings
    assert "invalid_toml" in profile.warnings


def test_profile_merges_requirements_and_manifest_facts(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "app"\nrequires-python = ">=3.11"\n'
        'dependencies = ["requests>=2"]\n'
    )
    (tmp_path / "requirements-dev.txt").write_text("pytest>=8\n")
    profile = profile_workspace(tmp_path)
    assert [m.path for m in profile.manifests] == [
        "pyproject.toml",
        "requirements-dev.txt",
    ]
    deps = [
        (m.path, d.name, d.scope, d.source)
        for m in profile.manifests
        for d in m.dependencies
    ]
    assert deps == [
        ("pyproject.toml", "requests", "runtime", "pyproject.toml"),
        ("requirements-dev.txt", "pytest", "unknown", "requirements-dev.txt"),
    ]
    assert profile.manifests[0].runtimes[0].name == "python"


def test_profile_requires_existing_directory(tmp_path):
    with pytest.raises(InvalidWorkspaceRoot, match="existing directory"):
        profile_workspace(tmp_path / "missing")

    file_path = tmp_path / "file.txt"
    file_path.write_text("x")
    with pytest.raises(InvalidWorkspaceRoot, match="existing directory"):
        profile_workspace(file_path)


def test_profile_does_not_modify_workspace(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "package.json").write_text('{"name":"app"}')
    (tmp_path / "src" / "requirements.txt").write_text("flask\n")

    def snapshot():
        entries = []
        for path in sorted(tmp_path.rglob("*")):
            if path.is_file():
                entries.append((path.relative_to(tmp_path).as_posix(), path.read_bytes()))
            else:
                entries.append((path.relative_to(tmp_path).as_posix(), None))
        return entries

    before = snapshot()
    profile_workspace(tmp_path)
    assert snapshot() == before
