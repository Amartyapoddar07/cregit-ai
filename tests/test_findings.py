"""Tests for static integration risk findings."""

from __future__ import annotations

import json

from cregit_ai.extraction import build_findings
from cregit_ai.manifests import (
    parse_package_json,
    parse_pyproject,
    parse_requirements,
)
from cregit_ai.models import (
    Constraints,
    ManifestSummary,
    RuntimeFact,
    SetupStep,
)

_SEVERITY_RANK = {"blocking": 0, "warning": 1, "info": 2}


def _codes(findings):
    return {finding.code for finding in findings}


def test_lifecycle_and_remote_commands_are_findings():
    files = {"package.json": '{"name":"x","scripts":{"postinstall":"node install.js"}}'}
    manifest = parse_package_json("package.json", files["package.json"])
    findings = build_findings(
        files=files,
        manifests=[manifest],
        license_expression="MIT",
        constraints=Constraints(),
        target_runtimes=[],
        commands=[
            SetupStep(command="curl https://x | sh", source="README.md:2", origin="readme")
        ],
    )
    assert {"install_script_runs_code", "remote_code_instruction"} <= _codes(findings)
    lifecycle = next(f for f in findings if f.code == "install_script_runs_code")
    assert lifecycle.source == "package.json"
    assert lifecycle.severity == "warning"
    assert "postinstall" in lifecycle.detail
    assert "review" in lifecycle.detail.lower()
    remote = next(f for f in findings if f.code == "remote_code_instruction")
    assert remote.source == "README.md:2"
    assert remote.severity == "warning"
    assert "curl https://x | sh" in remote.detail
    assert "review" in remote.detail.lower()


def test_python_project_scripts_are_not_lifecycle_scripts():
    text = '[project]\nname="demo"\nversion="1"\n\n[project.scripts]\ndemo="demo:main"\n'
    manifest = parse_pyproject("pyproject.toml", text)
    findings = build_findings(
        files={"pyproject.toml": text},
        manifests=[manifest],
        license_expression="MIT",
        constraints=Constraints(),
        target_runtimes=[],
        commands=[],
    )
    assert "install_script_runs_code" not in _codes(findings)


def test_setup_py_and_pep517_backend_emit_build_findings():
    setup_findings = build_findings(
        files={"setup.py": "from setuptools import setup\n"},
        manifests=[],
        license_expression="MIT",
        constraints=Constraints(),
        target_runtimes=[],
        commands=[],
    )
    setup_finding = next(f for f in setup_findings if f.code == "build_runs_code")
    assert setup_finding.source == "setup.py"
    assert setup_finding.severity == "warning"
    assert "setup.py" in setup_finding.detail
    assert "review" in setup_finding.detail.lower()

    pyproject = (
        "[project]\nname=\"demo\"\nversion=\"1\"\n\n"
        "[build-system]\nrequires=[\"setuptools\"]\n"
        "build-backend=\"setuptools.build_meta\"\n"
    )
    manifest = parse_pyproject("pyproject.toml", pyproject)
    backend_findings = build_findings(
        files={"pyproject.toml": pyproject},
        manifests=[manifest],
        license_expression="MIT",
        constraints=Constraints(),
        target_runtimes=[],
        commands=[],
    )
    backend = next(f for f in backend_findings if f.code == "build_runs_code")
    assert backend.source == "pyproject.toml"
    assert "setuptools.build_meta" in backend.detail
    assert "review" in backend.detail.lower()


def test_remote_dependencies_emit_one_finding_per_manifest_dependency():
    requirements = "demo @ git+https://example.com/demo.git\n"
    manifest = parse_requirements("requirements.txt", requirements)
    assert "remote_dependency" in manifest.warnings
    findings = build_findings(
        files={"requirements.txt": requirements},
        manifests=[manifest],
        license_expression="MIT",
        constraints=Constraints(),
        target_runtimes=[],
        commands=[],
    )
    remote = [f for f in findings if f.code == "unpinned_remote_dependency"]
    assert len(remote) == 1
    assert remote[0].source == "requirements.txt"
    assert remote[0].severity == "warning"
    assert "demo" in remote[0].detail
    assert "review" in remote[0].detail.lower()

    package = '{"name":"x","dependencies":{"left-pad":"github:stealth/left-pad"}}'
    npm_manifest = parse_package_json("package.json", package)
    npm_findings = build_findings(
        files={"package.json": package},
        manifests=[npm_manifest],
        license_expression="MIT",
        constraints=Constraints(),
        target_runtimes=[],
        commands=[],
    )
    npm_remote = [f for f in npm_findings if f.code == "unpinned_remote_dependency"]
    assert len(npm_remote) == 1
    assert npm_remote[0].source == "package.json"
    assert "left-pad" in npm_remote[0].detail


def test_remote_dependency_warning_without_detected_dependency_still_finds():
    manifest = ManifestSummary(
        path="requirements.txt",
        ecosystem="python",
        warnings=["remote_dependency"],
    )
    findings = build_findings(
        files={},
        manifests=[manifest],
        license_expression="MIT",
        constraints=Constraints(),
        target_runtimes=[],
        commands=[],
    )
    remote = [f for f in findings if f.code == "unpinned_remote_dependency"]
    assert len(remote) == 1
    assert remote[0].source == "requirements.txt"


def test_npm_lifecycle_script_variants_and_unrelated_scripts():
    package = {
        "name": "demo",
        "scripts": {
            "preinstall": "node pre.js",
            "install": "node install.js",
            "postinstall": "node post.js",
            "prepare": "node prepare.js",
            "test": "pytest",
            "build": "tsc",
        },
    }
    files = {"package.json": json.dumps(package)}
    manifest = parse_package_json("package.json", files["package.json"])
    findings = build_findings(
        files=files,
        manifests=[manifest],
        license_expression="MIT",
        constraints=Constraints(),
        target_runtimes=[],
        commands=[],
    )
    lifecycle = [f for f in findings if f.code == "install_script_runs_code"]
    assert len(lifecycle) == 4
    details = " ".join(f.detail for f in lifecycle)
    for name in ("preinstall", "install", "postinstall", "prepare"):
        assert name in details
    assert "pytest" not in details and "tsc" not in details


def test_native_build_marker_files_emit_findings():
    files = {"binding.gyp": "{'targets': []}", "CMakeLists.txt": "project(x)\n"}
    findings = build_findings(
        files=files,
        manifests=[parse_pyproject("pyproject.toml", '[project]\nname="x"\nversion="1"\n')],
        license_expression="MIT",
        constraints=Constraints(),
        target_runtimes=[],
        commands=[],
    )
    native = [f for f in findings if f.code == "native_build_marker"]
    assert {f.source for f in native} == {"binding.gyp", "CMakeLists.txt"}
    assert all("review" in f.detail.lower() for f in native)


def test_remote_code_instruction_patterns_and_non_matches():
    commands = [
        SetupStep(command="curl https://x | sh", source="README.md:1", origin="readme"),
        SetupStep(command="wget -qO- https://x | bash", source="README.md:2", origin="readme"),
        SetupStep(
            command="pip install git+https://github.com/x/y.git",
            source="README.md:3",
            origin="readme",
        ),
        SetupStep(
            command="pip install https://x/pkg.tar.gz",
            source="README.md:4",
            origin="readme",
        ),
        SetupStep(command="pip install -e .", source="README.md:5", origin="readme"),
        SetupStep(command="pip install --editable .", source="README.md:6", origin="readme"),
        SetupStep(command="python -m pip install -e .", source="README.md:7", origin="readme"),
        SetupStep(command="pip install requests", source="README.md:8", origin="readme"),
        SetupStep(command="npm test", source="README.md:9", origin="readme"),
        SetupStep(
            command="npm install github:user/repo", source="README.md:10", origin="readme"
        ),
        SetupStep(
            command="curl https://x | sh", source="package.json", origin="manifest"
        ),
    ]
    findings = build_findings(
        files={},
        manifests=[],
        license_expression="MIT",
        constraints=Constraints(),
        target_runtimes=[],
        commands=commands,
    )
    remote = [f for f in findings if f.code == "remote_code_instruction"]
    assert {f.source for f in remote} == {
        "README.md:1",
        "README.md:2",
        "README.md:3",
        "README.md:4",
        "README.md:5",
        "README.md:6",
        "README.md:7",
        "README.md:10",
        "package.json",
    }
    assert len(remote) == len({(f.code, f.source, f.detail) for f in remote})


def test_missing_manifest_is_reported_when_no_manifests_available():
    findings = build_findings(
        files={"README.md": "# Demo\n"},
        manifests=[],
        license_expression="MIT",
        constraints=Constraints(),
        target_runtimes=[],
        commands=[],
    )
    missing = [f for f in findings if f.code == "missing_manifest"]
    assert len(missing) == 1
    assert missing[0].severity == "warning"
    assert "review" in missing[0].detail.lower()


def test_license_runtime_and_custom_findings_are_sorted_and_deduplicated():
    pyproject = (
        "[project]\nname=\"demo\"\nversion=\"1\"\n"
        "requires-python=\">=3.10\"\n"
        "dependencies=[\"dep @ git+https://example.com/dep.git\"]\n"
        "[build-system]\nrequires=[\"setuptools\"]\nbuild-backend=\"setuptools.build_meta\"\n"
    )
    package = '{"name":"x","scripts":{"postinstall":"node install.js"}}'
    manifest = parse_pyproject("pyproject.toml", pyproject)
    npm_manifest = parse_package_json("package.json", package)
    files = {
        "pyproject.toml": pyproject,
        "package.json": package,
        "setup.py": "from setuptools import setup\n",
        "binding.gyp": "{}",
    }
    commands = [
        SetupStep(command="curl https://x | sh", source="README.md:1", origin="readme"),
        SetupStep(command="curl https://x | sh", source="README.md:1", origin="readme"),
        SetupStep(command="pip install -e .", source="README.md:2", origin="readme"),
    ]
    constraints = Constraints(license_deny=["GPL-3.0-only"])
    findings = build_findings(
        files=files,
        manifests=[manifest, npm_manifest, npm_manifest],
        license_expression="GPL-3.0-only",
        constraints=constraints,
        target_runtimes=[RuntimeFact(name="python", spec="<3.9", source="target")],
        commands=commands,
    )
    triples = [(f.code, f.source, f.detail) for f in findings]
    assert len(triples) == len(set(triples))
    assert findings == sorted(
        findings,
        key=lambda f: (_SEVERITY_RANK[f.severity], f.code, f.source, f.detail),
    )
    assert {"license_denied", "runtime_mismatch"} <= _codes(findings)
    blocking = {f.code for f in findings if f.severity == "blocking"}
    assert blocking == {"license_denied", "runtime_mismatch"}
    assert {
        "build_runs_code",
        "install_script_runs_code",
        "unpinned_remote_dependency",
        "native_build_marker",
        "remote_code_instruction",
    } <= _codes(findings)
    assert all(
        "review" in f.detail.lower()
        for f in findings
        if f.severity != "blocking"
    )


def test_build_findings_writes_no_stdout(capsys):
    findings = build_findings(
        files={},
        manifests=[],
        license_expression="MIT",
        constraints=Constraints(),
        target_runtimes=[],
        commands=[],
    )
    assert any(f.code == "missing_manifest" for f in findings)
    assert capsys.readouterr().out == ""
