from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from cregit_ai.config import Settings, load_settings
from cregit_ai.models import validate_queries


def test_settings_precedence(tmp_path):
    s = load_settings({"CREGIT_CACHE_DIR": str(tmp_path)})
    assert s.cache_root == tmp_path
    assert s.clone_max_bytes == 512 * 1024 * 1024
    assert s.candidate_ttl_seconds == 86400


def test_settings_defaults():
    s = load_settings({})
    assert s.cache_root == Path.home() / ".cache" / "cregit-ai"
    assert s.github_token is None
    assert s.clone_max_bytes == 512 * 1024 * 1024
    assert s.candidate_ttl_seconds == 86400
    assert s.max_http_requests == 12
    assert s.operation_timeout_seconds == 15.0
    assert s.request_timeout_seconds == 10.0
    assert s.git_timeout_seconds == 30.0


def test_settings_cache_root_uses_xdg_then_home(tmp_path):
    xdg = tmp_path / "xdg"
    home = tmp_path / "home"
    assert load_settings({"XDG_CACHE_HOME": str(xdg), "HOME": str(home)}).cache_root == (
        xdg / "cregit-ai"
    )
    assert load_settings({"HOME": str(home)}).cache_root == home / ".cache" / "cregit-ai"
    assert load_settings({"CREGIT_CACHE_DIR": str(tmp_path), "XDG_CACHE_HOME": str(xdg)}).cache_root == tmp_path


def test_settings_reads_token_and_cache_limit():
    s = load_settings(
        {
            "CREGIT_CACHE_DIR": "/tmp/cache",
            "CREGIT_CACHE_MAX_BYTES": "1048576",
            "GITHUB_TOKEN": "token-value",
        }
    )
    assert s.github_token == "token-value"
    assert s.clone_max_bytes == 1048576
    assert load_settings({"GITHUB_TOKEN": ""}).github_token is None


def test_settings_rejects_invalid_cache_limit():
    with pytest.raises(ValueError):
        load_settings({"CREGIT_CACHE_MAX_BYTES": "nope"})
    with pytest.raises(ValueError):
        load_settings({"CREGIT_CACHE_MAX_BYTES": "0"})


def test_settings_is_frozen(tmp_path):
    s = load_settings({"CREGIT_CACHE_DIR": str(tmp_path)})
    assert isinstance(s, Settings)
    with pytest.raises(FrozenInstanceError):
        s.cache_root = tmp_path / "other"  # type: ignore[misc]


def test_queries_are_bounded():
    with pytest.raises(ValueError):
        validate_queries(["x"])
    assert validate_queries([" vector db ", "vector db"]) == ["vector db"]
    with pytest.raises(ValueError):
        validate_queries(["a\nb"])


def test_queries_require_one_to_five_and_preserve_order():
    assert validate_queries(["abc", "def", " abc "]) == ["abc", "def"]
    with pytest.raises(ValueError):
        validate_queries([])
    with pytest.raises(ValueError):
        validate_queries(["abc"] * 6)
    assert len(validate_queries(["a" * 3, "b" * 200])) == 2
    with pytest.raises(ValueError):
        validate_queries(["ab"])
    with pytest.raises(ValueError):
        validate_queries(["a" * 201])
    with pytest.raises(ValueError):
        validate_queries(["   "])
    with pytest.raises(ValueError):
        validate_queries(["abc\tdef"])
    with pytest.raises(ValueError):
        validate_queries(123)  # type: ignore[arg-type]


def test_queries_reject_edge_control_characters():
    for raw in ("\tabc", "abc\t", "\nabc", "abc\n", "abc\r"):
        with pytest.raises(ValueError):
            validate_queries([raw])
