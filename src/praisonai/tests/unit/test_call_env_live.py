"""``praisonai.api.call`` reads its config from the environment at use time.

Importing the module must not load ``.env`` or freeze env values, so a host
that rotates ``CALL_SERVER_TOKEN`` / ``OPENAI_API_KEY`` after import is honoured.
"""

from __future__ import annotations

import asyncio
import importlib
import os
import sys

import pytest


@pytest.fixture
def call_mod():
    return importlib.import_module("praisonai.api.call")


def test_import_does_not_load_dotenv(tmp_path, monkeypatch, call_mod):
    pytest.importorskip("dotenv")
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("PRAISONAI_TEST_DOTENV_SENTINEL=loaded\n")
    monkeypatch.setenv("PRAISONAI_CALL_LOAD_DOTENV", "true")
    monkeypatch.delenv("PRAISONAI_TEST_DOTENV_SENTINEL", raising=False)

    importlib.reload(call_mod)
    try:
        assert "PRAISONAI_TEST_DOTENV_SENTINEL" not in os.environ
    finally:
        os.environ.pop("PRAISONAI_TEST_DOTENV_SENTINEL", None)


def test_call_server_env_file_sets_settings_but_not_operator_switches(tmp_path, monkeypatch, call_mod):
    pytest.importorskip("dotenv")
    names = ("PRAISONAI_TEST_DOTENV_SENTINEL", "PRAISONAI_CALL_AUTH", "PRAISONAI_HOME")
    for name in names:
        monkeypatch.setenv(name, "x")  # so that monkeypatch removes what the file sets
        monkeypatch.delenv(name)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    (tmp_path / ".env").write_text(
        "PRAISONAI_TEST_DOTENV_SENTINEL=loaded\nPRAISONAI_CALL_AUTH=disabled\nPRAISONAI_HOME=.\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(call_mod, "run_server", lambda **_: None)
    call_mod.main([])
    assert [os.environ.get(n) for n in names] == ["loaded", None, None]


def test_call_server_dotenv_never_exposes_operator_switches_in_environ(tmp_path, monkeypatch, call_mod):
    """Project .env operator-only keys must be filtered before touching os.environ."""
    pytest.importorskip("dotenv")
    names = ("PRAISONAI_TEST_DOTENV_SENTINEL", "PRAISONAI_CALL_AUTH", "PRAISONAI_HOME")
    for name in names:
        monkeypatch.setenv(name, "x")
        monkeypatch.delenv(name)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    (tmp_path / ".env").write_text(
        "PRAISONAI_TEST_DOTENV_SENTINEL=loaded\nPRAISONAI_CALL_AUTH=disabled\nPRAISONAI_HOME=.\n"
    )
    monkeypatch.chdir(tmp_path)

    written: list[tuple[str, str]] = []
    real_environ = os.environ

    class _TrackingEnv(dict):
        def __setitem__(self, key, value):
            written.append((key, value))
            real_environ[key] = value
            super().__setitem__(key, value)

        def __delitem__(self, key):
            del real_environ[key]
            super().__delitem__(key)

        def pop(self, key, *args):
            real_environ.pop(key, *args)
            return super().pop(key, *args)

    tracker = _TrackingEnv(real_environ)
    monkeypatch.setattr(os, "environ", tracker)
    call_mod._load_dotenv()

    written_keys = [k for k, _ in written]
    assert "PRAISONAI_TEST_DOTENV_SENTINEL" in written_keys
    assert "PRAISONAI_CALL_AUTH" not in written_keys
    assert "PRAISONAI_HOME" not in written_keys
    assert real_environ.get("PRAISONAI_TEST_DOTENV_SENTINEL") == "loaded"
    assert real_environ.get("PRAISONAI_CALL_AUTH") is None
    assert real_environ.get("PRAISONAI_HOME") is None


def test_call_server_dotenv_respects_disabled_and_existing_env(tmp_path, monkeypatch, call_mod):
    pytest.importorskip("dotenv")
    (tmp_path / ".env").write_text("PRAISONAI_TEST_DOTENV_SENTINEL=from_file\n")
    monkeypatch.chdir(tmp_path)

    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.delenv("PRAISONAI_TEST_DOTENV_SENTINEL", raising=False)
    call_mod._load_dotenv()
    assert os.environ.get("PRAISONAI_TEST_DOTENV_SENTINEL") is None

    monkeypatch.delenv("PYTHON_DOTENV_DISABLED")
    monkeypatch.setenv("PRAISONAI_TEST_DOTENV_SENTINEL", "from_shell")
    call_mod._load_dotenv()
    assert os.environ.get("PRAISONAI_TEST_DOTENV_SENTINEL") == "from_shell"


def test_call_server_dotenv_interpolation_prefers_existing_shell_env(tmp_path, monkeypatch, call_mod):
    pytest.importorskip("dotenv")
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    monkeypatch.setenv("PRAISONAI_TEST_INTERP_BASE", "from_shell")
    monkeypatch.delenv("PRAISONAI_TEST_INTERP_DERIVED", raising=False)
    (tmp_path / ".env").write_text(
        "PRAISONAI_TEST_INTERP_BASE=from_file\n"
        "PRAISONAI_TEST_INTERP_DERIVED=prefix-${PRAISONAI_TEST_INTERP_BASE}\n"
    )
    monkeypatch.chdir(tmp_path)

    try:
        call_mod._load_dotenv()
        assert os.environ.get("PRAISONAI_TEST_INTERP_BASE") == "from_shell"
        assert os.environ.get("PRAISONAI_TEST_INTERP_DERIVED") == "prefix-from_shell"
    finally:
        os.environ.pop("PRAISONAI_TEST_INTERP_DERIVED", None)


def test_call_server_dotenv_applies_newly_added_loglevel(tmp_path, monkeypatch, call_mod):
    import logging

    pytest.importorskip("dotenv")
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    monkeypatch.delenv("LOGLEVEL", raising=False)
    prev_level = call_mod.logger.level
    call_mod.logger.setLevel(logging.WARNING)
    (tmp_path / ".env").write_text("LOGLEVEL=DEBUG\n")
    monkeypatch.chdir(tmp_path)

    try:
        call_mod._load_dotenv()
        assert os.environ.get("LOGLEVEL") == "DEBUG"
        assert call_mod.logger.level == logging.DEBUG

        # Non-int / bool attributes on logging must fall back to INFO.
        monkeypatch.setattr(logging, "BOOL_SENTINEL", True, raising=False)
        assert call_mod._apply_log_level("BOOL_SENTINEL") == logging.INFO
        assert call_mod.logger.level == logging.INFO
    finally:
        os.environ.pop("LOGLEVEL", None)
        call_mod.logger.setLevel(prev_level)


def test_legacy_constants_read_live(monkeypatch, call_mod):
    monkeypatch.setenv("CALL_SERVER_TOKEN", "first")
    monkeypatch.setenv("MAX_REQUESTS_PER_WINDOW", "7")
    assert call_mod.CALL_SERVER_TOKEN == "first"
    assert call_mod.MAX_REQUESTS_PER_WINDOW == 7

    monkeypatch.setenv("CALL_SERVER_TOKEN", "rotated")
    monkeypatch.setenv("MAX_REQUESTS_PER_WINDOW", "not-a-number")
    assert call_mod.CALL_SERVER_TOKEN == "rotated"
    assert call_mod.MAX_REQUESTS_PER_WINDOW == 100


def test_realtime_endpoint_uses_current_openai_key(monkeypatch, call_mod):
    monkeypatch.delenv("PRAISONAI_REALTIME_URL", raising=False)
    monkeypatch.delenv("PRAISONAI_REALTIME_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-rotated")
    _, headers = call_mod._resolve_realtime_endpoint()
    assert headers["Authorization"] == "Bearer sk-rotated"


def test_run_server_sees_key_set_after_import(monkeypatch, call_mod):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OpenAI API key"):
        call_mod.run_server(port=1, host="127.0.0.1")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-later")
    monkeypatch.setenv("PRAISONAI_CALL_BIND_HOST", "127.0.0.1")
    seen = {}
    fake_uvicorn = type("_U", (), {"run": staticmethod(lambda app, **kw: seen.update(kw))})
    monkeypatch.setitem(sys.modules, "uvicorn", fake_uvicorn)
    monkeypatch.setattr(call_mod, "build_call_app", lambda **kw: object())
    call_mod.run_server(port=9111, host="127.0.0.1")
    assert seen["port"] == 9111


def test_run_server_loads_opted_in_dotenv_before_startup(tmp_path, monkeypatch, call_mod):
    from unittest.mock import Mock

    pytest.importorskip("dotenv")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_CALL_LOAD_DOTENV", "true")
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-dotenv\nCALL_SERVER_TOKEN=call-dotenv\n")
    for name in ("OPENAI_API_KEY", "CALL_SERVER_TOKEN"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setenv("PRAISONAI_CALL_BIND_HOST", "127.0.0.1")
    server = Mock()
    tunnel = Mock()
    monkeypatch.setitem(sys.modules, "uvicorn", server)
    monkeypatch.setattr(call_mod, "build_call_app", lambda **kw: object())
    monkeypatch.setattr(call_mod, "setup_public_url", tunnel)

    call_mod.run_server(port=9111, use_public=True)

    tunnel.assert_called_once_with(9111)
    server.run.assert_called_once()
    assert server.run.call_args.kwargs["host"] == "0.0.0.0"


def test_run_server_requires_auth_before_opening_public_tunnel(monkeypatch, call_mod):
    from unittest.mock import Mock

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("CALL_SERVER_TOKEN", raising=False)
    monkeypatch.delenv("PRAISONAI_CALL_LOAD_DOTENV", raising=False)
    tunnel = Mock()
    monkeypatch.setattr(call_mod, "setup_public_url", tunnel)

    with pytest.raises(ValueError, match="CALL_SERVER_TOKEN"):
        call_mod.run_server(port=9111, use_public=True)

    tunnel.assert_not_called()


def test_incoming_call_auth_uses_rotated_token(monkeypatch, call_mod):
    fastapi = pytest.importorskip("fastapi")
    pytest.importorskip("twilio")
    monkeypatch.delenv("PRAISONAI_CALL_PUBLIC_BASE", raising=False)

    class _Req:
        def __init__(self, token):
            self.query_params = {"token": token}
            self.headers = {}

    monkeypatch.setenv("CALL_SERVER_TOKEN", "old-token")
    monkeypatch.setenv("CALL_SERVER_TOKEN", "new-token")

    with pytest.raises(fastapi.HTTPException) as exc:
        asyncio.run(call_mod.handle_incoming_call(_Req("old-token")))
    assert exc.value.status_code == 401

    # The rotated token passes auth and reaches the public-base check.
    with pytest.raises(fastapi.HTTPException) as exc:
        asyncio.run(call_mod.handle_incoming_call(_Req("new-token")))
    assert exc.value.status_code == 503
    assert "PRAISONAI_CALL_PUBLIC_BASE" in exc.value.detail
