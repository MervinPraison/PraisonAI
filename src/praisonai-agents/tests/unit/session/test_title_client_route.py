"""Session titles go through the built-in client when it can serve the model.

Importing litellm takes seconds. A short CLI run answered without it, then
waited for it only to name the session.
"""

import json
import os
import subprocess
import sys

import pytest

from praisonaiagents.session import title as title_mod
from ..llm._fake_llm_transport import ScriptedServer, completion

pytest.importorskip("litellm")

_SCRIPT = """
import json, sys
from praisonaiagents.session.title import generate_title
from praisonaiagents.telemetry.token_collector import get_token_collector
title = generate_title("Say hi. Please", "Hello", llm_model=sys.argv[1])
usage = get_token_collector().get_session_summary()["total_metrics"]
print(json.dumps([title, "litellm" in sys.modules, usage["input_tokens"], usage["output_tokens"]]))
"""


def _title_in_new_process(url, model, **env):
    env = {**os.environ, "OPENAI_API_KEY": "test", "OPENAI_BASE_URL": url,
           "NO_PROXY": "127.0.0.1", "LITELLM_LOCAL_MODEL_COST_MAP": "True", **env}
    done = subprocess.run([sys.executable, "-c", _SCRIPT, model], env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.splitlines()[-1])


@pytest.mark.parametrize("native", ["", "1"])
def test_openai_model_is_titled_without_litellm(native):
    server = ScriptedServer([(200, {}, completion(' "Friendly\nGreeting" '))])
    try:
        result = _title_in_new_process(server.url, "gpt-4o-mini", PRAISONAI_NATIVE=native)
    finally:
        server.close()
    assert result == ["Friendly Greeting", False, 11, 7]
    [(path, _, body)] = server.requests
    assert path == "/v1/chat/completions"
    assert body["model"] == "gpt-4o-mini" and "temperature" not in body


def test_failed_request_falls_back_to_the_user_message():
    server = ScriptedServer([(401, {}, {"error": {"message": "no"}})])
    try:
        assert _title_in_new_process(server.url, "gpt-4o-mini") == ["Say hi", False, 0, 0]
    finally:
        server.close()


def test_provider_prefixed_model_keeps_litellm():
    server = ScriptedServer([(200, {}, completion("Friendly Greeting"))])
    try:
        title, litellm_loaded, *_ = _title_in_new_process(server.url, "openai/gpt-3.5-turbo")
    finally:
        server.close()
    assert title == "Friendly Greeting" and litellm_loaded


_ENTRIES = {
    "gpt-4o-mini": {"litellm_provider": "openai", "mode": "chat"},
    "gpt-5-codex": {"litellm_provider": "openai", "mode": "responses"},
    "claude-haiku-4-5": {"litellm_provider": "anthropic", "mode": "chat"},
}


@pytest.fixture
def light_process(monkeypatch):
    """Known model data and no litellm loaded, whatever ran before this test."""
    from praisonaiagents.context import budgeter
    monkeypatch.setattr(budgeter, "litellm_model_info", _ENTRIES.get)
    monkeypatch.delitem(sys.modules, "litellm", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)


def test_only_openai_chat_models_use_the_client(light_process):
    assert title_mod._builtin_client("gpt-4o-mini") is not None
    for model in ("gpt-5-codex", "claude-haiku-4-5", "my-model", "openai/gpt-4o-mini"):
        assert title_mod._builtin_client(model) is None, model


def test_litellm_route_is_kept_when_loaded_or_without_a_key(light_process, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    assert title_mod._builtin_client("gpt-4o-mini") is None
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setitem(sys.modules, "litellm", object())
    assert title_mod._builtin_client("gpt-4o-mini") is None
