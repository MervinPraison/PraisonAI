"""retry=False is one attempt on the built-in client, and a base_url 404 says what to check."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from praisonaiagents import Agent
from praisonaiagents.errors import LLMError

HITS = []


def _server(code, body=b""):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length", 0)))
            HITS.append(self.path)
            payload = body or json.dumps({"error": {"message": f"stub {code}", "type": "server_error"}}).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    from praisonaiagents.llm import openai_client
    monkeypatch.setattr(openai_client, "_global_client", None)
    monkeypatch.setattr(openai_client, "_global_client_params", None)
    HITS.clear()
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-fake")
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_MAX_RETRIES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_TIMEOUT", "2")
    yield
    from praisonaiagents.context import budgeter
    budgeter._bundled_model_cost.cache_clear()


@pytest.mark.parametrize("stream", [False, True])
def test_retry_false_is_one_attempt_on_the_env_route(monkeypatch, stream):
    server, root = _server(500)
    try:
        monkeypatch.setenv("OPENAI_BASE_URL", root + "/v1")  # the env route, no base_url=
        agent = Agent(instructions="x", model="gpt-4o-mini", retry=False, output="silent")
        with pytest.warns(FutureWarning, match="returning None") as caught:
            if stream:
                assert list(agent.start("hi", stream=True)) == []
            else:
                assert agent.start("hi") is None
        assert sum(issubclass(w.category, FutureWarning) and "returning None" in str(w.message) for w in caught) == 1
        assert agent._last_error is not None
        assert len(HITS) == 1
    finally:
        server.shutdown()
        server.server_close()


def test_default_retries_unchanged_without_retry_false(monkeypatch):
    agent = Agent(instructions="x", model="gpt-4o-mini", output="silent")
    assert "max_retries" not in agent._llm_option_kwargs  # SDK keeps its own default


def _start_text(agent):
    try:
        return str(agent.start("hi"))
    except Exception as exc:  # noqa: BLE001 - the message is what is checked
        return str(exc)


def test_base_url_404_on_the_built_in_client_names_what_to_check(monkeypatch):
    server, root = _server(404, b"404 page not found")
    try:
        monkeypatch.setitem(sys.modules, "litellm", None)
        agent = Agent(instructions="x", model="llama3", base_url=root, retry=False, output="silent")
        text = _start_text(agent) + str(getattr(agent, "_last_error", ""))
        assert "/v1" in text and "praisonaiagents[llm]" in text
    finally:
        server.shutdown()
        server.server_close()


def test_other_errors_get_no_hint(monkeypatch):
    server, root = _server(500)
    try:
        monkeypatch.setitem(sys.modules, "litellm", None)
        agent = Agent(instructions="x", model="llama3", base_url=root + "/v1", retry=False, output="silent")
        text = _start_text(agent) + str(getattr(agent, "_last_error", ""))
        assert "praisonaiagents[llm]" not in text
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_missing_model_hint_does_not_echo_endpoint(monkeypatch, asynchronous, stream, explicit):
    import asyncio

    server, root = _server(404, b'{"error":{"code":"model_not_found","message":"missing model"}}')
    try:
        monkeypatch.setitem(sys.modules, "litellm", None)
        endpoint = root + "/private-route/v1"
        if not explicit:
            monkeypatch.setenv("OPENAI_BASE_URL", endpoint)
        agent = Agent(instructions="x", model="missing" if explicit else "gpt-4o-mini",
                      base_url=endpoint if explicit else None, retry=False, output="silent")
        with pytest.raises(LLMError) as caught:
            if asynchronous:
                asyncio.run(agent.astart("hi", stream=stream))
            elif stream:
                list(agent.start("hi", stream=True))
            else:
                agent.start("hi")
        message = str(caught.value)
        assert message.count("model is available") == int(explicit)
        assert not caught.value.is_retryable
        assert "private-route" not in message
        assert len(HITS) == 1
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("asynchronous", [False, True])
def test_no_verbose_retry_on_env_endpoint(monkeypatch, asynchronous):
    import asyncio

    server, root = _server(500)
    try:
        monkeypatch.setenv("OPENAI_BASE_URL", root + "/v1")
        agent = Agent(instructions="x", model="gpt-4o-mini", retry=False, output="verbose")
        if asynchronous:
            asyncio.run(agent.astart("hi", stream=False))
        else:
            agent.start("hi", stream=False)
        assert len(HITS) == 1
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("use_env", [True, False])
def test_disabling_retries_does_not_change_another_native_client(monkeypatch, use_env):
    if use_env:
        monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("OPENAI_MAX_RETRIES", "4")
    for options, expected in [({}, 4), ({"retry": False}, 0), ({}, 4)]:
        agent = Agent(instructions="x", model="gpt-4o-mini", output="silent", **options)
        assert agent._openai_client.sync_client.max_retries == expected
        assert agent._openai_client.async_client.max_retries == expected
        assert agent._endpoint_not_found_hint(type("Error", (), {"status_code": 404})()) == ""


def test_post_tool_404_keeps_hint_without_enabling_replay(monkeypatch):
    monkeypatch.setitem(sys.modules, "litellm", None)
    agent = Agent(instructions="x", model="my-model", base_url="http://127.0.0.1:9", output="silent")
    agent._record_turn_tool("read_status")
    error = RuntimeError("not found")
    error.status_code = 404
    with pytest.raises(LLMError, match="/v1") as caught:
        agent._prevent_endpoint_tool_replay(0, error)
    assert caught.value.__cause__ is error
    assert not caught.value.is_retryable


def test_retry_false_allows_first_request_after_stream_setup_failure(monkeypatch):
    """A local setup error has not spent the single provider attempt."""
    from unittest.mock import Mock

    server, root = _server(500)
    try:
        monkeypatch.setenv("OPENAI_BASE_URL", root + "/v1")
        agent = Agent(instructions="x", model="gpt-4o-mini", retry=False, output="silent")
        setup = Mock(side_effect=[RuntimeError("stream setup"), [{"role": "user", "content": "hi"}]])
        monkeypatch.setattr(agent, "_apply_context_to_native_messages", setup)
        with pytest.warns(FutureWarning, match="returning None"):
            assert list(agent.start("hi", stream=True)) == []
        assert agent._last_error is not None
        assert len(HITS) == 1
    finally:
        server.shutdown()
        server.server_close()


def test_next_stream_clears_failed_turn(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from praisonaiagents import ExecutionConfig
    from praisonaiagents.runtime import RunJournal

    server, root = _server(500)
    try:
        monkeypatch.setenv("OPENAI_BASE_URL", root + "/v1")
        path = str(tmp_path / "turns.db")
        agent = Agent(name="turns", instructions="x", model="gpt-4o-mini", retry=False, output="silent",
                      execution=ExecutionConfig(durable=True, journal_path=path))
        with pytest.warns(FutureWarning, match="returning None"):
            assert list(agent.iter_stream("first")) == []
        assert agent.last_stop_reason == "error"
        assert agent._last_error is not None
        first_run = agent.last_durable_run_id
        delta = SimpleNamespace(content="ok", tool_calls=None)
        chunk = SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason="stop")])
        monkeypatch.setattr(agent._openai_client.sync_client.chat.completions, "create", lambda **kw: iter([chunk]))
        assert list(agent.iter_stream("second")) == ["ok"]
        assert agent.last_stop_reason == "completed"
        assert agent._last_error is None
        journal = RunJournal(path)
        try:
            assert journal.run_meta(first_run).status == "failed"
            assert journal.run_meta(agent.last_durable_run_id).status == "succeeded"
        finally:
            journal.close()
    finally:
        server.shutdown()
        server.server_close()
