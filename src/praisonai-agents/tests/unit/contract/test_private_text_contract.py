"""``enable_pii_redaction()`` covers each request of a turn, on every chat path.

Same matrix and stub as test_chat_path_contract.
"""

import json

import pytest

from praisonaiagents.hooks import before_model
from praisonaiagents.trace.redact import disable_pii_redaction, enable_pii_redaction, scrub_pii_text
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    REQUESTS, STATE, _agent, _cells, _tool_outputs, _turn, stub,
)

MAIL, WORD, KEY = "bob@corp.example", "hunter2hunter", "sk-proj-" + "Ab1_-" * 8 + "z"
PRIVATE = f"mail {MAIL}, password={WORD}, then {KEY}"


@pytest.fixture
def redaction(stub):  # noqa: F811
    disable_pii_redaction()
    enable_pii_redaction()
    yield stub
    disable_pii_redaction()


def _assert_clean(count):
    assert len(REQUESTS) == count
    sent = json.dumps(REQUESTS)
    assert [text for text in (MAIL, WORD, KEY) if text in sent] == []
    assert "[REDACTED]" in sent and "[REDACTED]]" not in sent


def _tool(result, calls=None):
    def lookup(query: str) -> str:
        """Look something up."""
        if calls is not None:
            calls.append(query)
        if isinstance(result, Exception):
            raise result
        return result
    return lookup


@pytest.mark.parametrize("result", [
    PRIVATE, {"found": [PRIVATE], "password": WORD}, ValueError(PRIVATE)], ids=["text", "dict", "error"])
@pytest.mark.parametrize("mode,route", _cells())
def test_tool_results_are_redacted(redaction, mode, route, result):
    STATE["tool_rounds"] = 2
    agent = _agent(route, redaction, tools=[_tool(result)])
    assert _turn(agent, mode, f"say {PRIVATE}") == "hello"
    _assert_clean(3)
    assert "[REDACTED" in _tool_outputs()[-1]
    assert agent.chat_history[0]["content"] == f"say {PRIVATE}"  # as before: only what is sent changes


@pytest.mark.parametrize("mode,route", _cells())
def test_content_parts_and_tool_arguments_are_redacted(redaction, mode, route):
    arguments = {"to": MAIL, "password": WORD, "note": [PRIVATE], "token": 12345678, "count": 3}
    history = [
        {"role": "user", "content": [{"type": "text", "text": PRIVATE}]},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_0", "type": "function",
            "function": {"name": "lookup", "arguments": json.dumps(arguments)}}]},
        {"role": "tool", "tool_call_id": "call_0", "content": PRIVATE},
        {"role": "assistant", "content": "ok"},
    ]
    STATE["tool_rounds"] = 0
    agent = _agent(route, redaction, tools=[_tool("found")])
    agent.chat_history = [dict(message) for message in history]
    assert _turn(agent, mode) == "hello"
    _assert_clean(1)
    request = REQUESTS[0][1]
    if "messages" in request:
        sent = next(m for m in request["messages"] if m.get("tool_calls"))["tool_calls"][0]["function"]
    else:
        sent = next(i for i in request["input"] if i.get("type") == "function_call")
    assert json.loads(sent["arguments"]) == {
        "to": "[REDACTED-EMAIL]", "password": "[REDACTED]", "token": "[REDACTED]", "count": 3,
        "note": ["mail [REDACTED-EMAIL], password=[REDACTED], then [REDACTED]"]}
    assert agent.chat_history[1]["tool_calls"] == history[1]["tool_calls"]


@pytest.mark.parametrize("mode,route", _cells())
def test_steering_notes_and_text_of_other_hooks_are_redacted(redaction, mode, route):
    @before_model
    def add(request):
        request.messages.append({"role": "user", "content": f"EXTRA {PRIVATE}"})
        return request

    def lookup(query: str) -> str:
        """Look something up."""
        agent.steer(f"NOTE {PRIVATE}")
        return "found"

    agent = _agent(route, redaction, tools=[lookup], hooks=[add], message_steering=True)
    agent._message_steering._check_interval = 0
    assert _turn(agent, mode) == "hello"
    _assert_clean(2)
    assert "NOTE" in str(REQUESTS[-1]) and "EXTRA" in str(REQUESTS[-1])


def test_nothing_is_added_to_a_turn_while_redaction_is_off(stub):  # noqa: F811
    agent = _agent("openai_client", stub)
    assert agent._model_middleware() is None
    enable_pii_redaction()
    try:
        assert agent._model_middleware() is not None
        assert _agent("openai_client", stub)._model_middleware() is not None
    finally:
        disable_pii_redaction()
    assert agent._model_middleware() is None


@pytest.mark.parametrize("key", [
    "sk-proj-" + "Ab1_-" * 8 + "z", "sk-svcacct-" + "Ab1x" * 8, "sk-ant-api03-" + "Ab1x" * 8,
    "sk-ABCDEF123456", "ghp_" + "Ab1x" * 9, "xoxb-" + "123456789012", "AKIA" + "ABCDEFGH12345678"])
def test_scrubbed_text_holds_no_key_and_stays_the_same(key):
    text = scrub_pii_text(f"use {key} with password: {WORD} and {MAIL}")
    assert text == "use [REDACTED] with password: [REDACTED] and [REDACTED-EMAIL]"
    assert scrub_pii_text(text) == text


FIELDS = {"session_id": 12, "token": None, "password": 'a "quoted" pass word', "auth": True, "secret": -4.5,
          "secret_string": {"api_key": '{"user": "x", "n": ["y"]}', "note": ""}, "max_tokens": 100,
          "sessions": [{"title": "Fix login"}], "database_url": "postgres://a:b@h/db"}
MASKED = {**FIELDS, "session_id": "[REDACTED]", "password": "[REDACTED]", "secret": "[REDACTED]",
          "secret_string": {"api_key": "[REDACTED]", "note": ""}, "database_url": "[REDACTED]"}


@pytest.mark.parametrize("indent", [None, 2])
def test_scrubbed_json_can_be_loaded_and_keeps_other_fields(indent):
    text = json.dumps(FIELDS, indent=indent)
    assert json.loads(scrub_pii_text(text)) == MASKED
    nested = json.loads(scrub_pii_text(json.dumps({"out": json.dumps({"password": "a b", "token": 5, "n": 1})})))
    assert json.loads(nested["out"]) == {"password": "[REDACTED]", "token": "[REDACTED]", "n": 1}
    code = json.dumps({"code": 'api_key = os.getenv("NAME")\n'})
    assert json.loads(scrub_pii_text(code)) == {"code": 'api_key = [REDACTED]"NAME")\n'}


@pytest.mark.parametrize("mode,route", _cells())
def test_the_tool_gets_its_real_arguments_and_the_model_keeps_counts(redaction, mode, route, monkeypatch):
    from tests.unit.contract import test_chat_path_contract as contract
    sent = {"query": PRIVATE, "token": WORD, "max_tokens": 100, "sessions": ["Fix login"]}
    for name in ("_chat_reply", "_responses_output"):
        def reply(req, original=getattr(contract, name)):
            return json.loads(json.dumps(original(req)).replace(
                json.dumps('{"query": "x"}'), json.dumps(json.dumps(sent))))
        monkeypatch.setattr(contract, name, reply)
    got = []

    def lookup(query: str, token: str, max_tokens: int, sessions: list) -> str:
        """Look something up."""
        got.append({"query": query, "token": token, "max_tokens": max_tokens, "sessions": sessions})
        return "found"

    assert _turn(_agent(route, redaction, tools=[lookup]), mode) == "hello"
    assert got == [sent]
    _assert_clean(2)
    call = str(REQUESTS[-1])
    assert '"max_tokens": 100' in call and "Fix login" in call


@pytest.mark.parametrize("mode,route", _cells())
def test_a_text_that_cannot_be_checked_is_left_out_of_the_request(redaction, mode, route, monkeypatch, caplog):
    def broken(text):
        raise RuntimeError(f"cannot read {text}")

    monkeypatch.setattr("praisonaiagents.trace.redact.scrub_pii_text", broken)
    STATE["tool_rounds"] = 1
    agent = _agent(route, redaction, tools=[_tool(PRIVATE)])
    with caplog.at_level("DEBUG", logger="praisonaiagents.trace.redact"):
        assert _turn(agent, mode, f"say {PRIVATE}") == "hello"
    assert len(REQUESTS) == 2
    sent = json.dumps(REQUESTS)
    assert MAIL not in sent and "could not be checked for private data" in sent
    assert "RuntimeError" in caplog.text
    assert MAIL not in "".join(r.getMessage() for r in caplog.records if r.name == "praisonaiagents.trace.redact")


@pytest.mark.parametrize("mode,route", _cells())
def test_nothing_is_sent_when_the_messages_cannot_be_read(redaction, mode, route, monkeypatch):
    def broken(messages):
        raise RuntimeError("unusual message")

    monkeypatch.setattr("praisonaiagents.trace.redact._scrub_messages", broken)
    _turn(_agent(route, redaction), mode, f"say {PRIVATE}")
    assert not REQUESTS
