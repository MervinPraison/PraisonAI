"""OpenAI Agents API backend, against a fake client with the event shapes of openai 3.13+."""

import asyncio
import importlib.util
import sys
import threading
from contextlib import contextmanager
from types import SimpleNamespace as Event
from unittest.mock import MagicMock, patch

import pytest

from praisonai.integrations import HostedAgent, HostedAgentConfig, openai_hosted_agent
from praisonai.integrations.openai_hosted_agent import OpenAIHostedAgent, OpenAIHostedAgentError

CANCEL = "agent.session.input.cancel"
MESSAGE = "agent.session.input.message"


def _turn(kind, turn_id="main", subagent_id=None, **fields):
    return Event(type=f"agent.session.turn.{kind}", turn_id=turn_id,
                 turn=Event(subagent_id=subagent_id, **fields))


def _text(delta, turn_id="main"):
    return Event(type="agent.session.turn.output_text.delta", turn_id=turn_id, delta=delta)


def _needs(*actions):
    return Event(type="agent.session.requires_action", session=Event(required_actions=list(actions)))


def _function(arguments='{"to": "prod"}', call_id="call_1"):
    return Event(type="function_call", call_id=call_id, turn_id="main", name="deploy", arguments=arguments)


def _approval():
    request = Event(type="mcp_tool_call", name="delete", arguments='{"id": 7}')
    return Event(type="mcp_approval_request", request_id="req_1", request=request)


def _answer(text="done"):
    return [_turn("created"), _text(text), _turn("completed")]


class FakeSessions:
    """``client.beta.agents.sessions``; each prompt reads the next list of events."""

    def __init__(self, *runs, status="idle"):
        self.runs, self.status = list(runs), status
        self.calls, self.created, self.sent, self.keys = [], [], [], []
        self.cancelled, self.closed = threading.Event(), threading.Event()
        self.events = Event(stream=self._stream, create=self._send)

    def create(self, **kwargs):
        self.calls.append("create")
        self.created.append(kwargs)
        return Event(id=f"sess_{len(self.created)}")

    def retrieve(self, session_id):
        self.calls.append("retrieve")
        return Event(id=session_id, status=self.status, usage=Event(input_tokens=3, output_tokens=None))

    def list(self, **kwargs):
        self.calls.append(("list", kwargs))
        return Event(data=[Event(id="sess_9", status="idle")])

    @contextmanager
    def _stream(self, session_id):
        self.calls.append("stream")
        try:
            yield iter(self.runs.pop(0))
        finally:
            self.closed.set()

    def _send(self, session_id, events, idempotency_key):
        self.calls.append("send")
        self.sent += [(session_id, event) for event in events]
        self.keys.append(idempotency_key)
        if events[0]["type"] == CANCEL:
            self.cancelled.set()

    def replies(self):
        return [event for _, event in self.sent if event["type"] != MESSAGE]


def _agent(sessions, **kwargs):
    managed = OpenAIHostedAgent(api_key="test-key", **kwargs)
    client = Event(beta=Event(agents=Event(sessions=sessions)), options=[])
    client.with_options = lambda **options: client.options.append(options) or client
    managed._client = client
    return managed


def _run(how, managed, prompt="go"):
    async def collect():
        return "".join([chunk async for chunk in managed.stream(prompt)])

    return asyncio.run(managed.execute(prompt) if how == "execute" else collect())


both = pytest.mark.parametrize("how", ["execute", "stream"])


# -- Registry, SDK and config ------------------------------------------------

def test_hosted_agent_returns_the_backend_and_openai_stays_local():
    from praisonaiagents.agent.protocols import ManagedBackendProtocol

    hosted = HostedAgent(provider="openai-hosted", api_key="test-key")
    assert type(hosted) is OpenAIHostedAgent
    assert isinstance(hosted, ManagedBackendProtocol)
    with pytest.raises(ValueError, match="LocalAgent"):
        HostedAgent(provider="openai")


def test_module_loads_without_the_openai_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", None)  # any import of it now fails
    spec = importlib.util.spec_from_file_location(
        "praisonai.integrations._openai_hosted_probe", openai_hosted_agent.__file__)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    with pytest.raises(ImportError, match="3.13.0"):
        probe.OpenAIHostedAgent(api_key="test-key")._get_client()


def test_client_is_created_once_with_the_key_and_timeout(monkeypatch):
    fake = Event(OpenAI=MagicMock())
    monkeypatch.setitem(sys.modules, "openai", fake)
    managed = OpenAIHostedAgent(api_key="test-key", timeout=5)
    assert not fake.OpenAI.called
    assert managed._get_client() is managed._get_client()
    fake.OpenAI.assert_called_once_with(api_key="test-key", timeout=5)


def test_missing_key_is_reported_on_first_use(monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", Event(OpenAI=MagicMock()))
    with monkeypatch.context() as env:
        env.delenv("OPENAI_API_KEY", raising=False)
        managed = OpenAIHostedAgent()
    with pytest.raises(OpenAIHostedAgentError, match="OPENAI_API_KEY"):
        _run("execute", managed)


def test_old_sdk_names_the_version_to_install():
    managed = OpenAIHostedAgent(api_key="test-key")
    managed._client = Event(beta=Event())
    with pytest.raises(OpenAIHostedAgentError, match="openai>=3.13.0"):
        _run("execute", managed)


def test_config_is_sent():
    sessions = FakeSessions(_answer())
    tools = [{"type": "function", "name": "deploy"}]
    _run("execute", _agent(sessions, config={
        "model": "gpt-6-astra", "system": "Be brief.", "tools": tools,
        "environment": {"type": "custom"}, "metadata": {"team": "a"}}))
    assert sessions.created == [{
        "agent": {"model": "gpt-6-astra", "instructions": "Be brief.", "tools": tools},
        "environment": {"type": "custom"}, "metadata": {"team": "a"}}]


@pytest.mark.parametrize("config", [None, {}, HostedAgentConfig()])
def test_anthropic_defaults_are_not_sent(config):
    sessions = FakeSessions(_answer())
    _run("execute", _agent(sessions, config=config, instructions="Help."))
    assert sessions.created == [{
        "agent": {"model": "gpt-6-luna", "instructions": "Help."}, "environment": {"type": "openai_hosted"}}]


@pytest.mark.parametrize("config", [
    {"networking": {"type": "limited"}}, HostedAgentConfig(networking={"type": "limited"})])
def test_option_that_would_have_no_effect_is_refused(config):
    with pytest.raises(ValueError, match="networking"):
        OpenAIHostedAgent(config=config)


# -- Sessions ----------------------------------------------------------------

def test_session_is_created_without_retries():
    managed = _agent(FakeSessions(_answer(), _answer()))
    _run("execute", managed)
    _run("execute", managed)
    assert managed._client.options == [{"max_retries": 0}]


@both
def test_new_session_then_continued(how):
    sessions = FakeSessions(_answer("one"), _answer("two"))
    managed = _agent(sessions)
    assert [_run(how, managed), _run(how, managed)] == ["one", "two"]
    # The stream is open before the prompt is sent, because streams do not replay.
    assert sessions.calls == ["create"] + ["retrieve", "stream", "send"] * 2
    assert sessions.sent == [("sess_1", {
        "type": MESSAGE,
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "go"}]}]})] * 2
    assert len(set(sessions.keys)) == 2


@pytest.mark.parametrize("restore", [
    lambda new, ids: new.restore_ids(ids), lambda new, ids: new.resume_session(ids["session_id"])])
def test_restored_session_is_not_created_again(restore):
    first = _agent(FakeSessions(_answer()))
    _run("execute", first)
    ids = first.save_ids()
    assert ids == {"session_id": "sess_1"}

    sessions = FakeSessions(_answer("again"))
    second = _agent(sessions)
    restore(second, ids)
    assert _run("execute", second) == "again"
    assert second.managed_session_id == "sess_1"
    assert sessions.created == []


@pytest.mark.parametrize("status", ["in_progress", "requires_action", "failed", "budget_reached"])
def test_busy_or_stopped_session_gets_no_prompt(status):
    sessions = FakeSessions(status=status)
    managed = _agent(sessions)
    managed.resume_session("sess_7")
    with pytest.raises(OpenAIHostedAgentError, match=f"sess_7 is '{status}'"):
        _run("execute", managed)
    assert sessions.calls == ["retrieve"]
    sessions.status, sessions.runs = "idle", [_answer()]
    assert _run("execute", managed) == "done"


def test_second_prompt_during_a_run_is_refused():
    def second_prompt(name, arguments):
        with pytest.raises(OpenAIHostedAgentError, match="in_progress"):
            managed._execute_sync("second")
        return "refused"

    sessions = FakeSessions([_turn("created"), _needs(_function()), _turn("completed")])
    managed = _agent(sessions, on_custom_tool=second_prompt)
    _run("execute", managed)
    assert sessions.replies()[0]["output"] == "refused"
    assert sessions.calls.count("stream") == 1


def test_session_methods():
    sessions = FakeSessions(_answer(), _answer())
    managed = _agent(sessions)
    assert managed.retrieve_session()["status"] == "unknown"
    managed.interrupt()  # nothing to stop
    assert sessions.calls == []

    _run("execute", managed)
    assert managed.retrieve_session() == {
        "id": "sess_1", "status": "idle", "title": "", "usage": {"input_tokens": 3, "output_tokens": 0}}
    assert managed.list_sessions(limit=1) == [{"id": "sess_9", "status": "idle", "title": None}]
    assert sessions.calls[-1] == ("list", {"limit": 1})
    managed.interrupt()
    assert sessions.sent[-1] == ("sess_1", {"type": CANCEL})

    managed.update_agent(system="New.")
    assert managed.managed_session_id is None
    _run("execute", managed)
    assert sessions.created[1]["agent"]["instructions"] == "New."
    managed.reset_session()
    assert managed.managed_session_id is None and managed._client is not None
    managed.reset_all()
    assert managed._client is None


# -- Text --------------------------------------------------------------------

@both
def test_only_text_of_the_main_turn_is_returned(how):
    events = [
        _text("late", "earlier"), _turn("completed", "earlier"),
        _turn("created", "sub", subagent_id="agent_2"), _text("hidden", "sub"),
        _turn("created"), _text("a"), _text("hidden", "sub"), _turn("failed", "sub", subagent_id="agent_2"),
        _text("b"), _turn("completed"), _text("never read"),
    ]
    assert _run(how, _agent(FakeSessions(events))) == "ab"


@pytest.mark.parametrize("stream", [True, False])
def test_agent_uses_the_backend(stream, capsys):
    from praisonaiagents import Agent

    agent = Agent(name="a", instructions="Help.", backend=_agent(FakeSessions(_answer("hello"))))
    assert agent.start("go", stream=stream) == "hello"
    assert ("hello\n" in capsys.readouterr().out) is stream


# -- Required actions --------------------------------------------------------

@both
def test_function_call_is_answered_once(how):
    called = []
    sessions = FakeSessions([
        _turn("created"), _needs(_function()), _needs(_function(), _function("{}", "call_2")),
        _text("ok"), _turn("completed")])
    managed = _agent(sessions, on_custom_tool=lambda *args: called.append(args) or "deployed")
    assert _run(how, managed) == "ok"
    assert called == [("deploy", {"to": "prod"}), ("deploy", {})]
    result = {"type": "agent.session.input.tool_result", "turn_id": "main", "success": True, "output": "deployed"}
    assert sessions.replies() == [{**result, "call_id": "call_1"}, {**result, "call_id": "call_2"}]
    assert len(set(sessions.keys)) == 3


def _broken(name, arguments):
    raise OSError("disk full")


async def _async(*args):
    return True


@pytest.mark.parametrize("callback, arguments, error", [
    (None, "{}", "No on_custom_tool"),
    (_broken, "{}", "disk full"),
    (_async, "{}", "plain function"),
    (lambda *args: "ran", "[1]", "not a JSON object"),
    (lambda *args: "ran", "{", ""),
])
def test_function_that_cannot_run_is_reported_as_failed(callback, arguments, error):
    sessions = FakeSessions([_turn("created"), _needs(_function(arguments)), _text("sorry"), _turn("completed")])
    assert _run("execute", _agent(sessions, on_custom_tool=callback)) == "sorry"
    reply, = sessions.replies()
    assert (reply["success"], reply["call_id"]) == (False, "call_1")
    assert error in reply["error"] and "output" not in reply


@both
@pytest.mark.parametrize("callback, decision", [
    (lambda info: True, "approve"),
    (lambda info: False, "deny"),
    (lambda info: "no", "deny"),
    (lambda info: info["missing"], "deny"),
    (_async, "deny"),
    (None, "deny"),
])
def test_approval_needs_a_plain_true(how, callback, decision):
    sessions = FakeSessions([
        _turn("created"), _needs(_approval()), _needs(_approval()), _text("ok"), _turn("completed")])
    assert _run(how, _agent(sessions, on_tool_confirmation=callback)) == "ok"
    assert sessions.replies() == [{
        "type": "agent.session.input.mcp_approval_request_result", "request_id": "req_1",
        "response": {"type": "mcp_tool_call", "decision": decision}}]


def test_approval_callback_sees_the_request():
    seen, action = [], _approval()
    managed = _agent(FakeSessions([_turn("created"), _needs(action), _turn("completed")]),
                     on_tool_confirmation=lambda info: bool(seen.append(info)))
    _run("execute", managed)
    assert seen == [{"name": "delete", "input": {"id": 7}, "tool_use_id": "req_1", "request": action.request}]


def test_request_without_a_tool_name_is_denied_unasked():
    asked = []
    action = Event(type="mcp_approval_request", request_id="req_1", request=Event(arguments="{}"))
    sessions = FakeSessions([_turn("created"), _needs(action), _turn("completed")])
    _run("execute", _agent(sessions, on_tool_confirmation=lambda info: not asked.append(info)))
    assert asked == []
    assert sessions.replies()[0]["response"]["decision"] == "deny"


def test_unknown_action_stops_the_run():
    sessions = FakeSessions([_turn("created"), _needs(Event(type="sign_contract")), _turn("completed")])
    managed = _agent(sessions, on_tool_confirmation=lambda info: True, on_custom_tool=lambda *args: "x")
    with pytest.raises(OpenAIHostedAgentError, match="sign_contract"):
        _run("execute", managed)
    assert sessions.replies() == [{"type": CANCEL}]


# -- Endings -----------------------------------------------------------------

@pytest.mark.parametrize("ending, reason", [
    ([_turn("failed", error=Event(message="no quota"))], "failed: no quota"),
    ([_turn("cancelled")], "cancelled"),
    ([Event(type="agent.session.failed", session=Event(error=Event(message="crashed")))], "failed: crashed"),
    ([Event(type="agent.session.expired")], "expired"),
    ([Event(type="agent.session.budget_reached")], "reached its budget"),
    ([Event(type="error", error={"message": "server"})], "reported an error: server"),
    ([Event(type="error", message="overloaded")], "reported an error: overloaded"),
    ([], "closed before the turn ended"),
])
def test_run_that_did_not_complete_raises(ending, reason):
    managed = _agent(FakeSessions([_turn("created"), _text("part"), *ending], _answer()))
    with pytest.raises(OpenAIHostedAgentError, match=reason):
        _run("execute", managed)
    assert _run("execute", managed) == "done"  # the failed run no longer blocks the session


@pytest.mark.parametrize("ending, reason", [
    (Event(type="agent.session.environment.failed", turn_id="main",
           environment=Event(error=Event(message="setup failed"))), "lost its environment: setup failed"),
    (Event(type="error", error=Event(message="server")), "reported an error: server"),
])
def test_run_without_an_answer_is_cancelled(ending, reason):
    sessions = FakeSessions([_turn("created"), ending, _text("never read")])
    with pytest.raises(OpenAIHostedAgentError, match=reason):
        _run("execute", _agent(sessions))
    assert sessions.replies() == [{"type": CANCEL}]


@pytest.mark.parametrize("ending", ["completed", "failed", "cancelled"])
def test_run_ends_when_the_session_is_idle_again(ending):
    def events():
        sessions.status = "in_progress"
        yield from [_turn("created"), _text("one"), _turn(ending), _text("late")]
        sessions.status = "idle"
        yield Event(type="agent.session.idle")
        raise AssertionError("read past the end of the run")

    sessions = FakeSessions(events(), _answer("two"))
    managed = _agent(sessions)
    if ending == "completed":
        assert _run("execute", managed) == "one"
    else:
        with pytest.raises(OpenAIHostedAgentError, match=ending):
            _run("execute", managed)
    assert _run("execute", managed) == "two"
    assert sessions.replies() == []


def test_answer_survives_a_connection_lost_after_the_turn():
    def events():
        yield from _answer()
        raise ConnectionError("reset")

    sessions = FakeSessions(events())
    assert _run("execute", _agent(sessions)) == "done"
    assert sessions.replies() == []


def test_lost_connection_cancels_the_run():
    def events():
        yield _turn("created")
        raise ConnectionError("reset")

    sessions = FakeSessions(events())
    with pytest.raises(ConnectionError):
        _run("execute", _agent(sessions))
    assert sessions.replies() == [{"type": CANCEL}]


def test_stream_logs_a_failed_run(caplog):
    managed = _agent(FakeSessions([_turn("created"), _text("part"), _turn("cancelled")]))
    assert _run("stream", managed) == "part"
    assert "was cancelled" in caplog.text


def test_prompt_is_not_sent_after_execute_timed_out():
    sessions, release = FakeSessions(_answer()), threading.Event()
    managed = _agent(sessions)

    def slow_create(**kwargs):
        assert release.wait(5)
        return Event(id="sess_1")

    sessions.create = slow_create

    async def give_up():
        with pytest.raises(asyncio.TimeoutError):
            await managed.execute("go", timeout=0.01)
        release.set()

    asyncio.run(give_up())  # also waits for the worker thread
    assert sessions.closed.is_set()
    assert sessions.sent == []


def test_cancelled_execute_cancels_the_run():
    called, started = [], threading.Event()

    def events():
        yield _turn("created")
        started.set()
        assert sessions.cancelled.wait(5)
        yield _needs(_function())

    sessions = FakeSessions(events())
    managed = _agent(sessions, on_custom_tool=lambda *args: called.append(args))

    async def give_up():
        task = asyncio.create_task(managed.execute("go"))
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(give_up())
    assert called == []
    assert {event["type"] for event in sessions.replies()} == {CANCEL}


def test_closing_the_stream_cancels_the_run():
    called = []

    def events():
        yield from [_turn("created"), _text("a")]
        assert sessions.cancelled.wait(5)
        yield _needs(_function())

    sessions = FakeSessions(events())
    managed = _agent(sessions, on_custom_tool=lambda *args: called.append(args))

    async def leave():
        stream = managed.stream("go")
        assert await stream.__anext__() == "a"
        await stream.aclose()

    asyncio.run(leave())
    assert sessions.closed.wait(5)
    assert called == []
    assert {event["type"] for event in sessions.replies()} == {CANCEL}


def test_finished_run_is_not_cancelled():
    managed = _agent(FakeSessions(_answer()))
    _run("stream", managed)
    with patch("praisonai.integrations._managed_base.threading.Thread") as thread:
        managed._interrupt_in_background()
        thread.assert_not_called()
        managed._active.add(managed.managed_session_id)
        managed._interrupt_in_background()
        thread.assert_called_once()
