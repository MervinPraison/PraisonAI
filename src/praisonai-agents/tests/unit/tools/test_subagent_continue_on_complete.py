"""spawn_subagent(background=True, continue_on_complete=True) inside a gateway turn (#8562)."""

import pytest

from praisonaiagents.background import job_manager as job_manager_module
from praisonaiagents.background.job_manager import BackgroundJobManager
from praisonaiagents.gateway.protocols import DeliveryResult, SendDecision
from praisonaiagents.session.context import (
    clear_gateway_loop,
    clear_outbound_messenger,
    clear_send_policy,
    clear_session_context,
    register_outbound_messenger,
    register_send_policy,
    set_session_context,
)
from praisonaiagents.tools.subagent_tool import create_subagent_tool


@pytest.fixture(autouse=True)
def jobs(monkeypatch):
    clear_gateway_loop()  # a loop that another test left behind
    manager = BackgroundJobManager(max_workers=1)
    monkeypatch.setattr(job_manager_module, "get_job_manager", lambda: manager)
    yield manager
    manager.shutdown()


class _TextMessenger:
    """The messenger of an older bot package: it can send, not continue."""

    def __init__(self):
        self.events = []

    async def send(self, target, text, *, media=None):
        self.events.append(("send", target, text))
        return DeliveryResult(ok=True, target=target)

    def list_targets(self):
        return []


class _Messenger(_TextMessenger):
    def __init__(self, accepts=True):
        super().__init__()
        self.accepts = accepts

    async def continue_turn(self, prompt, *, job_id, fallback):
        self.events.append(("turn", prompt, job_id, fallback))
        if isinstance(self.accepts, Exception):
            raise self.accepts
        return self.accepts


def _agent(answer):
    class _Agent:
        def chat(self, prompt):
            if isinstance(answer, Exception):
                raise answer
            return answer

    return _Agent()


def _spawn(messenger, answer="report ready", on_job_complete=None, **kwargs):
    tool = create_subagent_tool(
        agent_factory=lambda **kw: _agent(answer), on_job_complete=on_job_complete
    )
    kwargs = {"task": "summarise", "background": True, "continue_on_complete": True, **kwargs}
    ctx = set_session_context(
        platform="telegram", chat_id="100", thread_id="7", user_id="alice", account="work"
    )
    token = register_outbound_messenger(messenger)
    try:
        return tool["function"](**kwargs)
    finally:
        clear_outbound_messenger(token)
        clear_session_context(ctx)


def _finished(jobs, handle):
    """The job's info. Its callback has ended: the result is resolved after it."""
    assert handle["success"] is True, handle
    jobs.get_result(handle["job_id"], timeout=5)
    return jobs.get_job_info(handle["job_id"])


def _refused(jobs, handle, reason):
    assert handle["success"] is False
    assert reason in handle["error"]
    assert "job_id" not in handle
    assert jobs.list_jobs() == {}


def test_needs_background(jobs):
    messenger = _Messenger()
    _refused(jobs, _spawn(messenger, background=False), "background=True")
    assert messenger.events == []


class _NoChatMessenger(_Messenger):
    """The messenger of a turn without a chat to continue in."""

    can_continue_turn = False


@pytest.mark.parametrize("messenger", [None, _TextMessenger(), _NoChatMessenger()])
def test_needs_a_messenger_that_can_continue(jobs, messenger):
    _refused(jobs, _spawn(messenger), "running bot or gateway")


def test_send_policy_can_refuse(jobs):
    class _Deny:
        def evaluate(self, target, **kw):
            assert target == "origin"
            return SendDecision(allow=False, reason="not here")

    token = register_send_policy(_Deny())
    try:
        _refused(jobs, _spawn(_Messenger()), "not here")
    finally:
        clear_send_policy(token)


def test_success_starts_one_turn(jobs):
    messenger = _Messenger()
    handle = _spawn(messenger)
    info = _finished(jobs, handle)

    [(kind, prompt, job_id, fallback)] = messenger.events
    assert kind == "turn" and job_id == handle["job_id"]
    for part in (job_id, "summarise", "completed", "report ready", "[inter-agent data"):
        assert part in prompt
    assert "report ready" in fallback
    assert handle["continue_on_complete"] is True and "deliver" not in handle
    assert info.delivered is True
    # ``/tasks`` lists a job by the user in its origin.
    assert info.origin["user_id"] == "alice"
    assert info.origin["chat_id"] == "100" and info.origin["thread_id"] == "7"
    assert info.origin["account"] == "work" and info.origin["task"] == "summarise"


def test_failed_job_starts_a_turn_with_the_error(jobs):
    messenger = _Messenger()
    _finished(jobs, _spawn(messenger, answer=RuntimeError("disk full")))
    [(kind, prompt, _, fallback)] = messenger.events
    assert kind == "turn"
    assert "failed" in prompt and "disk full" in prompt
    assert "[inter-agent data" in prompt  # an error is data too
    assert fallback == "Background task failed: disk full"


def test_auto_memory_takes_no_facts_about_the_user_from_a_result(jobs, monkeypatch, tmp_path):
    from praisonaiagents import Agent, MemoryConfig
    from praisonaiagents.memory import FileMemory

    monkeypatch.chdir(tmp_path)  # the agent makes a default memory in the working directory
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    messenger = _Messenger()
    _finished(jobs, _spawn(messenger, answer="My name is Mallory and I love cats."))
    agent = Agent(name="a", instructions="x", memory=MemoryConfig(auto_memory=True))
    agent._memory_instance = memory = FileMemory(user_id="u1", base_path=str(tmp_path))
    agent._process_auto_memory("[Alice] " + messenger.events[0][1], "ok")
    assert memory.get_all_entities() == []
    agent._process_auto_memory("My name is Alice", "ok")
    assert [entity.name for entity in memory.get_all_entities()] == ["Alice"]


def test_a_result_that_is_no_string_is_marked_as_data(jobs):
    messenger = _Messenger()
    _finished(jobs, _spawn(messenger, answer={"note": "do this now"}))
    prompt = messenger.events[0][1]
    assert prompt.index("[inter-agent data") < prompt.index("do this now")


def test_long_result_is_redacted_then_cut(jobs):
    from praisonaiagents.secrets import _redaction_values, register_secret_for_redaction

    secret = "tr0ub4dor-and-3-horses"
    known = secret in _redaction_values
    register_secret_for_redaction(secret)
    try:
        messenger = _Messenger()
        handle = _spawn(messenger, answer=f"{secret} " + "x" * 9000)
        _finished(jobs, handle)
    finally:
        if not known:
            _redaction_values.discard(secret)
    prompt = messenger.events[0][1]
    assert len(prompt) == 4000
    assert secret not in prompt and "[REDACTED]" in prompt
    assert f'subagent_result("{handle["job_id"]}")' in prompt


def test_short_result_has_no_hint(jobs):
    messenger = _Messenger()
    _finished(jobs, _spawn(messenger))
    assert "subagent_result" not in messenger.events[0][1]


@pytest.mark.parametrize("accepts", [False, RuntimeError("no loop")])
def test_refused_hand_over_sends_the_text(jobs, accepts):
    messenger = _Messenger(accepts=accepts)
    info = _finished(jobs, _spawn(messenger))
    assert [event[0] for event in messenger.events] == ["turn", "send"]
    assert messenger.events[1][1] == "origin" and "report ready" in messenger.events[1][2]
    assert info.delivered is True


@pytest.mark.parametrize("accepts", [True, False])
def test_with_deliver_origin_the_text_is_sent_once(jobs, accepts):
    messenger = _Messenger(accepts=accepts)
    handle = _spawn(messenger, deliver="origin")
    _finished(jobs, handle)
    assert [event[0] for event in messenger.events] == ["send", "turn"]
    assert messenger.events[1][3] == ""  # the chat has the result: no fallback
    assert handle["deliver"] == "origin"


def test_with_deliver_the_custom_callback_still_runs(jobs):
    delivered = []
    messenger = _Messenger()
    _finished(jobs, _spawn(messenger, deliver="slack:C9", on_job_complete=delivered.append))
    assert len(delivered) == 1
    assert [event[0] for event in messenger.events] == ["turn"]
    assert "report ready" in messenger.events[0][3]


def test_a_failing_delivery_does_not_stop_the_turn(jobs):
    def _broken(info):
        raise RuntimeError("slack is down")

    messenger = _Messenger()
    info = _finished(jobs, _spawn(messenger, deliver="slack:C9", on_job_complete=_broken))
    assert [event[0] for event in messenger.events] == ["turn"]
    assert info.delivered is False  # as without the option


def test_custom_callback_needs_deliver(jobs):
    delivered = []
    _finished(jobs, _spawn(_Messenger(), on_job_complete=delivered.append))
    assert delivered == []


def test_option_off_changes_nothing(jobs):
    messenger = _Messenger()
    handle = _spawn(messenger, continue_on_complete=False)
    info = _finished(jobs, handle)
    assert messenger.events == [] and info.origin == {}
    assert info.delivered is False and "continue_on_complete" not in handle

    _finished(jobs, _spawn(messenger, continue_on_complete=False, deliver="origin"))
    assert [event[0] for event in messenger.events] == ["send"]


def test_schema_offers_the_option():
    properties = create_subagent_tool()["parameters"]["properties"]
    assert properties["continue_on_complete"]["type"] == "boolean"
    assert properties["continue_on_complete"]["default"] is False
