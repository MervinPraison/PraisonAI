"""spawn_subagent(background=True, continue_on_complete=True) (#7671).

A finished background job must resume the spawning agent as a new turn, with
the bounded result as input, bound to the originating chat, and only once.
"""

import threading
from types import SimpleNamespace

from praisonaiagents.agent.tool_execution import _active_turn_cancel
from praisonaiagents.background.job_manager import get_job_manager
from praisonaiagents.gateway.protocols import DeliveryResult
from praisonaiagents.session.context import (
    clear_outbound_messenger,
    clear_session_context,
    get_session_context,
    register_outbound_messenger,
    set_session_context,
)
from praisonaiagents.tools import subagent_tool
from praisonaiagents.tools.subagent_tool import create_subagent_tool


class _Sub:
    def __init__(self, output="build passed"):
        self.output = output

    def chat(self, prompt):
        return self.output


class _Parent:
    def __init__(self, reply="deploying now"):
        self.reply = reply
        self.prompts = []
        self.chat_ids = []
        self.done = threading.Event()

    def chat(self, prompt):
        self.prompts.append(prompt)
        self.chat_ids.append(get_session_context().chat_id)
        self.done.set()
        return self.reply


class _Messenger:
    def __init__(self):
        self.sent = []
        self.lock = threading.Lock()

    async def send(self, target, text, *, media=None):
        with self.lock:
            self.sent.append((target, text))
        return DeliveryResult(ok=True, target=target)

    def list_targets(self):
        return []


def _spawn(parent, sub=None, messenger=None, **kwargs):
    tool = create_subagent_tool(agent_factory=lambda **kw: sub or _Sub())
    turn = _active_turn_cancel.set((parent, None, {"tools": 0}) if parent else None)
    ctx = set_session_context(platform="telegram", chat_id="100", user_id="alice")
    msg = register_outbound_messenger(messenger)
    try:
        return tool["function"](task="run the build", **kwargs)
    finally:
        clear_outbound_messenger(msg)
        clear_session_context(ctx)
        _active_turn_cancel.reset(turn)


def test_requires_background():
    out = _spawn(_Parent(), continue_on_complete=True)
    assert out["success"] is False
    assert "background=True" in out["error"]


def test_requires_an_active_turn():
    out = _spawn(None, background=True, continue_on_complete=True)
    assert out["success"] is False
    assert "active agent turn" in out["error"]


def test_default_does_not_resume_parent():
    parent = _Parent()
    handle = _spawn(parent, background=True)
    get_job_manager().get_result(handle["job_id"], timeout=5)
    assert not parent.done.wait(0.2)
    assert "continue_on_complete" not in handle


def test_completion_resumes_parent_bound_to_origin():
    parent = _Parent()
    messenger = _Messenger()
    handle = _spawn(parent, messenger=messenger, background=True, continue_on_complete=True)
    assert handle["continue_on_complete"] is True
    get_job_manager().get_result(handle["job_id"], timeout=5)

    assert parent.done.wait(5)
    assert len(parent.prompts) == 1
    prompt = parent.prompts[0]
    assert handle["job_id"] in prompt
    assert "completed" in prompt
    assert "run the build" in prompt
    assert "build passed" in prompt
    # The continuation runs bound to the spawning turn's chat.
    assert parent.chat_ids == ["100"]
    for _ in range(100):
        if messenger.sent:
            break
        threading.Event().wait(0.02)
    assert messenger.sent == [("origin", "deploying now")]


def test_deliver_and_continue_both_happen():
    parent = _Parent()
    messenger = _Messenger()
    handle = _spawn(
        parent, messenger=messenger, background=True,
        deliver="origin", continue_on_complete=True,
    )
    jm = get_job_manager()
    jm.get_result(handle["job_id"], timeout=5)
    assert parent.done.wait(5)
    for _ in range(100):
        if len(messenger.sent) == 2 and jm.get_job_info(handle["job_id"]).delivered:
            break
        threading.Event().wait(0.02)
    texts = [t for _, t in messenger.sent]
    assert any("build passed" in t for t in texts)
    assert "deploying now" in texts
    assert jm.get_job_info(handle["job_id"]).delivered is True


def test_failed_job_is_reported_and_result_bounded():
    parent = _Parent()
    on_complete = subagent_tool._continuation_callback(parent, "t", None)
    info = SimpleNamespace(
        job_id="fail-7671", error=None,
        result={"success": False, "error": "x" * 10_000},
    )
    on_complete(info)
    assert parent.done.wait(5)
    prompt = parent.prompts[0]
    assert "failed" in prompt
    assert "[truncated]" in prompt
    assert len(prompt) < subagent_tool._CONTINUATION_MAX_CHARS + 500


def test_refired_completion_starts_only_one_turn():
    parent = _Parent()
    on_complete = subagent_tool._continuation_callback(parent, "t", None)
    info = SimpleNamespace(job_id="dup-7671", error=None, result="ok")
    on_complete(info)
    assert parent.done.wait(5)
    on_complete(info)
    threading.Event().wait(0.2)
    assert len(parent.prompts) == 1


def test_delivery_failure_still_continues_and_propagates():
    parent = _Parent()

    def _fail(info):
        raise RuntimeError("send rejected")

    on_complete = subagent_tool._continuation_callback(parent, "t", _fail)
    info = SimpleNamespace(job_id="deliverfail-7671", error=None, result="ok")
    try:
        on_complete(info)
    except RuntimeError as e:
        assert "send rejected" in str(e)
    else:  # pragma: no cover
        raise AssertionError("delivery failure must keep the job undelivered")
    assert parent.done.wait(5)
