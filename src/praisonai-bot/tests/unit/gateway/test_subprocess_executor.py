"""``gateway.executor: {kind: subprocess}`` kills a stuck turn alone (#8580)."""

import asyncio
import json
import os
import sys

import pytest

from praisonaiagents.agent.interrupt import InterruptController
from praisonaiagents.gateway import (
    GatewayConfig, GatewayMessage, InProcessTurnExecutor, SessionConfig, WorkerWedgedError,
)
from praisonaiagents.permissions.user_rules import set_user_permissions
from praisonai_bot.gateway import subprocess_executor
from praisonai_bot.gateway.server import GatewaySession, WebSocketGateway, _turn_error_payload
from praisonai_bot.gateway.subprocess_executor import SubprocessTurnExecutor

posix = pytest.mark.skipif(os.name != "posix", reason="needs process groups")

ECHO = """
import json, sys
print(json.dumps({"ok": True, "result": json.load(sys.stdin)}))
"""
TELL_HISTORY = """
import json, sys
history = json.load(sys.stdin)["history"]
print(json.dumps({"ok": True, "result": "re:" + "|".join(m["content"] for m in history)}))
"""
# Answers "quick". Any other content is the file for its process ids, and it hangs.
HANG = """
import json, os, subprocess, sys, time
content = json.load(sys.stdin)["content"]
if content == "quick":
    print(json.dumps({"ok": True, "result": "answer"}))
    sys.exit()
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
with open(content + ".new", "w") as file:
    file.write(f"{os.getpid()} {child.pid}")
os.rename(content + ".new", content)
time.sleep(60)
"""
# The real worker with an agent that asks no model.
REAL = """
import json, os, subprocess, sys
import praisonaiagents

class Agent:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    async def arun(self, content):
        from praisonaiagents.approval import get_approval_registry
        from praisonaiagents.permissions.user_rules import get_user_permissions
        spent = self._total_cost
        self._total_cost += 0.25
        print("printed")
        os.write(1, b'{"ok": false, "error": "written"}')
        subprocess.run([sys.executable, "-c", "print('from a child')"], check=True)
        if content == "fail":
            raise ValueError("no answer")
        if content == "budget":
            from praisonaiagents.errors import BudgetExceededError
            raise BudgetExceededError("spent", budget_type="cost", limit=1.0, used=2.0)
        if content == "rate limit":
            error = RuntimeError("Rate limit reached (429)")
            error.retry_after = 77
            raise error
        decision = await get_approval_registry().approve_async("a", "some_tool", {}, force=True)
        memory = None
        if sys.platform == "linux":
            import resource
            memory = resource.getrlimit(resource.RLIMIT_AS)[0]
        from praisonaiagents.session.context import get_session_context
        return {"session": get_session_context().session_id, "content": content, "history": self.chat_history, "model": self.kwargs["model"],
                "approved": decision.approved, "memory": memory, "spent": spent,
                "permissions": get_user_permissions(),
                "auto_approve": os.environ["PRAISONAI_AUTO_APPROVE"]}

praisonaiagents.Agent = Agent
from praisonai_bot.gateway._turn_worker import main
main()
"""


@pytest.fixture(autouse=True)
def _own_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "x" * 32)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(path for path in sys.path if path))
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def gateway(tmp_path):
    def make(script, limits=None):
        path = tmp_path / "worker.py"
        path.write_text(script)
        gw = WebSocketGateway(config=GatewayConfig(session_config=SessionConfig(persist=False)))
        gw._loaded_config = {
            "agents": {"a": {"instructions": "hi", "api_key": "sk-secret"}},
            "provider": {"model": "some-model"},
        }
        gw._executor = SubprocessTurnExecutor(lambda: gw._loaded_config)
        gw._executor._command = lambda: [sys.executable, str(path)]
        gw.config.executor_limits = limits
        return gw

    return make


def _session(sid="s1", agent_id="a", messages=()):
    session = GatewaySession(_session_id=sid, _agent_id=agent_id)
    for sender, content in messages:
        session.add_message(GatewayMessage(content=content, sender_id=sender, session_id=sid))
    return session


async def _drive(gw, session, content, agent=None):
    return await gw._drive_turn(session, agent, content, InterruptController(), 0.0)


def _request(content):
    return {"session_id": "s1", "agent_id": "a", "content": str(content), "history": []}


async def _process_ids(path):
    for _ in range(3000):
        if path.exists():
            return [int(pid) for pid in path.read_text().split()]
        await asyncio.sleep(0.01)
    raise AssertionError("the worker did not start")


async def _assert_gone(pids, is_gone):
    for _ in range(500):
        if all(map(is_gone, pids)):
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"still running: {pids}")


@pytest.fixture
def user_permissions():
    rules = {"read:*.pem": "deny"}
    previous = set_user_permissions(rules)
    yield rules
    set_user_permissions(previous)


async def test_worker_returns_the_result_despite_prints(gateway, monkeypatch, user_permissions):
    monkeypatch.setenv("PRAISONAI_AUTO_APPROVE", "true")
    gw = gateway(REAL, {"memory_mb": 65536})
    session = _session(messages=[("client", "one"), ("a", "two"), ("client", "three")])
    result = await _drive(gw, session, "three")
    assert result == {
        "session": "s1",
        "content": "three",
        "history": [{"role": "user", "content": "one"}, {"role": "assistant", "content": "two"}],
        "model": "some-model",
        "approved": False,
        "memory": 65536 * 1024 * 1024 if sys.platform == "linux" else None,
        "spent": 0.0,
        "permissions": user_permissions,
        "auto_approve": "false",  # present, so that a .env file cannot set it again
    }


async def test_error_of_the_turn_is_raised_and_its_cost_counts(gateway):
    gw = gateway(REAL)
    with pytest.raises(RuntimeError, match="^no answer$"):
        await _drive(gw, _session(), "fail")
    assert (await _drive(gw, _session("s2"), "hi"))["spent"] == 0.25


async def test_default_command_starts_the_worker(gateway):
    gw = gateway("")
    gw._loaded_config["agents"]["a"]["max_steps"] = -1  # refused before an agent is built
    gw._executor = SubprocessTurnExecutor(lambda: gw._loaded_config)
    with pytest.raises(RuntimeError, match="agents.a"):
        await _drive(gw, _session(), "hi")


@pytest.mark.parametrize("content, expected", [
    ("budget", {"code": "billing", "retryable": False, "retry_after_seconds": None,
                "message": "The agent has reached its budget."}),
    ("rate limit", {"code": "rate_limit", "retryable": True, "retry_after_seconds": 77}),
])
async def test_client_gets_the_details_of_the_error(gateway, content, expected):
    with pytest.raises(RuntimeError) as caught:
        await _drive(gateway(REAL), _session(), content)
    payload = _turn_error_payload(caught.value)
    assert {key: payload[key] for key in expected} == expected


async def test_settings_of_the_gateway_reach_the_worker(gateway, user_permissions):
    gw = gateway(ECHO)
    hooks = [{"command": "true", "events": ["session_end"]}]
    gw._loaded_config.update(
        gateway={"durable_runs": True, "hooks_outbound": hooks},
        guardrails={"registry": {"g": {"description": "Be polite"}}},
        mcp_servers={"files": {"command": "files-server"}},
    )
    result = await gw._drive_turn(
        _session(), None, "hi", InterruptController(), 0.0, attachments=["/tmp/a.pdf"],
    )
    assert result["durable_runs"] is True
    assert result["hooks_outbound"] == hooks
    assert result["guardrails"] == {"g": {"description": "Be polite"}}
    assert result["mcp_servers"] == {"files": {"command": "files-server"}}
    assert result["permissions"] == user_permissions
    assert result["attachments"] == ["/tmp/a.pdf"]


@posix
async def test_wall_seconds_ends_the_stuck_turn_alone(gateway, tmp_path, is_gone):
    gw = gateway(HANG, {"wall_seconds": 8})
    stuck = asyncio.create_task(_drive(gw, _session("s1"), str(tmp_path / "pids")))
    pids = await _process_ids(tmp_path / "pids")
    gw.config.executor_limits = None
    assert await _drive(gw, _session("s2"), "quick") == "answer"
    assert not stuck.done()

    result = await stuck
    assert result.outcome_status == "error" and "wedged" in result
    assert result.error["retryable"] is False  # its tools may have run
    await _assert_gone(pids, is_gone)
    assert (await gw._executor.place("s1")).epoch == 1
    assert (await gw._executor.place("s2")).epoch == 0
    assert await _drive(gw, _session("s1"), "quick") == "answer"


@pytest.mark.parametrize("script, reason", [
    ("import os; os._exit(3)", "exit code 3"),
    ("print('no result')", "without a result"),
    ("print('[]')", "without a result"),
])
async def test_worker_without_a_result_is_wedged(gateway, script, reason):
    with pytest.raises(WorkerWedgedError, match=reason):
        await gateway(script)._executor.run_request(_request("hi"))


@posix
@pytest.mark.parametrize("how, error", [
    ("token", InterruptedError), ("task", asyncio.CancelledError),
])
async def test_cancel_kills_the_worker(gateway, tmp_path, is_gone, how, error):
    token = InterruptController()
    turn = asyncio.create_task(gateway(HANG)._executor.run_request(
        _request(tmp_path / "pids"), cancel_token=token,
    ))
    pids = await _process_ids(tmp_path / "pids")
    if how == "token":
        token.request("user")
    else:
        turn.cancel()
    with pytest.raises(error):
        await asyncio.wait_for(turn, 10)
    await _assert_gone(pids, is_gone)


async def test_keys_are_only_in_stdin(gateway, monkeypatch, caplog):
    calls, start = [], asyncio.create_subprocess_exec

    async def record(*args, **kwargs):
        calls.append((args, kwargs))
        return await start(*args, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", record)
    caplog.set_level("DEBUG")
    result = await _drive(gateway(ECHO), _session(), "hi")
    assert result["agent"]["api_key"] == "sk-secret"
    assert len(calls) == 1 and "sk-secret" not in repr(calls)
    assert "sk-secret" not in caplog.text


async def test_history_reaches_the_worker_in_order(gateway):
    session = _session(messages=[
        ("client", "one"), ("a", "two"), ("user", "three"), ("assistant", "four"), ("client", "now"),
    ])
    result = await _drive(gateway(ECHO), session, "now")
    assert [(m["role"], m["content"]) for m in result["history"]] == [
        ("user", "one"), ("assistant", "two"), ("user", "three"), ("assistant", "four"),
    ]
    assert result["content"] == "now"


async def test_history_leaves_out_messages_that_are_still_queued(gateway):
    gw = gateway(TELL_HISTORY)
    gw._agents["a"] = object()
    frames = asyncio.Queue()

    class _Socket:
        async def send_json(self, frame):
            frames.put_nowait(dict(frame))

    gw._clients["c"] = _Socket()
    await gw._handle_client_message("c", {"type": "hello", "agent_id": "a"})
    for content in ("one", "same", "same"):
        await gw._handle_client_message("c", {"type": "message", "content": content})
    answers = []
    while len(answers) < 3:
        frame = await asyncio.wait_for(frames.get(), 30)
        if frame.get("status") == "final":
            answers.append(frame["content"])
    assert answers[:2] == ["re:", "re:one|re:"]
    assert answers[2] == "re:one|re:|same|re:one|re:"


async def test_history_of_a_queue_restored_after_a_restart(gateway):
    session = _session(messages=[("client", "one"), ("client", "two")])
    await session.queue_message("one")
    await session.queue_message("two")
    session = GatewaySession.from_dict(json.loads(json.dumps(session.to_dict())))
    await gateway(TELL_HISTORY)._run_session_queue(session, None, None)
    answers = [m.content for m in session.get_messages() if m.sender_id == "a"]
    assert answers == ["re:", "re:one|re:"]


async def test_agent_outside_the_config_runs_in_process(gateway, monkeypatch):
    class _Agent:
        async def arun(self, content, cancel_token=None):
            return f"here:{content}"

    warnings = []
    monkeypatch.setattr(subprocess_executor.logger, "warning", lambda *args: warnings.append(args))
    gw = gateway("raise SystemExit('must not start')")
    for _ in range(2):
        assert await _drive(gw, _session(agent_id="python"), "hi", _Agent()) == "here:hi"
    assert len(warnings) == 1 and "python" in warnings[0]


def _load(executor):
    return WebSocketGateway.load_gateway_config({
        "agents": {"a": {"instructions": "hi"}},
        "channels": {"telegram": {"token": "t", "allowed_users": ["1"]}},
        "gateway": {"executor": executor},
    })["gateway"]


def test_yaml_selects_the_executor():
    gw = WebSocketGateway()
    gw._apply_gateway_section({})
    assert type(gw._executor) is InProcessTurnExecutor
    gw._apply_gateway_section(_load({"kind": "in_process"}))
    assert type(gw._executor) is InProcessTurnExecutor
    # A value from an environment variable is a string.
    limits = {"wall_seconds": "30", "memory_mb": 4096}
    gw._apply_gateway_section(_load({"kind": "subprocess", "limits": limits}))
    assert type(gw._executor) is SubprocessTurnExecutor
    assert gw.config.executor_limits == {"wall_seconds": 30.0, "memory_mb": 4096}


def test_executor_given_in_python_wins():
    mine = InProcessTurnExecutor()
    gw = WebSocketGateway(config=GatewayConfig(executor=mine))
    gw._apply_gateway_section(_load({"kind": "subprocess"}))
    assert gw._executor is mine


@pytest.mark.parametrize("executor", [
    "subprocess",
    {"kind": "container"},
    {"limits": {"wall_seconds": 5}},
    {"kind": "subprocess", "limit": {}},
    {"kind": "subprocess", "limits": {"cpu": 1}},
    {"kind": "subprocess", "limits": {"wall_seconds": 0}},
    {"kind": "subprocess", "limits": {"wall_seconds": float("inf")}},
    {"kind": "subprocess", "limits": {"memory_mb": -1}},
])
def test_invalid_values_are_rejected(executor):
    with pytest.raises(ValueError):
        _load(executor)
