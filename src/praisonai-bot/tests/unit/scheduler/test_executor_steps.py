"""The steps around a scheduled run: record a failure, ask the pre-run check, deliver.

Each test reads one log of every outside call, so the order and the arguments
are fixed together with the returned ``JobResult``.

The clock is fake. The work before a failure takes 5 s and everything after it
takes 100 s more, so a ``duration`` of 5 was taken before the run was recorded.
"""

import asyncio
import logging
import time
from types import SimpleNamespace

import pytest

from praisonaiagents.scheduler.models import DeliveryTarget, Schedule, ScheduleJob
from praisonai_bot import _code_bridge
from praisonai_bot.scheduler import executor as executor_module
from praisonai_bot.scheduler.executor import JobResult, ScheduledAgentExecutor

RUN_KEY = "j1:500.0"
NOTICE = "⚠️ Scheduled job 'brief' failed: "
HELD = 9_999.0


class World:
    """The runner, the callbacks, the audit, the policy, the store and the chat of one run."""

    def __init__(self, monkeypatch):
        self.log = []
        self.now = 1_000.0
        self.scan_reason = None
        self.answer = True  # what the delivery function returns, or raises
        self.state = None  # per-job state; ``None`` is a store without it
        self.idle = []  # answers of the session check, ``True`` once used up
        self.handler = lambda job: None
        monkeypatch.setattr(executor_module, "time", SimpleNamespace(
            time=lambda: self.now, monotonic=time.monotonic, sleep=time.sleep,
            time_ns=time.time_ns, strftime=time.strftime, localtime=time.localtime,
        ))

    def work(self):
        self.now += 5

    def add(self, *entry):
        self.log.append(entry)
        self.now += 100

    # runner and state store
    def mark_run(self, job, **kwargs):
        self.add("mark_run", kwargs)

    def get_state(self, job_id):
        return dict(self.state)

    def set_state(self, job_id, state):
        self.add("set_state", state)

    # run policy
    audit_dir = None
    deliver_on_failure = True
    hold_on_rate_limit = False

    def scan_prompt(self, text):
        self.work()
        return SimpleNamespace(ok=self.scan_reason is None, reason=self.scan_reason)

    def filter_tools(self, tools):
        return [t for t in tools if t != "danger"]

    async def deliver(self, delivery, text, authored_by="agent", run_key=None):
        self.add("deliver", delivery.channel_id, text, authored_by, run_key)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    def executor(self, resolve=lambda agent_id: None, **kwargs):
        runner = SimpleNamespace(mark_run=self.mark_run)
        if self.state is not None:
            runner._store = self
        ex = ScheduledAgentExecutor(
            runner,
            resolve,
            delivery_handler=self.deliver,
            on_success=lambda job, text: self.add("on_success", text),
            on_failure=lambda job, err: self.add("on_failure", err),
            run_policy=self,
            **kwargs,
        )

        def audit(job, result):
            self.add("audit", result.status, result.error, result.result, result.delivered)

        ex._audit_output = audit

        def session_is_idle(job):
            self.log.append(("idle?",))
            return self.idle.pop(0) if self.idle else True

        ex._session_is_idle = session_is_idle
        return ex


class Agent:
    def __init__(self, world, reply="done"):
        self.world, self.reply = world, reply
        self._tools, self._llm = ["lookup", "danger"], "default"

    @property
    def tools(self):
        return self._tools

    @tools.setter
    def tools(self, value):
        self._tools = value
        self.world.log.append(("tools", value))

    @property
    def llm(self):
        return self._llm

    @llm.setter
    def llm(self, value):
        self._llm = value
        self.world.log.append(("llm", value))

    def chat(self, message, **kwargs):
        self.world.work()
        self.world.log.append(("chat", message, kwargs))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


@pytest.fixture
def world(monkeypatch):
    return World(monkeypatch)


def _job(**fields):
    fields.setdefault("message", "go")
    fields.setdefault("delivery", DeliveryTarget(channel="telegram", channel_id="7"))
    return ScheduleJob(
        id="j1", name="brief", schedule=Schedule(kind="every", every_seconds=60),
        last_run_at=500.0, **fields,
    )


def _run(executor, job):
    result = asyncio.run(executor._execute_one(job))
    assert result.job is job
    return result


def _backend(world, monkeypatch, *, reply="done", error=None, raises=None):
    """Give the CLI backend seam a backend that answers ``reply``."""

    async def execute(message, **kwargs):
        world.work()
        world.log.append(("execute", message))
        if raises is not None:
            raise raises
        return SimpleNamespace(content=reply, error=error)

    module = SimpleNamespace(
        resolve_cli_backend_config=lambda spec: SimpleNamespace(execute=execute),
    )
    monkeypatch.setattr(_code_bridge, "import_code_module", lambda name: module)


def _command(executor, world, output="out", code=0, raises=None):
    def run_command(command, timeout):
        world.work()
        world.log.append(("command", command))
        if raises is not None:
            raise raises
        return output, code

    executor._run_command = run_command


# ── failures ─────────────────────────────────────────────────────────


def _failed(err, duration, *, notice=None, sent=True, delivery_error=None):
    """The calls that record a failure, and the result that comes back."""
    calls = [
        ("mark_run", {"status": "failed", "error": err, "duration": duration}),
        ("on_failure", err),
        ("audit", "failed", err, None, False),
        ("deliver", "7", notice or NOTICE + err, "external", None),
    ]
    result = dict(status="failed", error=err, duration=duration, delivered=sent,
                  delivery_error=delivery_error)
    return calls, result


def _check(world, result, job, before, err, duration, after=(), **expected):
    calls, fields = _failed(err, duration, **expected)
    assert world.log == [*before, *calls, *after]
    assert result == JobResult(job=job, **fields)


def test_command_and_backend_together(world):
    job = _job(command="df", backend="x")
    result = _run(world.executor(), job)
    err = ("Job configures both 'command' and 'backend'; exactly one "
           "model-free action is allowed. Remove one and re-save.")
    _check(world, result, job, [], err, 0)


def test_tool_limits_with_a_backend(world):
    job = _job(backend="x", tool_policy={"deny_tools": ["a"]})
    result = _run(world.executor(), job)
    err = ("CLI backend 'x' cannot apply the job's tool limits ('tool_policy'). "
           "Remove 'backend' so that an agent runs the job, or create it outside of a limited chat.")
    _check(world, result, job, [("idle?",)], err, 0)


def test_agent_cannot_be_resolved(world):
    def resolve(agent_id):
        world.work()
        raise ValueError("broken")

    job = _job()
    result = _run(world.executor(resolve), job)
    _check(world, result, job, [("idle?",)], "Agent resolution failed: broken", 5)


def test_no_agent_for_the_id(world):
    def resolve(agent_id):
        world.work()

    job = _job(agent_id="nobody")
    result = _run(world.executor(resolve), job)
    _check(world, result, job, [("idle?",)], "No agent found for agent_id='nobody'", 5)


def test_model_changed(world):
    def resolve(agent_id):
        world.work()
        return SimpleNamespace(model="new")

    job = _job(model="old")
    result = _run(world.executor(resolve), job)
    _check(world, result, job, [("idle?",)],
           "model drift: pinned ?/old, resolver now ?/new", 5)


def test_agent_job_blocked_by_the_run_policy(world):
    world.scan_reason = "injection"
    agent = Agent(world)
    job = _job()
    result = _run(world.executor(lambda _: agent), job)
    _check(world, result, job, [("idle?",)], "Blocked by run policy: injection", 5)


@pytest.mark.parametrize("held", [False, True])
def test_agent_turn_raised(world, held):
    """The report goes out before the agent gets its tools and its model back."""
    agent = Agent(world, RuntimeError("boom"))
    agent.model = "m1"
    job = _job(model="m1")
    executor = world.executor(lambda _: agent)
    notice = None
    if held:
        executor._maybe_hold_on_rate_limit = lambda job, error: HELD
        when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(HELD))
        notice = f"⏸️ Scheduled job 'brief' held until {when} (provider rate-limited): boom"
    result = _run(executor, job)
    before = [
        ("idle?",), ("llm", "m1"), ("tools", ["lookup"]),
        ("chat", "go", {"session_id": "cron_j1"}),
    ]
    after = [("tools", ["lookup", "danger"]), ("llm", "default")]
    _check(world, result, job, before, "boom", 10, after, notice=notice)  # scan 5 s, chat 5 s


def test_backend_job_blocked_by_the_run_policy(world):
    world.scan_reason = "injection"
    job = _job(backend="x")
    result = _run(world.executor(), job)
    _check(world, result, job, [("idle?",)], "Blocked by run policy: injection", 5)


def test_backend_not_available(world, monkeypatch):
    def missing(name):
        world.work()
        raise ImportError("gone")

    monkeypatch.setattr(_code_bridge, "import_code_module", missing)
    job = _job(backend="x")
    result = _run(world.executor(), job)
    err = ("CLI backend 'x' unavailable: gone. Backend jobs require the praisonai-code "
           "package (pip install praisonai-code).")
    _check(world, result, job, [("idle?",)], err, 10)  # scan 5 s, import 5 s


@pytest.mark.parametrize("raises, err", [
    (asyncio.TimeoutError(), "backend turn timed out after 330s"),
    (OSError("no binary"), "backend turn failed to launch: no binary"),
])
def test_backend_turn_did_not_finish(world, monkeypatch, raises, err):
    _backend(world, monkeypatch, raises=raises)
    job = _job(backend="x")
    result = _run(world.executor(), job)
    _check(world, result, job, [("idle?",), ("execute", "go")], err, 10)


def test_command_did_not_launch(world):
    job = _job(command="df", message="")
    executor = world.executor()
    _command(executor, world, raises=OSError("no shell"))
    result = _run(executor, job)
    _check(world, result, job, [("command", "df")], "command failed to launch: no shell", 5)


@pytest.mark.parametrize("answer, sent, error", [
    (False, False, "failure-summary delivery to telegram:7 did not complete"),
    (RuntimeError("offline"), False, "offline"),
])
def test_failure_notice_not_delivered(world, answer, sent, error):
    world.answer = answer
    job = _job()
    result = _run(world.executor(), job)
    _check(world, result, job, [("idle?",)], "No agent found for agent_id=None", 0,
           sent=sent, delivery_error=error)


# ── pre-run check ────────────────────────────────────────────────────

PATHS = ("agent", "backend")


def _gate(world, decision, *, takes_state):
    def answer(*state):
        world.work()
        world.log.append(("gate", *state))
        if isinstance(decision, Exception):
            raise decision
        return decision

    if takes_state:
        class Gate:
            def should_run(self, job, *, state):
                return answer(dict(state))
    else:
        class Gate:
            def should_run(self, job):
                return answer()
    return Gate()


def _gated(world, monkeypatch, path, decision, *, takes_state=True, state=None, error=None):
    world.state = {"cursor": 1} if state is None else state
    gate = _gate(world, decision, takes_state=takes_state)
    agent = Agent(world, RuntimeError(error) if error else "done")
    _backend(world, monkeypatch, error=error)
    executor = world.executor(lambda _: agent, condition_resolver=lambda job: gate)
    world.deliver_on_failure = False  # the failed turn of one test reports nothing
    job = _job(delivery=None, **({"backend": "x"} if path == "backend" else {}))
    return _run(executor, job), job


def _calls(world, *names):
    return [entry for entry in world.log if entry[0] in names]


def _turn(world, path):
    (entry,) = _calls(world, "chat" if path == "agent" else "execute")
    return entry[1]


@pytest.mark.parametrize("takes_state", [True, False])
@pytest.mark.parametrize("path", PATHS)
def test_gate_says_go(world, monkeypatch, path, takes_state):
    decision = SimpleNamespace(run=True, context="three new", state_updates={"cursor": 2})
    result, job = _gated(world, monkeypatch, path, decision, takes_state=takes_state,
                         state={"cursor": 1, "k": "v"})
    assert result.status == "succeeded"
    gate = ("gate", {"cursor": 1, "k": "v"}) if takes_state else ("gate",)
    names = [entry[0] for entry in world.log if entry[0] not in ("tools", "llm")]
    turn = "chat" if path == "agent" else "execute"
    assert names[:4] == ["idle?", "gate", "idle?", turn]
    assert _calls(world, "gate") == [gate]
    # The agent path adds the merged state to the prompt; the backend path adds none.
    notepad = "Notepad (state since last run):\ncursor=2\nk=v\n\n" if path == "agent" else ""
    assert _turn(world, path) == f"{notepad}go\n\nthree new"
    assert _calls(world, "set_state") == [("set_state", {"cursor": 2, "k": "v"})]


@pytest.mark.parametrize("path", PATHS)
def test_gate_says_go_but_the_turn_fails(world, monkeypatch, path):
    decision = SimpleNamespace(run=True, context=None, state_updates={"cursor": 2})
    result, _ = _gated(world, monkeypatch, path, decision, error="boom")
    assert result.status == "failed"
    assert _calls(world, "set_state") == []


@pytest.mark.parametrize("takes_state", [True, False])
@pytest.mark.parametrize("no_change, status", [(False, "skipped"), (True, "no_change")])
@pytest.mark.parametrize("path", PATHS)
def test_gate_skips(world, monkeypatch, caplog, path, no_change, status, takes_state):
    caplog.set_level(logging.INFO, logger=executor_module.__name__)
    decision = SimpleNamespace(run=False, reason="quiet", no_change=no_change,
                               state_updates={"seen": "abc"})
    result, job = _gated(world, monkeypatch, path, decision, takes_state=takes_state)
    gate = ("gate", {"cursor": 1}) if takes_state else ("gate",)
    assert world.log == [
        ("idle?",), gate, ("idle?",),
        ("set_state", {"cursor": 1, "seen": "abc"}),
        # The state is saved before the duration is taken: 5 s of check, 100 s of save.
        ("mark_run", {"status": status, "error": "quiet", "duration": 105}),
    ]
    assert result == JobResult(job=job, status=status, error="quiet", duration=105)
    label = "Job" if path == "agent" else "Backend job"
    assert f"{label} 'j1' skipped by pre-run gate: quiet" in caplog.messages


@pytest.mark.parametrize("path", PATHS)
def test_gate_skips_without_a_reason(world, monkeypatch, path):
    result, _ = _gated(world, monkeypatch, path, SimpleNamespace(run=False))
    assert result.error == "pre-run gate: nothing to do"
    assert _calls(world, "set_state") == []


@pytest.mark.parametrize("path", PATHS)
def test_gate_raises(world, monkeypatch, caplog, path):
    result, _ = _gated(world, monkeypatch, path, OSError("no script"))
    assert result.status == "succeeded"
    assert _turn(world, path).endswith("go")
    assert _calls(world, "set_state") == []
    label = "job" if path == "agent" else "backend job"
    assert f"Pre-run gate raised for {label} 'j1': no script; running anyway" in caplog.messages


@pytest.mark.parametrize("decision", [
    SimpleNamespace(run=True, context="c", state_updates={"cursor": 2}),
    SimpleNamespace(run=False, reason="quiet", state_updates={"cursor": 2}),
    OSError("no script"),
])
@pytest.mark.parametrize("path", PATHS)
def test_session_became_busy_during_the_gate(world, monkeypatch, path, decision):
    world.idle = [True, False]
    result, job = _gated(world, monkeypatch, path, decision)
    assert world.log == [
        ("idle?",), ("gate", {"cursor": 1}), ("idle?",),
        ("mark_run", {"status": "skipped", "error": "session_active", "duration": 5}),
    ]
    assert result == JobResult(job=job, status="skipped", error="session_active", duration=5)


# ── delivery ─────────────────────────────────────────────────────────

SENDERS = ("agent", "backend", "command")
AUTHOR = {"agent": "agent", "backend": "external", "command": "external"}


def _send(world, monkeypatch, path, text="hello", **fields):
    """Run a job of ``path`` that produces ``text``."""
    if path == "agent":
        agent = Agent(world, text)
        executor = world.executor(lambda _: agent)
    else:
        _backend(world, monkeypatch, reply=text)
        executor = world.executor()
        _command(executor, world, output=text)
        fields.update({"backend": "x"} if path == "backend" else {"command": "df"})
    return executor, _job(**fields)


def _duration(path):
    return 5 if path == "command" else 10  # the other two paths also scan the prompt


def _finished(world, path, job, text, *, delivered, sent=True):
    """The calls that follow the work of a successful run."""
    run = {"status": "succeeded", "result": text, "duration": _duration(path), "delivered": delivered}
    if path != "agent":
        run["error"] = None
    recorded = [("mark_run", run), ("on_success", text)]
    deliver = [("deliver", "7", text, AUTHOR[path], RUN_KEY)] if sent else []
    audit = ("audit", "succeeded", None, text, False if path == "agent" else delivered)
    if path == "agent":
        expected = [audit, *deliver, *recorded]
    elif path == "backend":
        expected = [*deliver, *recorded, audit]
    else:
        expected = [*deliver, *recorded]
    assert world.log[-len(expected):] == expected
    work = {"agent": "chat", "backend": "execute", "command": "command"}[path]
    before = [entry[0] for entry in world.log[:-len(expected)]]
    assert before[-1] in (work, "tools")  # nothing else happens in between


def _result(path, job, text, *, delivered, delivery_error=None):
    return JobResult(job=job, result=text, status="succeeded", duration=_duration(path),
                     delivered=delivered, delivery_error=delivery_error)


@pytest.mark.parametrize("answer, delivered, error", [
    (True, True, None),
    (False, False, "delivery to telegram:7 did not complete"),
    (RuntimeError("offline"), False, "offline"),
])
@pytest.mark.parametrize("path", SENDERS)
def test_delivery(world, monkeypatch, path, answer, delivered, error):
    world.answer = answer
    executor, job = _send(world, monkeypatch, path)
    result = _run(executor, job)
    _finished(world, path, job, "hello", delivered=delivered)
    assert result == _result(path, job, "hello", delivered=delivered, delivery_error=error)


@pytest.mark.parametrize("path", SENDERS)
def test_no_target(world, monkeypatch, path):
    executor, job = _send(world, monkeypatch, path, delivery=None)
    result = _run(executor, job)
    _finished(world, path, job, "hello", delivered=False, sent=False)
    assert result == _result(path, job, "hello", delivered=False)
    assert _calls(world, "deliver") == []


@pytest.mark.parametrize("path", SENDERS)
def test_target_refused(world, monkeypatch, path):
    executor, job = _send(world, monkeypatch, path)
    executor._can_deliver = lambda delivery: False
    result = _run(executor, job)
    assert result == _result(path, job, "hello", delivered=False)
    assert _calls(world, "deliver") == []


@pytest.mark.parametrize("path, sent", [("agent", False), ("backend", False), ("command", True)])
def test_silent_reply(world, monkeypatch, path, sent):
    """A command's output is delivered as it is, also when it reads as a silent reply."""
    executor, job = _send(world, monkeypatch, path, "NO_REPLY")
    result = _run(executor, job)
    _finished(world, path, job, "NO_REPLY", delivered=sent, sent=sent)
    assert result == _result(path, job, "NO_REPLY", delivered=sent)


@pytest.mark.parametrize("path", ["backend", "command"])
def test_empty_output_is_not_sent(world, monkeypatch, path):
    executor, job = _send(world, monkeypatch, path, "")
    result = _run(executor, job)
    assert result.status == "succeeded" and not result.delivered
    assert _calls(world, "deliver") == []


@pytest.mark.parametrize("answer, message", [
    (True, "Delivered {label} 'j1' output to telegram:7"),
    (False, "Delivery did not complete for {label} 'j1' to telegram:7"),
    (RuntimeError("offline"), "Delivery failed for {label} 'j1' to telegram:7: offline"),
])
@pytest.mark.parametrize("path", SENDERS)
def test_delivery_log_names_the_kind_and_the_channel(world, monkeypatch, caplog, path, answer, message):
    caplog.set_level(logging.INFO, logger=executor_module.__name__)
    world.answer = answer
    executor, job = _send(world, monkeypatch, path)
    _run(executor, job)
    label = {"agent": "job", "backend": "backend job", "command": "command job"}[path]
    assert message.format(label=label) in caplog.messages
