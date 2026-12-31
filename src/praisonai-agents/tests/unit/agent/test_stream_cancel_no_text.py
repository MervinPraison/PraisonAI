"""A cancelled stream stops promptly even while it produces no text."""

import contextvars
import threading
import time
from types import SimpleNamespace

import pytest
from praisonaiagents import Agent

pytest.importorskip("litellm")


class Token:
    reason = "user"

    def __init__(self):
        self._event = threading.Event()
        self.is_set = self._event.is_set

    def cancel_once(self, entered):
        """Cancel as soon as the call under test says that it has entered its wait."""

        def wait():
            if entered.wait(30):
                self.cancelled_at = time.monotonic()
                self._event.set()

        threading.Thread(target=wait, daemon=True).start()

    def assert_obeyed_promptly(self):
        """The fakes block for 20 seconds; set-up time does not count."""
        assert self.is_set(), "the call under test never entered its wait"
        assert time.monotonic() - self.cancelled_at < 10


@pytest.fixture(autouse=True)
def _own_home(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _custom_agent(llm):
    agent = Agent(name="s", instructions="x", llm="gpt-4o-mini", output="silent")
    agent._using_custom_llm = True
    agent.llm_instance = llm
    return agent


class _SilentChunksLLM:
    model = "fake/model"

    def __init__(self, iterations=2000):
        self.iterations = iterations
        self.started = threading.Event()
        self.closed = threading.Event()

    def get_response_stream(self, **kwargs):
        try:
            for _ in range(self.iterations):
                time.sleep(0.02)
                yield ""
                self.started.set()  # the caller took an empty chunk and wants more
        finally:
            self.closed.set()


def test_cancel_stops_custom_llm_stream_that_only_yields_empty_chunks():
    llm = _SilentChunksLLM()
    token = Token()
    token.cancel_once(llm.started)
    out = "".join(_custom_agent(llm).iter_stream("hi", cancel_token=token))
    token.assert_obeyed_promptly()

    assert out == "Task interrupted: user"
    assert llm.closed.wait(1)


def test_cancel_stops_custom_llm_stream_blocked_before_first_chunk():
    started, release = threading.Event(), threading.Event()

    class _BlockingLLM:
        model = "fake/model"

        def get_response_stream(self, **kwargs):
            started.set()
            release.wait(20)
            yield "late"

    token = Token()
    token.cancel_once(started)
    try:
        out = "".join(
            _custom_agent(_BlockingLLM()).iter_stream("hi", cancel_token=token)
        )
        token.assert_obeyed_promptly()
    finally:
        release.set()

    assert out == "Task interrupted: user"


def test_uncancelled_custom_llm_stream_still_completes():
    llm = _SilentChunksLLM(iterations=3)
    agent = _custom_agent(llm)
    out = "".join(agent.iter_stream("hi"))

    assert out == ""
    assert llm.closed.wait(1)


def test_direct_llm_stream_cancels_while_provider_sends_no_text(monkeypatch):
    from praisonaiagents.llm.llm import LLM

    entered, release = threading.Event(), threading.Event()

    def silent_stream(*args, **kwargs):
        yield SimpleNamespace(choices=[])
        entered.set()
        release.wait(20)
        yield SimpleNamespace(choices=[])

    monkeypatch.setattr("litellm.completion", silent_stream)
    monkeypatch.setattr(
        "praisonaiagents.llm.llm.check_model_request", lambda *args: None
    )
    llm = LLM(model="openai/local-model")
    token = Token()
    token.cancel_once(entered)
    try:
        out = "".join(llm.get_response_stream(prompt="hi", cancel_token=token))
        token.assert_obeyed_promptly()
    finally:
        release.set()

    assert out == "Task interrupted: user"


def test_direct_llm_responses_stream_cancels_before_first_event(monkeypatch):
    import litellm
    from praisonaiagents.llm.llm import LLM

    entered, release = threading.Event(), threading.Event()

    def silent_responses(**kwargs):
        entered.set()
        release.wait(20)
        yield {"type": "response.completed", "response": {"id": "r"}}

    monkeypatch.setattr(
        "praisonaiagents.llm.llm.check_model_request", lambda *args: None
    )
    monkeypatch.setattr(litellm, "responses", silent_responses)
    llm = LLM(model="gpt-4o-mini")
    monkeypatch.setattr(llm, "_should_use_responses_api", lambda kwargs: True)
    token = Token()
    token.cancel_once(entered)
    try:
        out = "".join(llm.get_response_stream(prompt="hi", cancel_token=token))
        token.assert_obeyed_promptly()
    finally:
        release.set()

    assert out == "Task interrupted: user"


def test_direct_llm_stream_cancels_while_waiting_for_the_response(monkeypatch):
    from praisonaiagents.llm.llm import LLM

    entered, release = threading.Event(), threading.Event()

    def silent(*args, **kwargs):
        entered.set()
        release.wait(20)

    monkeypatch.setattr("litellm.completion", silent)
    monkeypatch.setattr(
        "praisonaiagents.llm.llm.check_model_request", lambda *args: None
    )
    token = Token()
    token.cancel_once(entered)
    try:
        out = "".join(
            LLM(model="openai/local-model").get_response_stream(
                prompt="hi", cancel_token=token
            )
        )
        token.assert_obeyed_promptly()
    finally:
        release.set()

    assert out == "Task interrupted: user"


@pytest.mark.parametrize("blocked_in", ["connect", "read"])
@pytest.mark.parametrize("cancelled", ["own", "turn"])
def test_stream_started_by_a_tool_on_the_agents_llm_obeys_both_tokens(
    monkeypatch, blocked_in, cancelled
):
    from praisonaiagents.llm.llm import LLM

    entered, release, asked = (threading.Event() for _ in range(3))
    nested, calls = [], []
    own, turn = Token(), Token()
    own.reason, turn.reason = "own", "turn"
    token = {"own": own, "turn": turn}[cancelled]

    def ask():
        """Ask the model."""
        nested.append("".join(llm.get_response_stream(prompt="sub", cancel_token=own)))
        asked.set()
        return "asked"

    def chunk(**delta):
        delta = SimpleNamespace(**{"content": None, "tool_calls": None, **delta})
        return SimpleNamespace(
            choices=[SimpleNamespace(delta=delta, finish_reason=None)]
        )

    def silent():
        entered.set()
        release.wait(20)
        yield chunk(content="late")

    def completion(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            function = SimpleNamespace(name="ask", arguments="{}")
            call = SimpleNamespace(
                index=0, id="c1", type="function", function=function
            )
            return iter([chunk(tool_calls=[call])])
        if len(calls) == 2:
            return silent() if blocked_in == "read" else list(silent())
        message = SimpleNamespace(content="answer", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setattr("litellm.completion", completion)
    monkeypatch.setattr(
        "praisonaiagents.llm.llm.check_model_request", lambda *args: None
    )
    llm = LLM(model="openai/local-model")
    monkeypatch.setattr(llm, "_supports_streaming_tools", lambda: True)
    agent = _custom_agent(llm)
    agent.tools = [ask]
    token.cancel_once(entered)
    try:
        out = "".join(agent.iter_stream("hi", cancel_token=turn))
        assert asked.wait(10)
        token.assert_obeyed_promptly()
    finally:
        release.set()

    assert nested == [f"Task interrupted: {cancelled}"]
    # A cancel of the nested call alone leaves the turn running.
    assert out == ("answer" if cancelled == "own" else "Task interrupted: turn")


def test_a_nested_streams_time_limit_is_the_nearest_one():
    from praisonaiagents.llm.llm import _AnyToken

    near, far, none = (SimpleNamespace(deadline=d) for d in (1.0, 2, None))
    assert _AnyToken(far, none, near).deadline == 1.0
    assert _AnyToken(none, Token()).deadline is None


class _ScriptedLLM:
    """A custom LLM whose stream is the given generator function."""

    model = "fake/model"

    def __init__(self, stream):
        self.get_response_stream = stream


def test_custom_llm_stream_may_keep_a_context_variable_between_chunks():
    var = contextvars.ContextVar("span", default=None)
    seen = []

    def stream(**kwargs):
        reset = var.set("open")
        try:
            yield "a"
            seen.append(var.get())
            yield "b"
        finally:
            var.reset(reset)  # raises in another context than that of set()
            seen.append("closed")

    agent = _custom_agent(_ScriptedLLM(stream))
    assert "".join(agent.iter_stream("hi", cancel_token=Token())) == "ab"
    assert seen == ["open", "closed"]

    chunks = agent.iter_stream("hi again", cancel_token=Token())
    assert next(chunks) == "a"
    chunks.close()
    assert seen == ["open", "closed", "closed"]


def test_custom_llm_stream_without_a_token_runs_on_the_callers_thread():
    threads = []

    def stream(**kwargs):
        threads.append(threading.current_thread())
        yield "a"

    assert "".join(_custom_agent(_ScriptedLLM(stream)).iter_stream("hi")) == "a"
    assert threads == [threading.current_thread()]


def test_notice_after_text_starts_a_new_paragraph_and_the_reader_thread_ends():
    entered, release, readers = threading.Event(), threading.Event(), []

    def stream(**kwargs):
        readers.append(threading.current_thread())
        yield "Half a sent"
        entered.set()
        release.wait(20)
        yield "ence"

    token = Token()
    token.cancel_once(entered)
    agent = _custom_agent(_ScriptedLLM(stream))
    try:
        out = "".join(agent.iter_stream("hi", cancel_token=token))
    finally:
        release.set()

    assert out == "Half a sent\n\nTask interrupted: user"
    assert agent._last_stop_reason == "cancelled"
    readers[0].join(10)
    assert not readers[0].is_alive()


def test_custom_llm_left_behind_starts_no_tool_after_the_turn():
    entered, release = threading.Event(), threading.Event()
    results, ran = [], []

    def act():
        """Do something."""
        ran.append(1)

    def stream(execute_tool_fn=None, **kwargs):
        entered.set()
        release.wait(20)
        results.append(execute_tool_fn("act", {}))
        yield "done"

    token = Token()
    token.cancel_once(entered)
    agent = _custom_agent(_ScriptedLLM(stream))
    agent.tools = [act]
    try:
        out = "".join(agent.iter_stream("hi", cancel_token=token))
    finally:
        release.set()
    deadline = time.monotonic() + 10
    while not results and time.monotonic() < deadline:
        time.sleep(0.02)

    assert out == "Task interrupted: user"
    assert results and not ran


def test_custom_llms_own_interrupted_error_is_not_a_cancel():
    def stream(**kwargs):
        raise InterruptedError("the backend's own")
        yield

    with pytest.raises(InterruptedError, match="own"):
        list(
            _custom_agent(_ScriptedLLM(stream)).iter_stream("hi", cancel_token=Token())
        )


def test_llm_subclass_with_its_own_stream_is_cancelled():
    from praisonaiagents.llm.llm import LLM

    entered, release = threading.Event(), threading.Event()

    class Own(LLM):
        def get_response_stream(self, **kwargs):
            entered.set()
            release.wait(20)
            yield "late"

    token = Token()
    token.cancel_once(entered)
    try:
        out = "".join(
            _custom_agent(Own(model="openai/local-model")).iter_stream(
                "hi", cancel_token=token
            )
        )
        token.assert_obeyed_promptly()
    finally:
        release.set()
    assert out == "Task interrupted: user"


def test_built_in_llm_stream_is_read_by_one_thread(monkeypatch):
    from praisonaiagents.llm.llm import LLM
    from praisonaiagents.utils import turn_limit

    made = []

    class Reader(turn_limit._Reader):
        def __init__(self, stream):
            made.append(1)
            super().__init__(stream)

    def chunks(*args, **kwargs):
        for text in "ab":
            delta = SimpleNamespace(content=text, tool_calls=None)
            yield SimpleNamespace(choices=[SimpleNamespace(delta=delta)])

    monkeypatch.setattr(turn_limit, "_Reader", Reader)
    monkeypatch.setattr("litellm.completion", chunks)
    monkeypatch.setattr(
        "praisonaiagents.llm.llm.check_model_request", lambda *args: None
    )
    agent = _custom_agent(LLM(model="openai/local-model"))
    assert "".join(agent.iter_stream("hi", cancel_token=Token())) == "ab"
    assert len(made) == 1


def test_closing_a_stream_ends_its_turn_while_the_caller_still_holds_it():
    closed, answers = threading.Event(), []

    def stream(**kwargs):
        try:
            yield "a"
            yield "b"
        finally:
            closed.set()

    agent = _custom_agent(_ScriptedLLM(stream))
    chunks = agent.iter_stream("hi")
    assert next(chunks) == "a"
    chunks.close()
    assert closed.is_set()

    turn = threading.Thread(
        target=lambda: answers.append("".join(agent.iter_stream("again"))), daemon=True
    )
    turn.start()
    turn.join(20)
    assert answers == ["ab"]


def test_custom_llm_stream_is_closed_on_the_thread_that_ran_it():
    threads = []

    def stream(**kwargs):
        threads.append(threading.current_thread())  # as sqlite3, which refuses any other
        try:
            yield "a"
            yield "b"
        finally:
            threads.append(threading.current_thread())

    agent, token = _custom_agent(_ScriptedLLM(stream)), Token()
    chunks = agent.iter_stream("hi", cancel_token=token)
    assert next(chunks) == "a"
    chunks.close()
    assert len(threads) == 2 and threads[0] is threads[1]

    chunks = agent.iter_stream("hi again", cancel_token=token)
    assert next(chunks) == "a"
    token._event.set()
    assert "Task interrupted" in "".join(chunks)
    assert len(threads) == 4 and threads[2] is threads[3]


def test_agents_whose_custom_streams_ask_each_other_do_not_wait_forever():
    both, agents, answers = threading.Barrier(2, timeout=20), {}, {}
    refused = []

    def make(name, other):
        def ask():
            """Ask the other agent."""
            return "".join(agents[other].iter_stream("question"))

        def stream(execute_tool_fn=None, prompt=None, **kwargs):
            if "question" in str(prompt):
                yield "answer"
                return
            yield "first. "  # the second step has another turn object than the first
            both.wait()
            result = str(execute_tool_fn("ask", {}))
            if "could never finish" in result:
                refused.append(name)
            yield result

        agents[name] = _custom_agent(_ScriptedLLM(stream))
        agents[name].tools = [ask]

    make("a", "b")
    make("b", "a")
    token = Token()

    def run(name):
        answers[name] = "".join(agents[name].iter_stream("go", cancel_token=token))

    turns = [threading.Thread(target=run, args=(n,), daemon=True) for n in agents]
    for turn in turns:
        turn.start()
    for turn in turns:
        turn.join(20)
    token._event.set()
    assert set(answers) == {"a", "b"}
    assert len(refused) == 1


@pytest.mark.parametrize("built_in", [False, True])
def test_a_stream_cut_by_a_cancel_is_recorded_as_cancelled(monkeypatch, built_in):
    from praisonaiagents import ExecutionConfig
    from praisonaiagents.agent import durable
    from praisonaiagents.llm.llm import LLM
    from praisonaiagents.trace import context_events as trace

    entered, release, outcomes = threading.Event(), threading.Event(), []

    def silent(*args, **kwargs):
        entered.set()
        release.wait(20)
        yield "late"

    monkeypatch.setattr("litellm.completion", silent)
    monkeypatch.setattr(
        "praisonaiagents.llm.llm.check_model_request", lambda *args: None
    )
    finalize = durable.DurableRunContext.finalize
    monkeypatch.setattr(
        durable.DurableRunContext,
        "finalize",
        lambda self, outcome="succeeded": (
            outcomes.append(outcome),
            finalize(self, outcome),
        )[1],
    )
    agent = Agent(
        name="s",
        instructions="x",
        llm="gpt-4o-mini",
        output="silent",
        execution=ExecutionConfig(durable=True),
    )
    agent._using_custom_llm = True
    agent.llm_instance = (
        LLM(model="openai/local-model") if built_in else _ScriptedLLM(silent)
    )
    token, sink = Token(), trace.ContextListSink()
    token.cancel_once(entered)
    before = trace.set_context_emitter(
        trace.ContextTraceEmitter(sink=sink, session_id="x", enabled=True)
    )
    try:
        out = "".join(agent.iter_stream("hi", cancel_token=token))
    finally:
        trace.reset_context_emitter(before)
        release.set()

    ends = [e.data for e in sink.get_events() if e.event_type.value == "agent_end"]
    assert out == "Task interrupted: user"
    assert outcomes == ["cancelled"]
    assert [end["status"] for end in ends] == ["cancelled"]
