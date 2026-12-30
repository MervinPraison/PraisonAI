"""The Langfuse bridge, driven by the real context emitter."""

import threading

import pytest

from praisonai.observability.langfuse import LangfuseSink, LangfuseSinkConfig
from praisonaiagents.trace.context_events import ContextTraceEmitter, copy_context_to_callable


class Observation:
    """Records what the Langfuse client is told. The client itself is one with no parent."""

    def __init__(self, parent=None, **fields):
        self.parent, self.fields, self.children, self.ended = parent, fields, [], False

    def start_observation(self, **fields):
        child = Observation(self, **fields)
        self.children.append(child)
        return child

    def update(self, **fields):
        self.fields.update(fields)

    def end(self):
        self.ended = True

    def flush(self):
        pass


@pytest.fixture
def client():
    return Observation()


@pytest.fixture
def emitter(client):
    sink = LangfuseSink(LangfuseSinkConfig(enabled=False))
    sink._client, sink._config.enabled = client, True
    return ContextTraceEmitter(sink=sink.context_sink(), enabled=True)


def test_langfuse_shows_the_whole_run(client, emitter):
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "Weather?"}]
    emitter.agent_start("a", {"role": "r"})
    emitter.llm_request("a", 2, 0, model="gpt-6-luna", messages=messages)
    emitter.tool_call_start("a", "get_weather", {"city": "Paris"})
    emitter.tool_call_end("a", "get_weather", "21C", 5)
    emitter.llm_response("a", response_content="It is 21C", prompt_tokens=5, completion_tokens=3, cost_usd=0.5)
    emitter.agent_end("a", {"status": "completed"})

    [root] = client.children
    assert (root.fields["input"], root.fields["output"]) == ("Weather?", "It is 21C")
    assert (root.fields["status_message"], root.fields["level"], root.ended) == ("completed", "DEFAULT", True)
    llm, tool = root.children
    assert (llm.fields["name"], llm.fields["as_type"]) == ("llm: gpt-6-luna", "generation")
    assert (llm.fields["model"], llm.fields["input"], llm.fields["output"]) == ("gpt-6-luna", messages, "It is 21C")
    assert llm.fields["usage_details"] == {"input": 5, "output": 3}
    assert llm.fields["cost_details"] == {"total": 0.5}
    assert (tool.fields["name"], tool.fields["input"], tool.fields["output"]) == (
        "get_weather", {"city": "Paris"}, "21C")
    assert llm.ended and tool.ended


def test_langfuse_shows_what_failed(client, emitter):
    emitter.agent_start("a")
    emitter.tool_call_start("a", "get_weather", {})
    emitter.tool_call_end("a", "get_weather", None, 5, "station offline")
    emitter.llm_request("a", 1, 0)
    emitter.llm_response("a", finish_reason="error", response_content="no quota")
    emitter.agent_end("a", {"status": "failed"})

    [root] = client.children
    tool, llm = root.children
    assert (tool.fields["level"], tool.fields["status_message"]) == ("ERROR", "station offline")
    assert (llm.fields["name"], llm.fields["level"], llm.fields["status_message"]) == ("llm", "ERROR", "no quota")
    assert (root.fields["level"], root.fields["status_message"]) == ("ERROR", "failed")
    assert root.fields["output"] is None


def test_langfuse_marks_a_cancelled_run(client, emitter):
    emitter.agent_start("a")
    emitter.agent_end("a", {"status": "cancelled"})
    assert client.children[0].fields["level"] == "WARNING"


def test_langfuse_puts_a_nested_agent_into_the_trace_of_its_caller(client, emitter):
    emitter.agent_start("a")
    emitter.tool_call_start("a", "ask", {})
    emitter.agent_start("a")  # the same name on purpose
    emitter.tool_call_start("a", "inner", {})
    emitter.tool_call_end("a", "inner", "1")
    emitter.agent_end("a")
    emitter.tool_call_end("a", "ask", "2")
    emitter.agent_end("a")

    [outer] = client.children
    ask, inner_run = outer.children
    assert [c.fields["name"] for c in inner_run.children] == ["inner"]
    assert ask.fields["output"] == "2"
    assert outer.ended and inner_run.ended


def test_langfuse_keeps_runs_and_parallel_tools_apart(client, emitter):
    """Two runs of one agent at a time, each with two parallel calls of one tool."""
    both = threading.Barrier(2, timeout=10)

    def run(city):
        emitter.agent_start("a")
        emitter.llm_request("a", 1, 0, messages=[{"role": "user", "content": city}])
        both.wait()
        started = threading.Barrier(2, timeout=10)

        def call(n):
            emitter.tool_call_start("a", "t", {"n": f"{city}{n}"})
            started.wait()
            emitter.tool_call_end("a", "t", f"{city}{n}")

        calls = [threading.Thread(target=copy_context_to_callable(lambda n=n: call(n))) for n in (1, 2)]
        for thread in calls:
            thread.start()
        for thread in calls:
            thread.join()
        both.wait()
        emitter.agent_end("a")

    runs = [threading.Thread(target=run, args=(city,)) for city in ("Paris", "Rome")]
    for thread in runs:
        thread.start()
    for thread in runs:
        thread.join()

    assert sorted(root.fields["input"] for root in client.children) == ["Paris", "Rome"]
    for root in client.children:
        tools = [c for c in root.children if c.fields["name"] == "t"]
        assert len(tools) == 2 and root.ended
        for tool in tools:
            assert tool.fields["output"] == tool.fields["input"]["n"]
            assert tool.fields["output"].startswith(root.fields["input"])


def test_langfuse_bridge_forgets_runs_that_ended(emitter):
    for _ in range(3):
        emitter.agent_start("a")
        emitter.llm_request("a", 1, 0, messages=[{"role": "user", "content": "x"}])
        emitter.llm_response("a", response_content="y")
        emitter.tool_call_start("a", "never_ends", {})
        emitter.agent_end("a")
    bridge = emitter._sink
    assert not (bridge._runs or bridge._latest or bridge._answers or bridge._asked)
    assert not (bridge._langfuse_sink._spans or bridge._langfuse_sink._tool_stacks)
