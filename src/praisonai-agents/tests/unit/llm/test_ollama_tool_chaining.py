"""Regression coverage for Ollama tool-result references on async paths."""

import asyncio
import json
from types import SimpleNamespace

import pytest

import praisonaiagents.llm.llm as llm_module
from praisonaiagents.llm.llm import LLM


def test_ollama_chaining_preserves_exact_tool_results():
    llm = LLM.__new__(LLM)
    llm._provider_adapter = None
    mapping = {
        "lookup": {"city": "Paris", "temperature": -5.5},
        "list_items": ["a", 2],
        "text": "Paris: 21C sunny",
    }

    assert llm._resolve_ollama_chained_args(
        {
            "first": "lookup",
            "second": "list_items",
            "third": "text",
        },
        mapping,
    ) == {
        "first": {"city": "Paris", "temperature": -5.5},
        "second": ["a", 2],
        "third": "Paris: 21C sunny",
    }


def test_ollama_chaining_records_none_and_structured_results():
    llm = LLM.__new__(LLM)
    llm._provider_adapter = None
    mapping = {}

    llm._record_ollama_tool_result(mapping, "empty", None)
    llm._record_ollama_tool_result(mapping, "structured", {"ok": True})

    assert mapping == {"empty": None, "structured": {"ok": True}}


def test_ollama_chaining_does_not_record_error_payloads():
    llm = LLM.__new__(LLM)
    llm._provider_adapter = None
    mapping = {}

    llm._record_ollama_tool_result(mapping, "failed", {"error": "failed: 42"})
    llm._record_ollama_tool_result(mapping, "failed-list", [{"error": "failed"}])

    assert mapping == {}


def test_ollama_chaining_does_not_record_error_objects():
    llm = LLM.__new__(LLM)
    llm._provider_adapter = None
    mapping = {}

    llm._record_ollama_tool_result(
        mapping, "failed", SimpleNamespace(error="cancelled", result="ignored")
    )

    assert mapping == {}


@pytest.mark.asyncio
async def test_async_ollama_resolves_same_turn_tool_result_references(monkeypatch):
    class Response(SimpleNamespace):
        def __getitem__(self, key):
            return getattr(self, key)

    class Choice(SimpleNamespace):
        def __getitem__(self, key):
            return getattr(self, key)

    llm = LLM.__new__(LLM)
    llm.model = "ollama/llama3"
    llm.verbose = False
    llm.self_reflect = False
    llm.reasoning_steps = False
    llm._console = None
    llm.max_iter = 4
    llm._provider_adapter = SimpleNamespace(
        handle_empty_response_with_tools=lambda context: False,
        supports_streaming=lambda: False,
        supports_streaming_with_tools=lambda: False,
        recover_tool_calls_from_text=lambda text, tools: [],
        should_summarize_tools=lambda iteration: False,
    )
    llm._build_messages = lambda **kwargs: ([], kwargs["prompt"])
    llm._format_tools_for_litellm = lambda tools: [{"type": "function"}]
    llm._supports_responses_api = lambda: False
    llm._is_ollama_provider = lambda: True
    llm._build_completion_params = lambda **kwargs: kwargs
    llm._serialize_tool_calls = lambda calls: calls
    llm._extract_tool_call_info = lambda call, is_ollama: (
        call["function"]["name"],
        {} if call["function"]["name"] == "first" else {"value": "first"},
        call["id"],
    )
    llm._validate_and_filter_ollama_arguments = lambda name, args, tools: args
    llm._format_ollama_tool_result_message = (
        lambda name, result: {"role": "user", "content": str(result)}
    )
    llm._record_finish_reason = lambda response: None

    # One tool-call turn, then a short no-tool reply. The async loop now
    # matches sync: that reply is the answer (the old in-block follow-up
    # used to ignore short Ollama text and keep going).
    responses = [
        Response(
            choices=[
                Choice(
                    message={
                        "content": "use tools",
                        "tool_calls": [
                            {"id": "call-1", "function": {"name": "first"}},
                            {"id": "call-2", "function": {"name": "second"}},
                        ],
                    }
                )
            ]
        ),
        Response(
            choices=[
                Choice(
                    message={
                        "content": "ok",
                        "tool_calls": [],
                    }
                )
            ]
        ),
    ]

    async def completion(**kwargs):
        return responses.pop(0)

    llm._acompletion_with_retry = completion
    seen = []

    async def dispatch(execute_tool_fn, function_name, arguments, tool_call_id, iteration_index):
        seen.append((function_name, arguments))
        return 3 if function_name == "first" else 9

    monkeypatch.setattr(llm_module, "_dispatch_async_tool", dispatch)

    result = await llm.get_response_async(
        "question",
        tools=[lambda: None],
        execute_tool_fn=lambda *args: None,
        stream=False,
    )

    assert result == "ok"
    assert seen == [
        ("first", {}),
        ("second", {"value": 3}),
    ]


def test_ollama_empty_error_field_is_a_result():
    from praisonaiagents.llm.llm import _ollama_tool_result_is_successful

    llm = LLM(model="ollama/llama3")
    row = {"success": True, "path": "/data/report.csv", "error": ""}
    for result in (row, [row]):
        content = llm._create_tool_message("fetch", result, "c1", is_ollama=True)["content"]
        assert content.startswith("Tool execution complete.")
        assert "/data/report.csv" in content
        assert "/data/report.csv" in llm._generate_ollama_tool_summary([result], "")
    failed = llm._create_tool_message("fetch", {"error": "disk full"}, "c1", is_ollama=True)["content"]
    assert "encountered an error:\ndisk full" in failed
    assert "wasn't able to complete" in llm._generate_ollama_tool_summary([{"error": "disk full"}], "")
    assert _ollama_tool_result_is_successful({"path": "/data/report.csv", "error": ""})
    assert not _ollama_tool_result_is_successful({"error": "disk full"})


@pytest.fixture
def private_home(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _ollama_turn(monkeypatch, mode, replies, **llm_settings):
    """Run one agent turn against scripted Ollama replies: (answer, tool runs, requests)."""
    litellm = pytest.importorskip("litellm")
    from praisonaiagents import Agent

    requests, runs = [], []

    def respond(**kwargs):
        requests.append([dict(m) for m in kwargs["messages"]])
        content, city = replies[len(requests) - 1]
        message = {"role": "assistant", "content": content}
        if city:
            message["tool_calls"] = [{"id": "c1", "type": "function", "function": {
                "name": "weather", "arguments": json.dumps({"city": city})}}]
        return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "stop", "message": message}])

    async def arespond(**kwargs):
        return respond(**kwargs)

    monkeypatch.setattr(litellm, "completion", respond)
    monkeypatch.setattr(litellm, "acompletion", arespond)

    def weather(city: str) -> str:
        """Weather of a city."""
        runs.append(city)
        return f"sunny in {city}"

    agent = Agent(name="w", instructions="hi", tools=[weather], output="silent",
                  llm={"model": "ollama_chat/llama3.2", **llm_settings})
    if mode == "chat":
        answer = agent.chat("weather in Rome?")
    elif mode == "achat":
        answer = asyncio.run(agent.achat("weather in Rome?"))
    else:
        answer = "".join(agent.iter_stream("weather in Rome?"))
    return answer, runs, requests


@pytest.mark.parametrize("text", ["", None, " \n", "Checking."])
@pytest.mark.parametrize("mode", ["chat", "achat", "stream"])
def test_a_tool_call_runs_at_once_with_or_without_text(private_home, monkeypatch, mode, text):
    """Ollama sends a tool call with an empty text: that is a complete reply, not an empty one."""
    answer, runs, requests = _ollama_turn(
        monkeypatch, mode, [(text, "Rome"), ("Take a hat.", None)])

    assert runs == ["Rome"]
    assert len(requests) == 2
    assert "sunny in Rome" in requests[1][-1]["content"]
    assert answer.endswith("Take a hat.")


@pytest.mark.parametrize("setting,prompt", [
    ("never", LLM.OLLAMA_TOOL_USAGE_PROMPT),
    ("auto", LLM.FORCE_TOOL_USAGE_PROMPT.format(tool_names="weather")),
])
@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_a_reply_without_text_and_call_is_still_asked_again(private_home, monkeypatch, mode, setting, prompt):
    _, runs, requests = _ollama_turn(
        monkeypatch, mode, [("", None), ("", "Rome")], force_tool_usage=setting)

    assert requests[1][-1] == {"role": "user", "content": prompt}
    assert runs == ["Rome"]
