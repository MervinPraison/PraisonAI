"""One-hour cache requests use the existing Anthropic breakpoint path."""

from copy import deepcopy

import pytest

from praisonaiagents.llm.llm import LLM


@pytest.fixture(autouse=True)
def isolate_litellm_logging(monkeypatch):
    monkeypatch.setattr(LLM, "_logging_configured", True)


def _history():
    return [{"role": role, "content": f"turn {index}"} for index, role in enumerate(
        ["user", "assistant", "user", "assistant", "user", "assistant"]
    )]


def _markers(messages):
    return [
        block["cache_control"]
        for message in messages
        if isinstance(message["content"], list)
        for block in message["content"]
        if "cache_control" in block
    ]


@pytest.mark.parametrize(
    ("mode", "expected"),
    [(True, {"type": "ephemeral"}), ("1h", {"type": "ephemeral", "ttl": "1h"}), (False, None)],
)
def test_cache_mode_applies_to_automatic_breakpoints(mode, expected):
    llm = LLM(model="anthropic/claude-sonnet-4-5", prompt_caching=mode)
    history = _history()
    messages, _ = llm._build_messages("current", system_prompt="system", chat_history=history)

    assert _markers(messages) == ([expected, expected] if expected else [])
    assert history == _history()


def test_openai_has_no_explicit_cache_breakpoints():
    llm = LLM(model="gpt-4o-mini", prompt_caching="1h")
    messages, _ = llm._build_messages("current", system_prompt="system", chat_history=_history())

    assert _markers(messages) == []


@pytest.mark.parametrize("location", ["history", "prompt", "tool", "tool_function"])
def test_opt_in_leaves_explicit_markers_to_the_caller(location):
    llm = LLM(model="anthropic/claude-sonnet-4-5", prompt_caching="1h")
    history = _history()
    prompt = "current"
    tools = []
    short = {"type": "ephemeral"}
    if location == "history":
        history[0]["content"] = [{"type": "text", "text": "turn 0", "cache_control": short}]
    elif location == "prompt":
        prompt = [{"type": "text", "text": "current", "cache_control": short}]
    else:
        tool = {
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}},
        }
        (tool if location == "tool" else tool["function"])["cache_control"] = short
        tools.append(tool)
    original = deepcopy((history, prompt, tools))

    messages, _ = llm._build_messages(
        prompt, system_prompt="system", chat_history=history, tools=tools,
    )

    assert _markers(messages) == ([short] if location in {"history", "prompt"} else [])
    assert (history, prompt, tools) == original


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async", "iterator"])
@pytest.mark.parametrize("caller_breakpoint", [False, True])
async def test_completion_keeps_anthropic_breakpoints_in_order(
    mode, caller_breakpoint, monkeypatch, tmp_path,
):
    import litellm

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    llm = LLM(model="anthropic/claude-sonnet-4-5", prompt_caching="1h", max_retries=0)
    tool = {
        "type": "function",
        "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}},
    }
    if caller_breakpoint:
        tool["cache_control"] = {"type": "ephemeral"}
    requests = []

    def complete(**params):
        requests.append(params)
        return litellm.ModelResponse(
            choices=[{"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
        )

    async def acomplete(**params):
        return complete(**params)

    monkeypatch.setattr(litellm, "completion", complete)
    monkeypatch.setattr(litellm, "acompletion", acomplete)
    kwargs = {"system_prompt": "system", "chat_history": _history(), "tools": [[tool]], "verbose": False}
    if mode == "iterator":
        result = "".join(llm.get_response_stream("current", **kwargs))
    elif mode == "async":
        result = await llm.get_response_async("current", stream=False, **kwargs)
    else:
        result = llm.get_response("current", stream=False, **kwargs)

    assert result == "done"
    request, = requests
    assert request["tools"] == [tool]
    markers = _markers(request["messages"])
    assert markers == ([] if caller_breakpoint else [{"type": "ephemeral", "ttl": "1h"}] * 2)
