"""``tool_choice="required"`` forces the first request of a turn, and only that one."""
import pytest

from praisonaiagents.llm._helpers import release_tool_choice
from praisonaiagents.llm.openai_client import OpenAIClient
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    MODES, REQUESTS, ROUTES, STATE, _agent, _turn, stub,
)


def lookup(query: str) -> str:
    """Look something up."""
    return "found"


def _ask(agent, mode, **kwargs):
    return "".join(agent.iter_stream("go", **kwargs)) if mode == "iter_stream" else _turn(agent, mode, **kwargs)


@pytest.mark.parametrize("source", ["argument", "yaml"])
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("mode", [*MODES, "iter_stream"])
def test_a_forced_tool_choice_is_sent_once(stub, mode, route, source):
    agent, kwargs = _agent(route, stub, tools=[lookup]), {"tool_choice": "required"}
    if source == "yaml":
        agent._yaml_tool_choice, kwargs = "required", {}
    STATE["tool_rounds"] = 2
    assert _ask(agent, mode, **kwargs) == "hello"
    assert [req.get("tool_choice") for _, req in REQUESTS] == ["required", "auto", "auto"]


NAMED = {"type": "function", "function": {"name": "lookup"}}
FLAT = {"type": "function", "name": "lookup"}


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("mode", [*MODES, "iter_stream"])
def test_a_named_function_is_sent_in_the_shape_of_the_api(stub, mode, route):
    """The Responses API rejects the nested shape of Chat Completions."""
    assert _ask(_agent(route, stub, tools=[lookup]), mode, tool_choice=NAMED) == "hello"
    sent = FLAT if REQUESTS[0][0] == "/responses" else NAMED  # a stream with tools uses Chat Completions
    assert [req.get("tool_choice") for _, req in REQUESTS] == [sent, "auto"]


@pytest.mark.parametrize("choice,sent", [(NAMED, FLAT), (FLAT, FLAT), ("required", "required"), (None, "auto")])
def test_the_openai_client_sends_a_named_function_flat_to_responses(choice, sent):
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]
    params = OpenAIClient(api_key="sk-x")._build_responses_input([], "gpt-4o-mini", tools=tools, tool_choice=choice)
    assert params["tool_choice"] == sent


def test_the_streaming_loop_of_the_openai_client_forces_a_tool_once(stub):
    STATE["tool_rounds"] = 1
    client = OpenAIClient(api_key="sk-x", base_url=stub)
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]
    reply = client.chat_completion_with_tools_stream(
        [{"role": "user", "content": "go"}], model="gpt-4o-mini", tools=tools, tool_choice=FLAT, verbose=False,
        execute_tool_fn=lambda *args, **kwargs: "found")
    assert "".join(reply) == "hello"
    assert [req["tool_choice"] for _, req in REQUESTS] == [NAMED, "auto"]


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("mode", [*MODES, "iter_stream"])
def test_without_tools_no_tool_choice_is_sent(stub, mode, route):
    """Servers reject it on a request that offers no tools."""
    assert _ask(_agent(route, stub), mode, tool_choice="required") == "hello"
    assert [req.get("tool_choice") for _, req in REQUESTS] == [None]


@pytest.mark.parametrize("route", ROUTES)
def test_a_streamed_achat_without_tools_sends_no_tool_choice(stub, route):
    assert _turn(_agent(route, stub), "achat", tool_choice="required", stream=True) == "hello"
    assert not any("tools" in req or "tool_choice" in req for _, req in REQUESTS)


@pytest.mark.parametrize("choice,forces", [
    ("required", True), (NAMED, True), (FLAT, True), ({"type": "any"}, True),
    ({"type": "allowed_tools", "mode": "auto", "tools": []}, False),
    ({"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": []}}, False),
    ({"type": "none"}, False), ("none", False), ("auto", False), (None, False),
])
def test_only_a_forcing_tool_choice_is_released(choice, forces):
    """A choice that keeps the model from some tools holds for the whole turn."""
    params = {"tool_choice": choice}
    release_tool_choice(params)
    assert params == {"tool_choice": "auto" if forces else choice}


@pytest.mark.parametrize("nested", [True, False], ids=["chat", "responses"])
def test_a_required_choice_among_some_tools_keeps_the_limit(nested):
    """Only the force ends with the first tool call; the other tools stay out of reach."""
    def choice(mode):
        limit = {"mode": mode, "tools": [NAMED]}
        return {"type": "allowed_tools", **({"allowed_tools": limit} if nested else limit)}

    given = choice("required")
    params = {"tool_choice": given}
    release_tool_choice(params)
    assert params == {"tool_choice": choice("auto")}
    assert given == choice("required")  # the caller's own object is not changed


CHAT_LIMIT = {"type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": [NAMED]}}
FLAT_LIMIT = {"type": "allowed_tools", "mode": "required", "tools": [FLAT]}


@pytest.mark.parametrize("given", [CHAT_LIMIT, FLAT_LIMIT], ids=["chat_shape", "responses_shape"])
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("mode", [*MODES, "iter_stream"])
def test_the_limit_to_some_tools_is_sent_with_every_request(stub, mode, route, given):
    """Each API gets its own shape, whichever the caller used."""
    assert _ask(_agent(route, stub, tools=[lookup]), mode, tool_choice=given) == "hello"
    if REQUESTS[0][0] == "/responses":
        sent = [FLAT_LIMIT, {**FLAT_LIMIT, "mode": "auto"}]
    else:
        sent = [CHAT_LIMIT, {**CHAT_LIMIT, "allowed_tools": {"mode": "auto", "tools": [NAMED]}}]
    assert [req["tool_choice"] for _, req in REQUESTS] == sent


@pytest.mark.parametrize("route", [r for r in ROUTES if r.startswith("litellm")])
@pytest.mark.parametrize("mode", [*MODES, "iter_stream"])
def test_a_forced_choice_in_the_settings_of_the_model_ends_with_the_first_tool_call(stub, mode, route):
    agent = _agent(route, stub, tools=[lookup])
    agent.llm_instance.extra_settings["tool_choice"] = "required"
    STATE["tool_rounds"] = 2
    assert _ask(agent, mode) == "hello"
    assert [req.get("tool_choice") for _, req in REQUESTS] == ["required", "auto", "auto"]
