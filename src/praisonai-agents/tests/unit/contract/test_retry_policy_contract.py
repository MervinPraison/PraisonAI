"""A ``retry=`` policy set on an agent decides how often a failed model request on the LiteLLM route is sent and how long it waits."""

from functools import partial

import pytest

from praisonaiagents import Agent
from praisonaiagents.agent.retry_utils import RetryBackoffConfig
from praisonaiagents.config import LLMConfig
from praisonaiagents.hooks import HookEvent, HookRegistry
from tests.unit.contract import test_failure_contract as faults
from tests.unit.contract.test_chat_path_contract import REQUESTS, stub  # noqa: F401  (fixture)
from tests.unit.contract.test_failure_contract import _after_tool, _always, _status, server  # noqa: F401

MODES = ["chat", "achat", "achat_stream", "stream"]
POLICY = RetryBackoffConfig(max_retries=2)


def _responses_model(monkeypatch):
    """The LiteLLM setup with a model that LiteLLM serves on /responses."""
    monkeypatch.setitem(faults.MODELS, "litellm_chat", ["openai/gpt-4o-mini"])
    return "litellm_chat"


def _run(route, url, monkeypatch, mode, fault, hook=None, **kwargs):
    """One turn with one tool. Returns (agent, turn, tool runs, ON_RETRY inputs)."""
    if route.startswith("litellm"):
        pytest.importorskip("litellm")
    if route == "litellm_responses":
        route = _responses_model(monkeypatch)
    ran, retries, hooks = [], [], HookRegistry()

    def lookup(query: str) -> str:
        """Look something up."""
        ran.append(query)
        return "found it"

    @hooks.on(HookEvent.ON_RETRY)
    def on_retry(data):
        retries.append(data)
        if hook is not None:
            hook()

    agent = faults._agent(route, url, monkeypatch, fallbacks=False, hooks=hooks, **{"tools": [lookup], **kwargs})
    entry = mode.split("_")[0]
    if mode.endswith("_stream"):
        monkeypatch.setattr(agent, entry, partial(getattr(agent, entry), stream=True))
    return agent, faults._turn(agent, entry, fault, "go"), ran, retries


def _followups():
    return [path for path, req in REQUESTS if faults._history(req)[1]]


def _twice_after_tool(action):
    """Fail the first two requests that carry a tool result."""
    left = [action, action]
    return lambda n, req: left.pop() if left and faults._history(req)[1] else None


def _long_backoff(monkeypatch):
    monkeypatch.setattr("praisonaiagents.agent.retry_utils.jittered_backoff", lambda *a, **k: 300)


@pytest.mark.parametrize("mode", MODES)
def test_litellm_reports_the_retries_of_a_policy(server, monkeypatch, mode):
    fault = _after_tool(_status(503))
    _, turn, ran, retries = _run("litellm_chat", server, monkeypatch, mode, fault, retry=POLICY)
    assert turn.error is not None and ran == ["x"]
    assert [(r.retry_count, r.max_retries) for r in retries] == [(1, 2), (2, 2)]
    *_, retries = _run("litellm_chat", server, monkeypatch, mode, fault)
    assert not retries


@pytest.mark.parametrize("fault", [_always(_status(503)), _after_tool(_status(503))], ids=["first", "after_tool"])
@pytest.mark.parametrize("mode", ["chat", "chat_stream", "achat", "achat_stream"])
@pytest.mark.parametrize("route", ["litellm_chat", "litellm_responses"])
def test_litellm_sends_what_the_policy_allows(server, monkeypatch, route, mode, fault):
    """The SDK inside LiteLLM must not repeat each of the configured attempts."""
    *_, retries = _run(route, server, monkeypatch, mode, fault, retry=POLICY)
    assert REQUESTS[0][0] == {"litellm_chat": "/chat/completions", "litellm_responses": "/responses"}[route]
    failed = len(_followups()) or len(REQUESTS)
    assert (failed, len(retries)) == (3, 2)


@pytest.mark.parametrize("mode", ["chat", "achat", "stream"])
def test_litellm_repeats_a_request_with_tools_that_timed_out(server, monkeypatch, mode):
    """The SDK did, so the loop that replaces its repeats must too."""
    _, turn, ran, retries = _run("litellm_chat", server, monkeypatch, mode, faults._once(_status(504)), retry=POLICY)
    assert (turn.text, turn.error, ran, len(retries)) == ("hello", None, ["x"], 1)


@pytest.mark.parametrize("retry_after", [False, True], ids=["policy", "retry_after"])
@pytest.mark.parametrize("mode", MODES)
def test_litellm_waits_as_the_policy_says(server, monkeypatch, mode, retry_after):
    monkeypatch.setattr("praisonaiagents.agent.retry_utils.jittered_backoff",
                        lambda attempt, base_delay, max_delay, **_: min(base_delay * 2 ** attempt, max_delay))
    respond = faults._FaultyHandler.send_response

    def with_header(self, code, *args):
        respond(self, code, *args)
        if code == 429 and retry_after:
            self.send_header("Retry-After", "0.05")

    monkeypatch.setattr(faults._FaultyHandler, "send_response", with_header)
    policy = RetryBackoffConfig(max_retries=2, base_delay=0.01, max_delay=0.06)
    _, turn, _, retries = _run("litellm_chat", server, monkeypatch, mode, _twice_after_tool(_status(429)), retry=policy)
    assert turn.text == "hello"
    assert [r.delay_seconds for r in retries] == ([0.05, 0.05] if retry_after else [0.01, 0.02])


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_litellm_switches_to_the_next_auth_profile_at_once(server, monkeypatch, mode):
    """The waits of a policy are for asking the same account again."""
    _long_backoff(monkeypatch)
    pytest.importorskip("litellm")
    hooks, retries = HookRegistry(), []
    hooks.on(HookEvent.ON_RETRY)(retries.append)
    profiles = [{"name": name, "api_key": f"sk-{name}", "base_url": server} for name in ("first", "second")]
    agent = Agent(name="c", instructions="hi", output="silent", hooks=hooks, retry=POLICY,
                  llm=LLMConfig(model="openai/gpt-4o-mini", auth_profiles=profiles))
    turn = faults._turn(agent, mode, faults._once(_status(429)), "go")
    assert (turn.text, turn.error, len(REQUESTS)) == ("hello", None, 2)
    assert [r.delay_seconds for r in retries] == [0]


@pytest.mark.parametrize("retry", [None, True, False, POLICY], ids=["default", "true", "off", "policy"])
def test_a_channel_clone_keeps_what_was_set(server, monkeypatch, retry):
    agent = faults._agent("litellm_chat", server, monkeypatch, fallbacks=False, retry=retry)
    clone = agent.clone_for_channel()
    assert clone._explicit_retries() == agent._explicit_retries()
    assert clone._retry_config == agent._retry_config


# Requests for a model call that keeps failing: (nothing set, POLICY, retry=False).
# The SDK's 2 quick retries (OpenAI client, LiteLLM Chat Completions) are made once and added to
# those of the agent: 3 by default, 2 with POLICY. A policy leaves out those inside LiteLLM.
OPENAI, LITELLM, NO_SDK = (6, 5, 1), (6, 3, 1), (4, 3, 1)
BOTH_ENDPOINTS = (12, 10, 2)  # a failed Responses request is tried on Chat Completions each time
TOOL_LOOP = (9, 8, 2)  # the same, but only Chat Completions is waited for
MODES_OF_CHAT = ["chat", "chat_stream", "achat", "achat_stream"]
COUNTS = {
    ("native_chat", "first"): dict.fromkeys(MODES_OF_CHAT, OPENAI) | {"stream": (9, 8, 1)},
    ("native_chat", "after_tool"): dict.fromkeys(MODES_OF_CHAT, OPENAI) | {"stream": (3, 3, 1)},
    ("native_responses", "first"): dict.fromkeys(MODES_OF_CHAT, BOTH_ENDPOINTS) | {
        "achat_stream": TOOL_LOOP, "stream": (15, 13, 1)},
    ("native_responses", "after_tool"): dict.fromkeys(MODES_OF_CHAT, TOOL_LOOP) | {"stream": (3, 3, 1)},
    ("litellm_chat", "first"): dict.fromkeys(MODES_OF_CHAT, LITELLM) | {"stream": (7, 4, 1)},
    ("litellm_chat", "after_tool"): dict.fromkeys([*MODES_OF_CHAT, "stream"], LITELLM),
    # iter_stream() runs a turn with tools on Chat Completions
    ("litellm_responses", "first"): dict.fromkeys(MODES_OF_CHAT, NO_SDK) | {"stream": (7, 4, 1)},
    ("litellm_responses", "after_tool"): dict.fromkeys(MODES_OF_CHAT, NO_SDK) | {"stream": LITELLM},
}


@pytest.mark.parametrize("retry", [None, POLICY, False], ids=["default", "policy", "off"])
@pytest.mark.parametrize("route,when,mode", [(*key, mode) for key, modes in COUNTS.items() for mode in modes])
def test_retries_add_up_instead_of_multiplying(server, monkeypatch, route, when, mode, retry):
    fault = (_always if when == "first" else _after_tool)(_status(503))
    _, turn, _, _ = _run(route, server, monkeypatch, mode, fault, retry=retry)
    assert turn.error is not None
    sent = REQUESTS if when == "first" else _followups()
    assert len(sent) == COUNTS[route, when][mode][[None, POLICY, False].index(retry)]


@pytest.mark.parametrize("route", ["litellm_chat", "litellm_responses", "native_chat"])
def test_a_stream_still_answers_when_only_streaming_fails(server, monkeypatch, route):
    def fault(n, req):
        return _status(503) if req.get("stream") else None

    _, turn, *_ = _run(route, server, monkeypatch, "stream", fault, retry=POLICY, tools=None)
    assert (turn.text, turn.error) == ("hello", None)
    assert [bool(req.get("stream")) for _, req in REQUESTS] == [True] * 3 + [False]


def test_a_stream_without_retries_still_answers_when_the_server_rejects_streaming(server, monkeypatch):
    def fault(n, req):
        return _status(400) if req.get("stream") else None

    _, turn, *_ = _run("litellm_chat", server, monkeypatch, "stream", fault, retry=False)
    assert (turn.text, turn.error) == ("hello", None)


@pytest.mark.parametrize("retry", [None, False], ids=["default", "off"])
@pytest.mark.parametrize("route", ["litellm_chat", "litellm_responses"])
def test_a_failed_stream_ends_as_a_failed_chat_does(server, monkeypatch, route, retry):
    """It no longer runs chat() for that."""
    route, ends = route if route == "litellm_chat" else _responses_model(monkeypatch), []
    for mode in ("chat", "stream"):
        hooks, errors, called = HookRegistry(), [], []
        hooks.on(HookEvent.ON_ERROR)(errors.append)
        agent = faults._agent(route, server, monkeypatch, fallbacks=False, hooks=hooks, retry=retry)
        agent.on_error = called.append
        turn = faults._turn(agent, mode, _always(_status(503)), "go")
        ends.append((turn.text or None, "mock 503" in str(turn.error), agent.last_stop_reason, len(agent.chat_history),
                     len(errors), len(called)))
        after = faults._turn(agent, mode, _always(None), "again")
        assert (after.text, after.error) == ("hello", None)
        assert faults._history(REQUESTS[0][1])[2][-1:] == ["user"] and str(REQUESTS[0][1]).count("go") == 0
    assert ends[0] == ends[1] and ends[0][1]


@pytest.mark.parametrize("cycles", [0, 1])
def test_a_stream_keeps_the_recovery_cycles_of_its_policy(server, monkeypatch, cycles):
    """Only chat() makes them, so the stream still hands the turn over when they are set."""
    monkeypatch.setattr("praisonaiagents.agent.chat_mixin._sleep_unless_cancelled", lambda *a, **k: None)
    policy = RetryBackoffConfig(max_retries=1, recovery_cycles=cycles, base_delay=0.001, max_delay=0.002)
    _, turn, *_ = _run("litellm_chat", server, monkeypatch, "stream",
                       lambda n, req: _status(503) if n < 5 else None, retry=policy)
    assert (turn.text, turn.error is None) == (("hello", True) if cycles else ("", False))


@pytest.mark.parametrize("route,failures", [("native_chat", 5), ("native_responses", 7)])
@pytest.mark.parametrize("mode", ["achat", "achat_stream"])
def test_a_failure_longer_than_the_sdk_retries_does_not_end_the_turn(server, monkeypatch, mode, route, failures):
    fault = lambda n, req: _status(503) if n < failures else None  # noqa: E731
    _, turn, ran, retries = _run(route, server, monkeypatch, mode, fault)
    assert (turn.text, turn.error, ran) == ("hello", None, ["x"])
    assert retries
