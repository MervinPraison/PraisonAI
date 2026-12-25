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


def _run(route, url, monkeypatch, mode, fault, hook=None, **kwargs):
    """One turn with one tool. Returns (agent, turn, tool runs, ON_RETRY inputs)."""
    if route.startswith("litellm"):
        pytest.importorskip("litellm")
    if route == "litellm_responses":  # the same setup with a model that LiteLLM serves on /responses
        monkeypatch.setitem(faults.MODELS, route := "litellm_chat", ["openai/gpt-4o-mini"])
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

    agent = faults._agent(route, url, monkeypatch, fallbacks=False, tools=[lookup], hooks=hooks, **kwargs)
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
