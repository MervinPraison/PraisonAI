"""A model on the user's own server is only asked at an address the user gave."""

import pytest

from praisonaiagents import Agent
from praisonaiagents.llm.failover import AuthProfile
from praisonaiagents.llm.llm import LLM

httpx = pytest.importorskip("httpx")

MODELS = ["hosted_vllm/qwen", "lm_studio/qwen"]
URL = "http://localhost:1234/v1"
MESSAGES = [{"role": "user", "content": "hi"}]


@pytest.fixture(autouse=True)
def _no_address(monkeypatch):
    import litellm
    monkeypatch.setattr(litellm, "api_base", None)
    for name in ("HOSTED_VLLM_API_BASE", "LM_STUDIO_API_BASE", "OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def hosts(monkeypatch):
    """The hosts that requests would go to; none is sent."""
    seen = []

    def stop(self, request, **_):
        seen.append(request.url.host)
        raise httpx.ConnectError("not sent", request=request)

    monkeypatch.setattr(httpx.Client, "send", stop)
    return seen


@pytest.mark.parametrize("model", MODELS)
def test_a_chat_without_an_address_sends_nothing(model, hosts):
    agent = Agent(name="A", instructions="x", llm=model, output="silent")
    assert agent.chat("hi") is None
    assert "no address is set" in str(agent._last_error)
    assert hosts == []


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("build", ["_build_completion_params", "_build_responses_params"])
def test_both_request_shapes_need_an_address(model, build):
    with pytest.raises(ValueError, match=f"{model.split('/')[0].upper()}_API_BASE"):
        getattr(LLM(model=model), build)(messages=MESSAGES)
    getattr(LLM(model=model, base_url=URL), build)(messages=MESSAGES)
    getattr(LLM(model=model), build)(messages=MESSAGES, api_base=URL)


def _completion_url(model, hosts):
    import litellm
    with pytest.raises(Exception):
        litellm.completion(**LLM(model=model)._build_completion_params(messages=MESSAGES), max_retries=0)
    return set(hosts)


@pytest.mark.parametrize("model,variable", [
    ("hosted_vllm/qwen", "HOSTED_VLLM_API_BASE"), ("lm_studio/qwen", "LM_STUDIO_API_BASE"),
    ("lm_studio/qwen", "OPENAI_BASE_URL"), ("lm_studio/qwen", "OPENAI_API_BASE")])
def test_an_address_in_the_environment_counts(model, variable, monkeypatch, hosts):
    monkeypatch.setenv(variable, URL)
    assert _completion_url(model, hosts) == {"localhost"}


def test_a_variable_that_the_route_does_not_read_does_not_count(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", URL)
    with pytest.raises(ValueError, match="HOSTED_VLLM_API_BASE"):
        LLM(model="hosted_vllm/qwen")._build_completion_params(messages=MESSAGES)


@pytest.mark.parametrize("model", MODELS)
def test_the_address_in_the_litellm_settings_counts(model, monkeypatch, hosts):
    import litellm
    monkeypatch.setattr(litellm, "api_base", URL)
    assert _completion_url(model, hosts) == {"localhost"}


def test_a_proxy_for_all_models_counts(monkeypatch, hosts):
    monkeypatch.setenv("USE_LITELLM_PROXY", "true")
    monkeypatch.setenv("LITELLM_PROXY_API_BASE", URL)
    monkeypatch.setenv("LITELLM_PROXY_API_KEY", "k")
    assert _completion_url("hosted_vllm/qwen", hosts) == {"localhost"}


def test_a_failover_profile_needs_an_address_too():
    llm = LLM(model="gpt-4o-mini")
    kwargs = {"model": "gpt-4o-mini", "messages": MESSAGES}
    with pytest.raises(ValueError, match="no address is set"):
        llm._apply_profile_to_kwargs(AuthProfile(name="p", provider="vllm", api_key="k", model=MODELS[0]), kwargs)


@pytest.mark.parametrize("model", ["gpt-4o-mini", "groq/llama-3.3-70b-versatile", "ollama/qwen"])
def test_other_models_are_unchanged(model):
    assert LLM(model=model)._build_completion_params(messages=MESSAGES)["model"] == model
