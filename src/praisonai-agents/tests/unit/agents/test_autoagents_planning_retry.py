"""AutoAgents planning: malformed replies are retried, and the configured endpoint is used."""
import json
from unittest.mock import MagicMock, patch

import pytest

from praisonaiagents.agents.autoagents import AutoAgents, AutoAgentsConfig

VALID = {
    "main_instruction": "Write about AI",
    "process_type": "sequential",
    "agents": [
        {
            "name": "Writer",
            "role": "Writer",
            "goal": "Write",
            "backstory": "Writes",
            "tools": [],
            "tasks": [
                {"name": "Write", "description": "Write it", "expected_output": "Text", "tools": []}
            ],
        }
    ],
}
STRING_TASKS = json.loads(json.dumps(VALID))
STRING_TASKS["agents"][0]["tasks"] = ["Write it"]
TRUNCATED = json.dumps(VALID)[:40]


def _build(**kwargs):
    with patch.object(AutoAgents, "_create_agents_and_tasks", return_value=([], [])), \
         patch("praisonaiagents.agents.agents.Agents.__init__", return_value=None):
        return AutoAgents(instructions="Write about AI", max_agents=1, **kwargs)


@pytest.mark.parametrize("first", [TRUNCATED, json.dumps(STRING_TASKS)], ids=["truncated", "string_tasks"])
def test_llm_route_retries_malformed_reply(first):
    llm = MagicMock()
    llm.get_response.side_effect = [first, json.dumps(VALID)]
    with patch("praisonaiagents.llm.supports_structured_outputs", return_value=False), \
         patch("praisonaiagents.agents.autoagents.LLM", return_value=llm):
        _build(llm="claude-3")
    assert llm.get_response.call_count == 2
    retry_prompt = llm.get_response.call_args_list[1].kwargs["prompt"]
    assert "PREVIOUS ATTEMPT FAILED!" in retry_prompt
    assert first in retry_prompt


def test_structured_route_retries_parse_error_without_stale_response():
    client = MagicMock()
    client.parse_structured_output.side_effect = [
        json.JSONDecodeError("Unterminated string", TRUNCATED, 10),
        AutoAgentsConfig(**VALID),
    ]
    with patch("praisonaiagents.llm.supports_structured_outputs", return_value=True), \
         patch("praisonaiagents.agents.autoagents.get_openai_client", return_value=client):
        _build(llm="gpt-4o")
    assert client.parse_structured_output.call_count == 2
    retry_prompt = client.parse_structured_output.call_args_list[1].kwargs["messages"][1]["content"]
    assert "PREVIOUS ATTEMPT FAILED!" in retry_prompt
    assert "Unterminated string" in retry_prompt
    assert "Your previous response was" not in retry_prompt


def test_last_attempt_keeps_original_exception_type():
    llm = MagicMock()
    llm.get_response.return_value = TRUNCATED
    with patch("praisonaiagents.llm.supports_structured_outputs", return_value=False), \
         patch("praisonaiagents.agents.autoagents.LLM", return_value=llm), \
         pytest.raises(json.JSONDecodeError):
        _build(llm="claude-3")
    assert llm.get_response.call_count == 3


def test_structured_route_uses_configured_endpoint():
    private = MagicMock()
    private.parse_structured_output.return_value = AutoAgentsConfig(**VALID)
    with patch("praisonaiagents.llm.supports_structured_outputs", return_value=True), \
         patch("praisonaiagents.agents.autoagents.OpenAIClient", return_value=private) as cls, \
         patch("praisonaiagents.agents.autoagents.get_openai_client") as shared:
        _build(llm="gpt-4o", base_url="http://127.0.0.1:9/v1", api_key="custom-key")
    cls.assert_called_once_with(api_key="custom-key", base_url="http://127.0.0.1:9/v1")
    shared.assert_not_called()
    private.parse_structured_output.assert_called_once()


KEY, URL, ENV_URL = "provider-key", "https://own.example/v1", "https://compatible.example/v1"


@pytest.mark.parametrize("model,own,env_url,route,sent_model", [
    # Another provider's model goes to that provider with its key.
    ("anthropic/claude-sonnet-4-5", {"api_key": KEY}, None, "llm", None),
    ("claude-sonnet-4-5", {"api_key": KEY}, None, "llm", "anthropic/claude-sonnet-4-5"),
    ("gemini/gemini-2.5-flash", {"api_key": KEY}, None, "llm", None),
    ("gemini-2.5-flash", {"api_key": KEY}, None, "llm", "gemini/gemini-2.5-flash"),
    ("gemini-2.5-flash", {}, None, "llm", None),
    ("us.anthropic.claude-sonnet-4-5-v1:0", {"api_key": KEY}, None, "llm", None),
    ("azure/gpt-4o", {"api_key": KEY, "base_url": URL}, None, "llm", None),
    ("openrouter/anthropic/claude-sonnet-4.5", {"api_key": KEY}, ENV_URL, "llm", None),
    ("claude-sonnet-4-5", {"base_url": URL}, None, "llm", None),
    ("anthropic/claude-sonnet-4-5", {}, None, "llm", None),
    # LiteLLM takes the openai/ prefix off.
    ("openai/gpt-4o", {"api_key": KEY, "base_url": URL}, None, "llm", None),
    ("openai/gpt-4o", {}, ENV_URL, "llm", None),
    # OpenAI's own names, and bare names on a compatible server from the environment.
    ("gpt-4o", {"api_key": KEY}, None, "private", None),
    ("my-model", {"api_key": KEY, "base_url": URL}, None, "private", None),
    ("claude-sonnet-4-5", {"api_key": KEY}, ENV_URL, "private", None),
    ("gpt-4o", {}, None, "shared", None),
    ("anthropic/claude-sonnet-4-5", {}, ENV_URL, "shared", None),
])
def test_planning_request_goes_to_the_provider_of_the_model(monkeypatch, model, own, env_url, route, sent_model):
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    if env_url:
        monkeypatch.setenv("OPENAI_BASE_URL", env_url)
    client = MagicMock()
    client.parse_structured_output.return_value = AutoAgentsConfig(**VALID)
    module = "praisonaiagents.agents.autoagents"
    with patch("praisonaiagents.llm.supports_structured_outputs", return_value=True), \
         patch(f"{module}.LLM") as llm, \
         patch(f"{module}.OpenAIClient", return_value=client) as private, \
         patch(f"{module}.get_openai_client", return_value=client) as shared:
        llm.return_value.get_response.return_value = json.dumps(VALID)
        _build(llm=model, **own)
    calls = {"llm": llm, "private": private, "shared": shared}
    assert [name for name, mock in calls.items() if mock.called] == [route]
    settings = {"api_key": own.get("api_key"), "base_url": own.get("base_url")}
    if route == "llm":
        llm.assert_called_once_with(model=sent_model or model, **settings)
    elif route == "private":
        private.assert_called_once_with(**settings)


@pytest.mark.parametrize("model,settings,env,sent_to", [
    ("claude-sonnet-4-5", {"api_key": KEY}, {}, "anthropic/claude-sonnet-4-5"),
    ("claude-sonnet-4-5", {}, {"ANTHROPIC_API_KEY": KEY}, "anthropic/claude-sonnet-4-5"),
    ("gemini-2.5-flash", {"api_key": KEY}, {}, "gemini/gemini-2.5-flash"),
    ("gemini-2.5-flash", {}, {"GEMINI_API_KEY": KEY}, "gemini/gemini-2.5-flash"),
    ("gemini-2.5-flash", {"api_key": KEY, "base_url": URL}, {}, "gemini-2.5-flash"),
    ("claude-compatible", {"api_key": KEY}, {"OPENAI_BASE_URL": ENV_URL}, None),
])
def test_the_agents_go_where_the_plan_went(monkeypatch, model, settings, env, sent_to):
    for name in ("OPENAI_API_BASE", "OPENAI_BASE_URL", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    planned = AutoAgentsConfig(**VALID)
    with patch.object(AutoAgents, "_generate_config", return_value=planned):
        team = AutoAgents(instructions="Write about AI", max_agents=1, llm=model, **settings)
    params = team.agents[0]._llm_init_params
    if sent_to is None:  # the agent's own client serves it
        assert (team.agents[0].llm, params) == (model, None)
    else:
        assert (params["model"], params.get("api_key")) == (sent_to, settings.get("api_key"))
