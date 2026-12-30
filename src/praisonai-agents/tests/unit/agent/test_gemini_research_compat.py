"""Compatibility tests for Gemini Deep Research across google-genai 1.x and 2.x."""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import praisonaiagents.agent.deep_research_agent as research_module
from praisonaiagents.agent.deep_research_agent import DeepResearchAgent


def _completed_interaction(text="FULL REPORT"):
    return SimpleNamespace(
        id="interaction-1",
        status="completed",
        output_text=text,
        steps=[],
    )


def _steps_interaction(text="STEP REPORT"):
    return SimpleNamespace(
        id="interaction-2",
        status="completed",
        output_text="",
        steps=[
            SimpleNamespace(type="model_output", content=[SimpleNamespace(text=text)]),
        ],
    )


def _gemini_agent(client, **kwargs):
    agent = DeepResearchAgent(
        model="deep-research-pro-preview-12-2025",
        api_key="test-key",
        verbose=False,
        **kwargs,
    )
    agent._gemini_client = client
    return agent


def test_parse_gemini_response_reads_output_text_and_steps():
    agent = _gemini_agent(MagicMock())

    assert (
        agent._parse_gemini_response(_completed_interaction()).report == "FULL REPORT"
    )
    assert agent._parse_gemini_response(_steps_interaction()).report == "STEP REPORT"


def test_gemini_sync_and_async_share_a_valid_interactions_payload():
    client = MagicMock()
    client.interactions.create.return_value = SimpleNamespace(id="interaction-1")
    client.interactions.get.return_value = _completed_interaction()
    agent = _gemini_agent(client, instructions="System prompt")
    expected_tools = [{"type": "file_search", "file_search_store_names": ["store-1"]}]

    sync_result = agent.research(
        "question",
        instructions="Research instructions",
        file_search=True,
        file_search_stores=["store-1"],
        stream=False,
    )
    sync_params = client.interactions.create.call_args.kwargs

    client.interactions.create.reset_mock()
    client.interactions.get.return_value = _completed_interaction("ASYNC REPORT")
    async_result = asyncio.run(
        agent.aresearch(
            "question",
            instructions="Research instructions",
            file_search=True,
            file_search_stores=["store-1"],
        )
    )
    async_params = client.interactions.create.call_args.kwargs

    assert sync_result.report == "FULL REPORT"
    assert async_result.report == "ASYNC REPORT"
    assert async_params == sync_params
    assert sync_params == {
        "input": "Research instructions\n\nquestion",
        "agent": agent.model,
        "background": True,
        "tools": expected_tools,
    }
    for invalid_key in ("query", "file_search", "instructions", "model"):
        assert invalid_key not in async_params


@pytest.mark.parametrize(
    "start_event,delta_event,complete_event",
    [
        ("interaction.start", "content.delta", "interaction.complete"),
        ("interaction.created", "step.delta", "interaction.completed"),
    ],
)
def test_gemini_streaming_accepts_old_and_new_event_names(
    start_event, delta_event, complete_event
):
    client = MagicMock()
    client.interactions.create.return_value = [
        SimpleNamespace(
            event_type=start_event,
            interaction=SimpleNamespace(id="interaction-1"),
            event_id="event-1",
        ),
        SimpleNamespace(
            event_type=delta_event,
            delta=SimpleNamespace(type="text", text="streamed "),
        ),
        SimpleNamespace(event_type=complete_event, event_id="event-2"),
    ]
    client.interactions.get.return_value = _steps_interaction("FINAL REPORT")
    agent = _gemini_agent(client)

    result = agent.research("stream question", stream=True)

    assert result.report == "FINAL REPORT"
    assert result.interaction_id == "interaction-2"


def test_gemini_resume_accepts_new_event_names(monkeypatch):
    monkeypatch.setattr(research_module.time, "sleep", lambda *_: None)

    def interrupted_stream():
        yield SimpleNamespace(
            event_type="interaction.created",
            interaction=SimpleNamespace(id="interaction-1"),
            event_id="event-1",
        )
        raise RuntimeError("connection dropped")

    client = MagicMock()
    client.interactions.create.return_value = interrupted_stream()
    finished = _completed_interaction("RESUMED REPORT")

    def fake_get(*args, **kwargs):
        if kwargs.get("stream"):
            return iter(
                [
                    SimpleNamespace(
                        event_type="step.delta",
                        delta=SimpleNamespace(type="text", text="partial "),
                    ),
                    SimpleNamespace(event_type="interaction.completed"),
                ]
            )
        return finished

    client.interactions.get.side_effect = fake_get
    agent = _gemini_agent(client)

    result = agent.research("resume question", stream=True)

    assert result.report == "RESUMED REPORT"
    assert client.interactions.get.call_args_list[0].kwargs["id"] == "interaction-1"


@pytest.mark.parametrize("method", ["clarify", "rewrite_query"])
def test_gemini_helpers_read_output_text_and_steps(method):
    client = MagicMock()
    client.interactions.create.side_effect = [
        SimpleNamespace(output_text="OUTPUT TEXT"),
        _steps_interaction("STEPS TEXT"),
    ]
    agent = _gemini_agent(client)

    assert getattr(agent, method)("topic") == "OUTPUT TEXT"
    assert getattr(agent, method)("topic") == "STEPS TEXT"


def test_gemini_resume_clean_stream_end_consumes_retry_budget(monkeypatch):
    monkeypatch.setattr(research_module.time, "sleep", lambda *_: None)

    class _BudgetExceeded(BaseException):
        pass

    def interrupted_stream():
        yield SimpleNamespace(
            event_type="interaction.created",
            interaction=SimpleNamespace(id="interaction-1"),
            event_id="event-1",
        )
        raise RuntimeError("connection dropped")

    client = MagicMock()
    client.interactions.create.return_value = interrupted_stream()
    stream_attempts = 0

    def fake_get(*args, **kwargs):
        nonlocal stream_attempts
        if kwargs.get("stream"):
            stream_attempts += 1
            if stream_attempts > 3:
                raise _BudgetExceeded("resume retried past the retry budget")
            return iter([])
        return _completed_interaction("POLLED REPORT")

    client.interactions.get.side_effect = fake_get
    agent = _gemini_agent(client)

    result = agent.research("resume question", stream=True)

    assert result.report == "POLLED REPORT"
    assert stream_attempts == 3


CURRENT = "deep-research-preview-04-2026"


@pytest.mark.parametrize("choice", [
    {"model": "deep-research-pro"},
    {"model": "deep-research-pro-preview-12-2025"},
    {"provider": "gemini"},
    {"model": CURRENT},
], ids=["old-name", "ended-name", "provider-only", "current-name"])
def test_gemini_asks_for_a_research_agent_that_is_still_offered(choice):
    client = MagicMock()
    client.interactions.create.return_value = SimpleNamespace(id="interaction-1")
    client.interactions.get.return_value = _completed_interaction()
    agent = DeepResearchAgent(api_key="test-key", verbose=False, **choice)
    agent._gemini_client = client

    agent.research("a question", stream=False)
    agent.research("a question", model="deep-research-pro", stream=False)

    assert agent.provider.value == "gemini"
    assert [c.kwargs["agent"] for c in client.interactions.create.call_args_list] == [CURRENT, CURRENT]


@pytest.mark.parametrize("model", ["o3-deep-research", "o4-mini-deep-research", "gpt-5.6-sol"])
def test_openai_research_models_stay_with_openai(model):
    assert DeepResearchAgent(model=model, api_key="test-key", verbose=False).provider.value == "openai"
