"""Unit tests for DeepResearchAgent.clarify() and rewrite_query() OpenAI response parsing."""

from unittest.mock import MagicMock

import pytest
from openai.types.responses import (
    Response,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseReasoningItem,
)

from praisonaiagents.agent.deep_research_agent import DeepResearchAgent


def _make_agent_with_mock_openai(response: Response):
    agent = DeepResearchAgent(model="o3-deep-research", api_key="test-key")
    mock_client = MagicMock()
    mock_client.responses.create.return_value = response
    agent._openai_client = mock_client
    return agent, mock_client


def _make_reasoning_then_message_response(text: str) -> Response:
    return Response.model_construct(
        output=[
            ResponseReasoningItem.model_construct(
                type="reasoning",
                content=None,
                summary=[],
            ),
            ResponseOutputMessage.model_construct(
                type="message",
                content=[
                    ResponseOutputText.model_construct(
                        type="output_text",
                        text=text,
                    )
                ],
            ),
        ]
    )


def test_rewrite_query_skips_reasoning_item_before_message():
    response = _make_reasoning_then_message_response("Detailed research instructions")
    agent, mock_client = _make_agent_with_mock_openai(response)

    result = agent.rewrite_query("quantum computing", model="gpt-5.6")

    assert result == "Detailed research instructions"
    mock_client.responses.create.assert_called_once()


def test_clarify_skips_reasoning_item_before_message():
    response = _make_reasoning_then_message_response("- What is your time frame?")
    agent, mock_client = _make_agent_with_mock_openai(response)

    result = agent.clarify("quantum computing", model="gpt-5.6")

    assert result == "- What is your time frame?"
    mock_client.responses.create.assert_called_once()


@pytest.mark.parametrize("method", ["clarify", "rewrite_query"])
def test_default_helper_model_is_not_a_retiring_snapshot(method):
    response = _make_reasoning_then_message_response("ok")
    agent, mock_client = _make_agent_with_mock_openai(response)

    getattr(agent, method)("quantum computing")

    assert mock_client.responses.create.call_args.kwargs["model"] == "gpt-6-luna"


@pytest.mark.parametrize("method", ["clarify", "rewrite_query"])
def test_gemini_default_helper_model_is_active(method):
    agent = DeepResearchAgent(model="deep-research-pro-preview-12-2025", api_key="test-key")
    mock_client = MagicMock()
    mock_output = MagicMock(text="ok")
    mock_client.interactions.create.return_value = MagicMock(outputs=[mock_output])
    agent._gemini_client = mock_client

    result = getattr(agent, method)("quantum computing")

    assert result == "ok"
    assert mock_client.interactions.create.call_args.kwargs["model"] == "gemini-3.8-flash"


@pytest.mark.parametrize("stream", [False, True])
def test_default_research_request_uses_a_current_model_with_web_search(stream):
    agent = DeepResearchAgent(api_key="test-key", verbose=False)
    response = _make_reasoning_then_message_response("report")
    response.output[1].content[0].annotations = []
    client = MagicMock()
    client.responses.create.return_value = (
        [MagicMock(type="response.completed", response=response)] if stream else response
    )
    agent._openai_client = client

    assert agent.research("quantum computing", stream=stream).report == "report"

    sent = client.responses.create.call_args.kwargs
    assert sent["model"] == "gpt-5.6-sol"
    assert sent["tools"] == [{"type": "web_search_preview"}]
    assert sent["reasoning"] == {"summary": "auto"}


def test_named_deep_research_model_is_still_sent():
    agent = DeepResearchAgent(model="o4-mini-deep-research", api_key="test-key")
    assert agent.model == "o4-mini-deep-research-2025-06-26"
