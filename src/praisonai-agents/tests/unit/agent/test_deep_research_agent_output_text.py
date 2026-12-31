"""DeepResearchAgent response parsing through its public entry points."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError
from openai.types.responses import (
    Response,
    ResponseError,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseReasoningItem,
)
from openai.types.responses.response import IncompleteDetails

from praisonaiagents.agent.deep_research_agent import DeepResearchAgent
from praisonaiagents.errors import LLMError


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
                        annotations=[],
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


@pytest.fixture
def research_agent(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    agent = DeepResearchAgent(api_key="test-key", verbose=False)
    agent._openai_client = MagicMock()
    agent._async_openai_client = AsyncMock()
    return agent


@pytest.mark.parametrize("entry", ["sync", "async", "stream"])
@pytest.mark.parametrize("status, reason", [
    ("failed", "server_error"),
    ("incomplete", "max_output_tokens"),
])
async def test_unsuccessful_research_never_returns_a_report(research_agent, entry, status, reason):
    response = _make_reasoning_then_message_response("partial report")
    response.id = "resp_1"
    response.status = status
    if status == "failed":
        response.error = ResponseError(code=reason, message="private provider message")
    else:
        response.incomplete_details = IncompleteDetails(reason=reason)

    research_agent.async_openai_client.responses.create.return_value = response
    research_agent.openai_client.responses.create.return_value = [
        SimpleNamespace(type="response.output_text.delta", delta="partial report"),
        SimpleNamespace(type=f"response.{status}", response=response),
    ] if entry == "stream" else response

    with pytest.raises(LLMError, match=status) as caught:
        if entry == "async":
            await research_agent.aresearch("question")
        else:
            research_agent.research("question", stream=entry == "stream")
    assert caught.value.is_retryable is (status == "failed")
    if status == "incomplete":
        assert caught.value.context["partial_text"] == "partial report"
    assert reason in str(caught.value)
    assert "private provider message" not in str(caught.value)
    assert "partial report" not in str(caught.value)


@pytest.mark.parametrize("event", [
    SimpleNamespace(type="error", code="server_error", message="private provider message"),
    SimpleNamespace(type=None, event="error", data={"code": "server_error"}),
    SimpleNamespace(type="response.failed"),
    SimpleNamespace(type="response.incomplete"),
])
def test_stream_failure_without_a_response_stops_partial_output(research_agent, event):
    closed = False

    def stream():
        nonlocal closed
        try:
            yield SimpleNamespace(type="response.created", response=SimpleNamespace(id="resp_1"))
            yield SimpleNamespace(type="response.output_text.delta", delta="partial report")
            yield event
        finally:
            closed = True

    research_agent.openai_client.responses.create.return_value = stream()
    with pytest.raises(LLMError) as caught:
        research_agent.research("question")
    assert closed
    assert caught.value.run_id == "resp_1"
    if event.type == "response.incomplete":
        assert caught.value.context["partial_text"] == "partial report"
    if event.type in ("error", None):
        assert "server_error" in str(caught.value)


@pytest.mark.parametrize("failed", [False, True])
def test_stream_close_error_preserves_research_outcome(research_agent, caplog, failed):
    def stream():
        try:
            yield SimpleNamespace(type="response.created", response=SimpleNamespace(id="resp_1"))
            if failed:
                yield SimpleNamespace(type="error", code="server_error")
            else:
                response = _make_reasoning_then_message_response("complete report")
                yield SimpleNamespace(type="response.completed", response=response)
        finally:
            raise OSError("private transport details")

    research_agent.openai_client.responses.create.return_value = stream()
    if failed:
        with pytest.raises(LLMError, match="server_error") as caught:
            research_agent.research("question")
        assert caught.value.run_id == "resp_1"
        assert caught.value.is_retryable
    else:
        assert research_agent.research("question").report == "complete report"
    assert "Failed to close" in caplog.text
    assert "private transport details" not in caplog.text


def test_completed_event_with_cancelled_status_does_not_announce_success(research_agent, capsys):
    research_agent.verbose = True
    response = Response.model_construct(status="cancelled", output=[])
    research_agent.openai_client.responses.create.return_value = [
        SimpleNamespace(type="response.completed", response=response),
    ]
    with pytest.raises(LLMError, match="cancelled"):
        research_agent.research("question")
    assert "Research Complete" not in capsys.readouterr().out


@pytest.mark.parametrize("action", [SimpleNamespace(query="ice cores"), {"query": "ice cores"}])
def test_completed_research_keeps_the_search_query(research_agent, action):
    response = _make_reasoning_then_message_response("report")
    response.status = "completed"
    response.output.insert(0, SimpleNamespace(type="web_search_call", status="completed", action=action))
    research_agent.openai_client.responses.create.return_value = response

    result = research_agent.research("question", stream=False)

    assert result.report == "report"
    assert result.web_searches[0].query == "ice cores"


@pytest.mark.parametrize("action", [
    SimpleNamespace(query=None, queries=["ice cores", "glaciers"]),
    {"queries": ["ice cores", "glaciers"]},
])
def test_research_keeps_each_executed_query(research_agent, action):
    response = _make_reasoning_then_message_response("report")
    response.output.insert(0, SimpleNamespace(type="web_search_call", status="completed", action=action))
    research_agent.openai_client.responses.create.return_value = response

    result = research_agent.research("question", stream=False)

    assert [search.query for search in result.web_searches] == ["ice cores", "glaciers"]


@pytest.mark.parametrize("code, retryable", [
    ("server_error", True),
    ("rate_limit_exceeded", True),
    ("vector_store_timeout", True),
    ("invalid_prompt", False),
    ("image_content_policy_violation", False),
])
def test_failed_response_retry_policy(research_agent, code, retryable):
    research_agent.openai_client.responses.create.return_value = Response.model_construct(
        status="failed", error=ResponseError(code=code, message="private provider message"),
    )
    with pytest.raises(LLMError, match=code) as caught:
        research_agent.research("question", stream=False)
    assert caught.value.is_retryable is retryable


@pytest.mark.parametrize("failure", [APIConnectionError, APITimeoutError])
def test_stream_connection_loss_can_retry_with_the_response_id(research_agent, failure):
    def stream():
        yield SimpleNamespace(type="response.created", response=SimpleNamespace(id="resp_1"))
        raise failure(request=MagicMock())

    research_agent.openai_client.responses.create.return_value = stream()
    with pytest.raises(LLMError, match="connection lost") as caught:
        research_agent.research("question")
    assert caught.value.is_retryable
    assert caught.value.run_id == "resp_1"


@pytest.mark.parametrize("body, expected, retryable", [
    ({"code": "server_error"}, "server_error", True),
    ({"code": None, "type": "server_error"}, "server_error", True),
    ({"code": "invalid_prompt", "type": "server_error"}, "invalid_prompt", False),
    ({"type": "invalid_request_error"}, "Deep Research error", False),
])
def test_sdk_error_during_iteration_does_not_log_provider_text(
    research_agent, caplog, body, expected, retryable,
):
    def stream():
        yield SimpleNamespace(type="response.output_text.delta", delta="partial report")
        raise APIError("private provider message", request=MagicMock(), body=body)

    research_agent.openai_client.responses.create.return_value = stream()
    with pytest.raises(LLMError, match=expected) as caught:
        research_agent.research("question")

    assert "private provider message" not in str(caught.value)
    assert "private provider message" not in caplog.text
    assert caught.value.is_retryable is retryable


@pytest.mark.parametrize("partial", ["", "unfinished report"])
def test_stream_ending_without_completion_raises(research_agent, partial, capsys):
    research_agent.verbose = True
    events = [SimpleNamespace(type="response.created", response=SimpleNamespace(id="resp_1"))]
    if partial:
        events.append(SimpleNamespace(type="response.output_text.delta", delta=partial))
    research_agent.openai_client.responses.create.return_value = iter(events)

    with pytest.raises(LLMError, match="ended before response.completed") as caught:
        research_agent.research("question")

    assert caught.value.run_id == "resp_1"
    assert "unfinished report" not in str(caught.value)
    assert "Research Complete" not in capsys.readouterr().out


def test_explicit_completion_without_response_keeps_streamed_text(research_agent):
    research_agent.openai_client.responses.create.return_value = iter([
        SimpleNamespace(type="response.output_text.delta", delta="whole report"),
        SimpleNamespace(type="response.completed", response=None),
    ])

    assert research_agent.research("question").report == "whole report"


@pytest.mark.parametrize("failure, retryable", [
    (APIConnectionError(request=MagicMock()), True),
    (APIError("example provider detail", request=MagicMock(), body={"code": "invalid_request"}), False),
])
def test_error_opening_a_research_stream_uses_the_failure_contract(research_agent, failure, retryable, caplog):
    research_agent.openai_client.responses.create.side_effect = failure

    with pytest.raises(LLMError) as caught:
        research_agent.research("question", stream=True)

    assert caught.value.is_retryable is retryable
    assert "example provider detail" not in str(caught.value)
    assert "example provider detail" not in caplog.text
    research_agent.openai_client.responses.create.assert_called_once()


@pytest.mark.parametrize("open_stream", [True, False])
@pytest.mark.parametrize(
    ("status", "code", "retryable"),
    [
        (503, None, True),
        (429, None, True),
        (429, "insufficient_quota", False),
        (403, None, False),
        (400, None, False),
    ],
)
def test_research_stream_http_error_keeps_retry_policy(
    research_agent, caplog, open_stream, status, code, retryable,
):
    # The transport response API differs across OpenAI versions.
    failure = APIStatusError.__new__(APIStatusError, "private provider message")
    failure.message = "private provider message"
    failure.status_code = status
    failure.code = code
    create = research_agent.openai_client.responses.create
    if open_stream:
        create.side_effect = failure
    else:
        def stream():
            yield SimpleNamespace(
                type="response.created", response=SimpleNamespace(id="resp_1"),
            )
            raise failure

        create.return_value = stream()

    with pytest.raises(LLMError) as caught:
        research_agent.research("question", stream=True)

    assert caught.value.is_retryable is retryable
    if not open_stream:
        assert caught.value.run_id == "resp_1"
    assert "private provider message" not in str(caught.value)
    assert "private provider message" not in caplog.text
    create.assert_called_once()
