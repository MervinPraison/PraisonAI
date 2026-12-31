"""Unit tests verifying DeepResearchAgent sync/async/streaming request & parsing parity."""

import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import praisonaiagents.agent.deep_research_agent as research_module
from praisonaiagents.agent.deep_research_agent import DeepResearchAgent


def _rich_openai_response(text: str = "Final report"):
    return SimpleNamespace(
        id="resp_42",
        status="completed",
        output=[
            SimpleNamespace(
                type="reasoning",
                summary=[SimpleNamespace(text="Checked primary sources")],
            ),
            SimpleNamespace(
                type="web_search_call",
                status="completed",
                action={"queries": ["quantum error correction", "fault tolerance"]},
            ),
            SimpleNamespace(
                type="code_interpreter_call",
                input="print(2 + 2)",
                output="4",
            ),
            SimpleNamespace(
                type="mcp_call",
                name="lookup",
                server_label="docs",
                arguments={"id": "doc-1"},
            ),
            SimpleNamespace(
                type="message",
                content=[
                    SimpleNamespace(
                        text=text,
                        annotations=[
                            SimpleNamespace(
                                title="Nature Paper",
                                url="https://example.org/paper",
                                start_index=0,
                                end_index=5,
                            )
                        ],
                    )
                ],
            ),
        ],
    )


def _assert_same_parsed_response(actual, expected):
    assert actual.report == expected.report
    assert actual.citations == expected.citations
    assert actual.reasoning_steps == expected.reasoning_steps
    assert actual.web_searches == expected.web_searches
    assert actual.code_executions == expected.code_executions
    assert actual.mcp_calls == expected.mcp_calls
    assert actual.provider == expected.provider
    assert actual.interaction_id == expected.interaction_id


async def test_openai_sync_stream_and_async_send_identical_payloads_and_parse_equally():
    agent = DeepResearchAgent(
        api_key="test-key",
        instructions="Default instructions",
        summary_mode="concise",
        enable_web_search=True,
        enable_code_interpreter=False,
        mcp_servers=[{"label": "agent_mcp", "url": "https://agent.example/mcp"}],
        verbose=False,
    )
    sync_client = MagicMock()
    async_client = AsyncMock()
    agent._openai_client = sync_client
    agent._async_openai_client = async_client

    response = _rich_openai_response("Synthesized report")
    call_kwargs = dict(
        query="Compare quantum processors",
        instructions="Custom instructions",
        model="gpt-5.6-sol",
        summary_mode="detailed",
        web_search=True,
        code_interpreter=True,
        mcp_servers=[{"label": "call_mcp", "url": "https://call.example/mcp", "require_approval": "always"}],
        file_ids=["file_1"],
    )

    sync_client.responses.create.return_value = response
    sync_res = agent.research(**call_kwargs, stream=False)
    sync_sent = sync_client.responses.create.call_args.kwargs

    sync_client.responses.create.reset_mock()
    sync_client.responses.create.return_value = [
        SimpleNamespace(type="response.completed", response=response)
    ]
    stream_res = agent.research(**call_kwargs, stream=True)
    stream_sent = sync_client.responses.create.call_args.kwargs

    async_client.responses.create.return_value = response
    async_res = await agent.aresearch(**call_kwargs)
    async_sent = async_client.responses.create.call_args.kwargs

    assert stream_sent.pop("stream") is True
    assert sync_sent == stream_sent == async_sent
    assert sync_sent == {
        "model": "gpt-5.6-sol",
        "input": [
            {"role": "developer", "content": [{"type": "input_text", "text": "Custom instructions"}]},
            {"role": "user", "content": [{"type": "input_text", "text": "Compare quantum processors"}]},
        ],
        "reasoning": {"summary": "detailed"},
        "tools": [
            {"type": "web_search_preview"},
            {"type": "code_interpreter", "container": {"type": "auto", "file_ids": ["file_1"]}},
            {
                "type": "mcp",
                "server_label": "call_mcp",
                "server_url": "https://call.example/mcp",
                "require_approval": "always",
            },
            {
                "type": "mcp",
                "server_label": "agent_mcp",
                "server_url": "https://agent.example/mcp",
                "require_approval": "never",
            },
        ],
    }

    _assert_same_parsed_response(sync_res, stream_res)
    _assert_same_parsed_response(sync_res, async_res)
    assert len(sync_res.citations) == 1
    assert sync_res.citations[0].url == "https://example.org/paper"


async def test_openai_sync_and_async_omit_tools_identically_when_disabled():
    agent = DeepResearchAgent(
        api_key="test-key",
        enable_web_search=False,
        enable_code_interpreter=False,
        verbose=False,
    )
    agent._openai_client = MagicMock()
    agent._async_openai_client = AsyncMock()
    response = _rich_openai_response("No tools report")
    agent._openai_client.responses.create.return_value = response
    agent._async_openai_client.responses.create.return_value = response

    agent.research("plain question", stream=False)
    await agent.aresearch("plain question")

    sync_sent = agent._openai_client.responses.create.call_args.kwargs
    async_sent = agent._async_openai_client.responses.create.call_args.kwargs
    assert sync_sent == async_sent
    assert sync_sent["tools"] is None


async def test_litellm_sync_and_async_send_identical_payloads_and_parse_equally(monkeypatch):
    response = _rich_openai_response("LiteLLM report")
    fake_litellm = SimpleNamespace(
        responses=MagicMock(return_value=response),
        aresponses=AsyncMock(return_value=response),
    )
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    agent = DeepResearchAgent(
        api_key="test-key",
        provider="litellm",
        instructions="Agent prompt",
        mcp_servers=[{"label": "base", "url": "https://base.example/mcp"}],
        verbose=False,
    )
    call_kwargs = dict(
        query="Analyze battery density trends",
        instructions="Override prompt",
        model="gpt-5.6-sol",
        web_search=True,
        code_interpreter=True,
        mcp_servers=[{"label": "extra", "url": "https://extra.example/mcp"}],
        file_ids=["f_9"],
    )

    sync_res = agent.research(**call_kwargs, stream=False)
    async_res = await agent.aresearch(**call_kwargs)

    sync_sent = fake_litellm.responses.call_args.kwargs
    async_sent = fake_litellm.aresponses.call_args.kwargs

    assert sync_sent == async_sent
    assert sync_sent == {
        "model": "gpt-5.6-sol",
        "input": "Override prompt\n\nAnalyze battery density trends",
        "tools": [
            {"type": "web_search_preview"},
            {"type": "code_interpreter", "container": {"type": "auto", "file_ids": ["f_9"]}},
            {
                "type": "mcp",
                "server_label": "extra",
                "server_url": "https://extra.example/mcp",
                "require_approval": "never",
            },
            {
                "type": "mcp",
                "server_label": "base",
                "server_url": "https://base.example/mcp",
                "require_approval": "never",
            },
        ],
    }
    _assert_same_parsed_response(sync_res, async_res)


async def test_gemini_sync_stream_and_async_share_base_payload():
    agent = DeepResearchAgent(
        model="deep-research-pro",
        api_key="test-key",
        instructions="Default Gemini prompt",
        enable_file_search=True,
        file_search_stores=["store-a"],
        verbose=False,
    )
    client = MagicMock()
    agent._gemini_client = client
    completed = SimpleNamespace(id="i-1", status="completed", output_text="Gemini report", steps=[])

    client.interactions.create.return_value = SimpleNamespace(id="i-1")
    client.interactions.get.return_value = completed
    sync_res = agent.research("topic", instructions="Custom", stream=False)
    sync_sent = client.interactions.create.call_args.kwargs

    client.interactions.create.reset_mock()
    client.interactions.create.return_value = [
        SimpleNamespace(event_type="interaction.start", interaction=SimpleNamespace(id="i-1")),
        SimpleNamespace(event_type="interaction.complete"),
    ]
    stream_res = agent.research("topic", instructions="Custom", stream=True)
    stream_sent = dict(client.interactions.create.call_args.kwargs)

    client.interactions.create.reset_mock()
    client.interactions.create.return_value = SimpleNamespace(id="i-1")
    async_res = await agent.aresearch("topic", instructions="Custom")
    async_sent = client.interactions.create.call_args.kwargs

    assert stream_sent.pop("stream") is True
    assert stream_sent.pop("agent_config") == {"type": "deep-research", "thinking_summaries": "auto"}
    assert "timeout" in stream_sent
    stream_sent.pop("timeout")
    assert sync_sent == stream_sent == async_sent
    assert sync_res.report == stream_res.report == async_res.report == "Gemini report"


@pytest.mark.parametrize("status, match", [("failed", "failed"), ("cancelled", "cancelled")])
async def test_gemini_sync_and_async_poll_errors_match(status, match):
    agent = DeepResearchAgent(
        model="deep-research-pro",
        api_key="test-key",
        verbose=False,
        poll_interval=0,
    )
    client = MagicMock()
    client.interactions.create.return_value = SimpleNamespace(id="i-err")
    client.interactions.get.return_value = SimpleNamespace(id="i-err", status=status, error="boom")
    agent._gemini_client = client

    with pytest.raises(RuntimeError, match=match):
        agent.research("topic", stream=False)

    with pytest.raises(RuntimeError, match=match):
        await agent.aresearch("topic")


def test_gemini_resumed_stream_handles_thought_summary_text_like_initial_stream(monkeypatch):
    monkeypatch.setattr(research_module.time, "sleep", lambda *_: None)

    def interrupted_stream():
        yield SimpleNamespace(
            event_type="interaction.start",
            interaction=SimpleNamespace(id="i-resume"),
            event_id="e-1",
        )
        yield SimpleNamespace(
            event_type="content.delta",
            event_id="e-2",
            delta=SimpleNamespace(type="thought_summary", text="Initial thought"),
        )
        raise ConnectionError("dropped")

    client = MagicMock()
    client.interactions.create.return_value = interrupted_stream()

    def fake_get(*args, **kwargs):
        if kwargs.get("stream"):
            return iter([
                SimpleNamespace(
                    event_type="step.delta",
                    event_id="e-3",
                    delta=SimpleNamespace(type="thought_summary", text="Resumed thought"),
                ),
                SimpleNamespace(
                    event_type="step.delta",
                    event_id="e-4",
                    delta=SimpleNamespace(type="text", text="Resumed text"),
                ),
                SimpleNamespace(event_type="interaction.completed"),
            ])
        return SimpleNamespace(id="i-resume", status="completed", output_text="", steps=[])

    client.interactions.get.side_effect = fake_get
    agent = DeepResearchAgent(model="deep-research-pro", api_key="test-key", verbose=False)
    agent._gemini_client = client

    result = agent.research("topic", stream=True)

    assert result.report == "Resumed text"
    assert [step.text for step in result.reasoning_steps] == ["Initial thought", "Resumed thought"]


async def test_litellm_missing_package_error_matches_sync_and_async(monkeypatch):
    monkeypatch.setitem(sys.modules, "litellm", None)
    agent = DeepResearchAgent(api_key="test-key", provider="litellm", verbose=False)

    with pytest.raises(ImportError, match="litellm package"):
        agent.research("topic", stream=False)

    with pytest.raises(ImportError, match="litellm package"):
        await agent.aresearch("topic")


async def test_gemini_sync_and_async_poll_timeout_match(monkeypatch):
    now = {"t": 0.0}
    monkeypatch.setattr(research_module.time, "time", lambda: now["t"])

    def advance(_seconds):
        now["t"] += 10.0

    async def advance_async(_seconds):
        now["t"] += 10.0

    monkeypatch.setattr(research_module.time, "sleep", advance)
    monkeypatch.setattr(research_module.asyncio, "sleep", advance_async)

    agent = DeepResearchAgent(
        model="deep-research-pro",
        api_key="test-key",
        verbose=False,
        poll_interval=1,
        max_wait_time=5,
    )
    client = MagicMock()
    client.interactions.create.return_value = SimpleNamespace(id="i-slow")
    client.interactions.get.return_value = SimpleNamespace(id="i-slow", status="in_progress")
    agent._gemini_client = client

    with pytest.raises(TimeoutError, match="5s"):
        agent.research("topic", stream=False)

    now["t"] = 0.0
    with pytest.raises(TimeoutError, match="5s"):
        await agent.aresearch("topic")


@pytest.mark.parametrize("method", ["clarify", "rewrite_query"])
def test_prompt_helpers_share_provider_dispatch(method):
    openai_agent = DeepResearchAgent(api_key="test-key", verbose=False)
    openai_agent._openai_client = MagicMock()
    openai_agent._openai_client.responses.create.return_value = SimpleNamespace(output_text="openai-out")

    assert getattr(openai_agent, method)("quantum computing", model="custom-openai") == "openai-out"
    sent = openai_agent._openai_client.responses.create.call_args.kwargs
    assert sent["model"] == "custom-openai"
    assert sent["input"] == "quantum computing"
    assert sent["instructions"]

    gemini_agent = DeepResearchAgent(model="deep-research-pro", api_key="test-key", verbose=False)
    gemini_agent._gemini_client = MagicMock()
    gemini_agent._gemini_client.interactions.create.return_value = SimpleNamespace(
        output_text="gemini-out", steps=[],
    )

    assert getattr(gemini_agent, method)("quantum computing", model="custom-gemini") == "gemini-out"
    g_sent = gemini_agent._gemini_client.interactions.create.call_args.kwargs
    assert g_sent["model"] == "custom-gemini"
    assert "User query: quantum computing" in g_sent["input"]

