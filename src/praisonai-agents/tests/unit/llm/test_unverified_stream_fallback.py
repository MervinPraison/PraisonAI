"""Unit tests for automatic unverified-organization streaming fallback
across error_classifier, OpenAIClient (Responses API & Chat Completions),
and LLM (LiteLLM Responses API & Chat Completions).
"""

import asyncio
import logging
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

os.environ.setdefault("OPENAI_API_KEY", "sk-test-not-real")

from praisonaiagents.llm.error_classifier import is_unverified_stream_error
from praisonaiagents.llm.openai_client import OpenAIClient
from praisonaiagents.streaming.events import StreamEventType


OPENAI_UNVERIFIED_MSG = (
    "Error code: 400 - {'error': {'message': 'Your organization must be verified to stream "
    "this model. Please go to: https://platform.openai.com/settings/organization/general "
    "and click on Verify Organization.', 'type': 'invalid_request_error', "
    "'param': 'stream', 'code': 'unsupported_value'}}"
)

UNRELATED_400_MSG = (
    "Error code: 400 - {'error': {'message': 'Invalid parameter: temperature must be <= 2', "
    "'type': 'invalid_request_error'}}"
)


def _fake_chat_completion(content="Hello from fallback", tool_calls=None, model="gpt-6-luna"):
    return SimpleNamespace(
        id="chatcmpl_fb_1",
        created=1700000000,
        model=model,
        system_fingerprint=None,
        choices=[
            SimpleNamespace(
                index=0,
                finish_reason="tool_calls" if tool_calls else "stop",
                message=SimpleNamespace(
                    role="assistant",
                    content=content,
                    refusal=None,
                    reasoning_content=None,
                    tool_calls=tool_calls,
                ),
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            prompt_tokens_details=None,
        ),
    )


def _fake_responses_obj(text="Responses fallback ok", model="gpt-6-luna"):
    return SimpleNamespace(
        id="resp_fb_1",
        model=model,
        status="completed",
        output=[
            SimpleNamespace(
                type="message",
                content=[SimpleNamespace(type="output_text", text=text)],
            )
        ],
        usage=SimpleNamespace(input_tokens=12, output_tokens=6, total_tokens=18),
    )


class TestIsUnverifiedStreamError:
    """Positive and negative detection tests for is_unverified_stream_error."""

    @pytest.mark.parametrize(
        "exc",
        [
            Exception(OPENAI_UNVERIFIED_MSG),
            ValueError("Your org MUST BE VERIFIED TO STREAM this model"),
            RuntimeError("Organization is not verified for stream requests"),
        ],
    )
    def test_positive_cases(self, exc):
        assert is_unverified_stream_error(exc) is True

    def test_chained_cause_positive(self):
        root = ValueError(OPENAI_UNVERIFIED_MSG)
        wrapped = RuntimeError("stream failed")
        wrapped.__cause__ = root
        assert is_unverified_stream_error(wrapped) is True

    @pytest.mark.parametrize(
        "exc",
        [
            Exception(UNRELATED_400_MSG),
            Exception("400 Bad Request: model not found"),
            Exception("429 Rate limit exceeded"),
            Exception("Organization verified successfully"),
            Exception("Stream verified checksum"),
            Exception("Organization stream quota exceeded"),
        ],
    )
    def test_negative_cases(self, exc):
        assert is_unverified_stream_error(exc) is False

    def test_implicit_context_not_false_positive(self):
        err = None
        try:
            try:
                raise ValueError(OPENAI_UNVERIFIED_MSG)
            except ValueError:
                raise RuntimeError(UNRELATED_400_MSG)
        except RuntimeError as caught:
            err = caught
        assert err is not None
        assert is_unverified_stream_error(err) is False


class TestOpenAIClientStreamFallback:
    """OpenAIClient Responses API & Chat Completions streaming fallback."""

    def _make_client(self):
        client = OpenAIClient(api_key="sk-test")
        client._sync_client = MagicMock()
        client._async_client = MagicMock()
        return client

    def test_responses_api_sync_fallback(self, caplog):
        client = self._make_client()
        client._sync_client.responses.create.side_effect = [
            Exception(OPENAI_UNVERIFIED_MSG),
            _fake_responses_obj("Luna sync responses"),
        ]
        events = []

        with caplog.at_level(logging.INFO):
            resp = client.process_stream_response(
                messages=[{"role": "user", "content": "hi"}],
                model="gpt-6-luna",
                stream_callback=events.append,
                emit_events=True,
                reasoning_effort="medium",
            )

        assert resp is not None
        assert resp.choices[0].message.content == "Luna sync responses"
        assert client._sync_client.responses.create.call_count == 2
        retry_kwargs = client._sync_client.responses.create.call_args_list[1].kwargs
        assert retry_kwargs["stream"] is False
        assert retry_kwargs["reasoning"] == {"effort": "medium"}
        assert any(e.type == StreamEventType.FIRST_TOKEN and e.content == "Luna sync responses" for e in events)
        assert any(
            "https://platform.openai.com/settings/organization/general" in rec.message
            for rec in caplog.records
            if rec.levelno == logging.INFO
        )

    def test_responses_api_async_fallback(self, caplog):
        client = self._make_client()
        order = []

        async def _create(**kw):
            order.append(("create", kw.get("stream")))
            if kw.get("stream") is not False:
                raise Exception(OPENAI_UNVERIFIED_MSG)
            return _fake_responses_obj("Luna async responses")

        before_request = AsyncMock(side_effect=lambda: order.append(("before_request", None)))
        client._async_client.responses.create = AsyncMock(side_effect=_create)
        events = []

        with caplog.at_level(logging.INFO):
            resp = asyncio.run(
                client.process_stream_response_async(
                    messages=[{"role": "user", "content": "hi"}],
                    model="gpt-6-luna",
                    stream_callback=events.append,
                    emit_events=True,
                    _before_request=before_request,
                )
            )

        assert resp is not None
        assert resp.choices[0].message.content == "Luna async responses"
        assert client._async_client.responses.create.call_count == 2
        assert client._async_client.responses.create.call_args_list[1].kwargs["stream"] is False
        assert before_request.await_count == 2
        assert order == [
            ("before_request", None),
            ("create", None),
            ("before_request", None),
            ("create", False),
        ]
        assert any(e.type == StreamEventType.FIRST_TOKEN for e in events)

    def test_chat_completions_sync_fallback_and_log_once(self, caplog):
        client = self._make_client()
        client._use_responses_api = lambda _m: False
        client._sync_client.chat.completions.create.side_effect = [
            Exception(OPENAI_UNVERIFIED_MSG),
            _fake_chat_completion("Fallback chat text", model="gpt-4o"),
            Exception(OPENAI_UNVERIFIED_MSG),
            _fake_chat_completion("Second turn text", model="gpt-4o"),
        ]
        events = []
        schema = {"type": "json_object"}
        tools = [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}]

        with caplog.at_level(logging.INFO):
            r1 = client.process_stream_response(
                messages=[{"role": "user", "content": "hi"}],
                model="gpt-4o",
                tools=tools,
                response_format=schema,
                stream_callback=events.append,
                emit_events=True,
            )
            r2 = client.process_stream_response(
                messages=[{"role": "user", "content": "again"}],
                model="gpt-4o",
            )

        assert r1 is not None and r1.choices[0].message.content == "Fallback chat text"
        assert r2 is not None and r2.choices[0].message.content == "Second turn text"
        assert client._sync_client.chat.completions.create.call_count == 4
        retry_kwargs = client._sync_client.chat.completions.create.call_args_list[1].kwargs
        assert retry_kwargs["stream"] is False
        assert "stream_options" not in retry_kwargs
        assert retry_kwargs["tools"] == tools
        assert retry_kwargs["response_format"] == schema
        assert any(e.type == StreamEventType.FIRST_TOKEN and e.content == "Fallback chat text" for e in events)
        info_logs = [
            rec for rec in caplog.records
            if rec.levelno == logging.INFO and "not verified for streaming" in rec.message
        ]
        assert len(info_logs) == 1

    def test_chat_completions_async_fallback(self):
        client = self._make_client()
        client._use_responses_api = lambda _m: False
        order = []

        async def _create(**kw):
            order.append(("create", kw.get("stream")))
            if kw.get("stream"):
                raise Exception(OPENAI_UNVERIFIED_MSG)
            return _fake_chat_completion("Async chat fallback", model="gpt-4o")

        before_request = AsyncMock(side_effect=lambda: order.append(("before_request", None)))
        client._async_client.chat.completions.create = AsyncMock(side_effect=_create)
        events = []
        resp = asyncio.run(
            client.process_stream_response_async(
                messages=[{"role": "user", "content": "hi"}],
                model="gpt-4o",
                stream_callback=events.append,
                emit_events=True,
                _before_request=before_request,
            )
        )
        assert resp is not None
        assert resp.choices[0].message.content == "Async chat fallback"
        retry_kwargs = client._async_client.chat.completions.create.call_args_list[1].kwargs
        assert retry_kwargs["stream"] is False
        assert "stream_options" not in retry_kwargs
        assert before_request.await_count == 2
        assert order == [
            ("before_request", None),
            ("create", True),
            ("before_request", None),
            ("create", False),
        ]
        assert any(e.type == StreamEventType.FIRST_TOKEN and e.content == "Async chat fallback" for e in events)

    def test_astream_or_fallback_honors_before_request_cancellation(self):
        client = self._make_client()
        client._use_responses_api = lambda _m: False
        before_request = AsyncMock(side_effect=[None, InterruptedError("cancelled")])
        client._async_client.chat.completions.create = AsyncMock(
            side_effect=[
                Exception(OPENAI_UNVERIFIED_MSG),
                _fake_chat_completion("Should not run", model="gpt-4o"),
            ]
        )
        with pytest.raises(InterruptedError, match="cancelled"):
            asyncio.run(
                client.process_stream_response_async(
                    messages=[{"role": "user", "content": "hi"}],
                    model="gpt-4o",
                    _before_request=before_request,
                )
            )
        assert before_request.await_count == 2
        assert client._async_client.chat.completions.create.await_count == 1

    def test_chat_completion_with_tools_stream_fallback(self):
        client = self._make_client()
        client._sync_client.chat.completions.create.side_effect = [
            Exception(OPENAI_UNVERIFIED_MSG),
            _fake_chat_completion("Stream generator fallback", model="gpt-4o"),
        ]
        chunks = list(
            client.chat_completion_with_tools_stream(
                messages=[{"role": "user", "content": "hi"}],
                model="gpt-4o",
            )
        )
        assert chunks == ["Stream generator fallback"]
        assert client._sync_client.chat.completions.create.call_count == 2
        assert client._sync_client.chat.completions.create.call_args_list[1].kwargs["stream"] is False

    def test_unrelated_400_not_retried(self):
        client = self._make_client()
        client._use_responses_api = lambda _m: False
        client._sync_client.chat.completions.create.side_effect = Exception(UNRELATED_400_MSG)
        resp = client.process_stream_response(
            messages=[{"role": "user", "content": "hi"}],
            model="gpt-4o",
        )
        assert resp is None
        assert client._sync_client.chat.completions.create.call_count == 1


class TestLLMLiteLLMStreamFallback:
    """LLM (LiteLLM) Responses API & Chat Completions streaming fallback."""

    def test_responses_api_sync_stream_fallback(self, caplog):
        litellm = pytest.importorskip("litellm")
        from praisonaiagents.llm.llm import LLM

        llm = LLM(model="openai/gpt-6-luna")
        events = []
        fake_resp = _fake_responses_obj("LiteLLM responses sync fallback")

        with patch.object(
            litellm,
            "responses",
            side_effect=[Exception(OPENAI_UNVERIFIED_MSG), fake_resp],
        ) as mock_responses, caplog.at_level(logging.INFO):
            text, tool_calls, final = llm._stream_responses_api(
                {"model": "openai/gpt-6-luna", "input": [{"role": "user", "content": "hi"}], "reasoning": {"effort": "low"}},
                stream_callback=events.append,
                emit_events=True,
            )

        assert text == "LiteLLM responses sync fallback"
        assert tool_calls is None
        assert final is fake_resp
        assert mock_responses.call_count == 2
        assert mock_responses.call_args_list[0].kwargs["stream"] is True
        assert mock_responses.call_args_list[1].kwargs["stream"] is False
        assert mock_responses.call_args_list[1].kwargs["reasoning"] == {"effort": "low"}
        assert any(e.type == StreamEventType.DELTA_TEXT and e.content == text for e in events)
        assert any("https://platform.openai.com/settings/organization/general" in r.message for r in caplog.records)

    def test_responses_api_events_yields_text_on_fallback(self):
        litellm = pytest.importorskip("litellm")
        from praisonaiagents.llm.llm import LLM

        llm = LLM(model="openai/gpt-6-luna")
        fake_resp = _fake_responses_obj("Yielded fallback text")
        with patch.object(
            litellm,
            "responses",
            side_effect=[Exception(OPENAI_UNVERIFIED_MSG), fake_resp],
        ):
            gen = llm._stream_responses_api_events(
                {"model": "openai/gpt-6-luna", "input": [{"role": "user", "content": "hi"}]}
            )
            yielded = list(gen)
        assert yielded == ["Yielded fallback text"]

    def test_responses_api_async_stream_fallback(self):
        litellm = pytest.importorskip("litellm")
        from praisonaiagents.llm.llm import LLM

        llm = LLM(model="openai/gpt-6-luna")
        events = []
        fake_resp = _fake_responses_obj("LiteLLM responses async fallback")

        with patch.object(
            litellm,
            "aresponses",
            new=AsyncMock(side_effect=[Exception(OPENAI_UNVERIFIED_MSG), fake_resp]),
        ) as mock_aresponses, patch.object(
            llm,
            "_track_token_usage",
            wraps=llm._track_token_usage,
        ) as mock_track:
            text, tool_calls, final = asyncio.run(
                llm._stream_responses_api_async(
                    {"model": "openai/gpt-6-luna", "input": [{"role": "user", "content": "hi"}]},
                    stream_callback=events.append,
                    emit_events=True,
                )
            )

        assert text == "LiteLLM responses async fallback"
        assert tool_calls is None
        assert final is fake_resp
        assert mock_aresponses.call_count == 2
        assert mock_aresponses.call_args_list[1].kwargs["stream"] is False
        assert mock_track.call_count == 0
        assert any(e.type == StreamEventType.DELTA_TEXT and e.content == text for e in events)

    def test_responses_api_get_response_fallback_tracks_tokens_once(self):
        litellm = pytest.importorskip("litellm")
        from praisonaiagents.llm.llm import LLM

        # Async path: get_response_async -> _stream_responses_api_async fallback -> _track_token_usage once
        llm_async = LLM(model="openai/gpt-6-luna")
        fake_async_resp = _fake_responses_obj("Async tracked once")
        with patch.object(
            litellm,
            "aresponses",
            new=AsyncMock(side_effect=[Exception(OPENAI_UNVERIFIED_MSG), fake_async_resp]),
        ), patch.object(
            llm_async,
            "_track_token_usage",
            wraps=llm_async._track_token_usage,
        ) as mock_track_async:
            out_async = asyncio.run(llm_async.get_response_async("hi", stream=True, verbose=False))

        assert out_async == "Async tracked once"
        assert mock_track_async.call_count == 1

        # Sync path: get_response -> _stream_responses_api fallback -> _track_token_usage once
        llm_sync = LLM(model="openai/gpt-6-luna")
        fake_sync_resp = _fake_responses_obj("Sync tracked once")
        with patch.object(
            litellm,
            "responses",
            side_effect=[Exception(OPENAI_UNVERIFIED_MSG), fake_sync_resp],
        ), patch.object(
            llm_sync,
            "_track_token_usage",
            wraps=llm_sync._track_token_usage,
        ) as mock_track_sync:
            out_sync = llm_sync.get_response("hi", stream=True, verbose=False)

        assert out_sync == "Sync tracked once"
        assert mock_track_sync.call_count == 1

    def test_responses_api_unrelated_400_raises_without_retry(self):
        litellm = pytest.importorskip("litellm")
        from praisonaiagents.llm.llm import LLM

        llm = LLM(model="openai/gpt-6-luna")
        error = litellm.BadRequestError(UNRELATED_400_MSG, "gpt-6-luna", "openai")  # as LiteLLM raises it
        with patch.object(litellm, "responses", side_effect=error) as mock_responses:
            with pytest.raises(Exception, match="Invalid parameter"):
                llm._stream_responses_api(
                    {"model": "openai/gpt-6-luna", "input": [{"role": "user", "content": "hi"}]}
                )
        assert mock_responses.call_count == 1

    def test_chat_completions_sync_fallback_preserves_params_and_tools(self, caplog):
        litellm = pytest.importorskip("litellm")
        from praisonaiagents.llm.llm import LLM

        llm = LLM(model="openai/gpt-6-luna")
        tc = SimpleNamespace(
            id="call_1",
            type="function",
            function=SimpleNamespace(name="get_weather", arguments='{"city":"NYC"}'),
        )
        fake_resp = _fake_chat_completion("Checking weather", tool_calls=[tc], model="openai/gpt-6-luna")

        with patch.object(
            litellm,
            "completion",
            side_effect=[Exception(OPENAI_UNVERIFIED_MSG), fake_resp],
        ) as mock_comp, caplog.at_level(logging.INFO):
            chunks = list(
                llm._completion_with_retry(
                    model="openai/gpt-6-luna",
                    messages=[{"role": "user", "content": "weather?"}],
                    stream=True,
                    stream_options={"include_usage": True},
                    reasoning_effort="none",
                    tools=[{"type": "function", "function": {"name": "get_weather"}}],
                )
            )

        assert len(chunks) == 1
        assert chunks[0].choices[0].delta.content == "Checking weather"
        assert chunks[0].choices[0].delta.tool_calls[0].function.name == "get_weather"
        assert mock_comp.call_count == 2
        retry_kwargs = mock_comp.call_args_list[1].kwargs
        assert retry_kwargs["stream"] is False
        assert "stream_options" not in retry_kwargs
        assert retry_kwargs["reasoning_effort"] == "none"
        assert any("https://platform.openai.com/settings/organization/general" in r.message for r in caplog.records)

    def test_chat_completions_async_fallback(self):
        litellm = pytest.importorskip("litellm")
        from praisonaiagents.llm.llm import LLM

        llm = LLM(model="openai/gpt-6-luna")
        fake_resp = _fake_chat_completion("Async litellm fallback", model="openai/gpt-6-luna")

        async def _run():
            stream = await llm._acompletion_with_retry(
                model="openai/gpt-6-luna",
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
                stream_options={"include_usage": True},
            )
            return [chunk async for chunk in stream]

        with patch.object(
            litellm,
            "acompletion",
            new=AsyncMock(side_effect=[Exception(OPENAI_UNVERIFIED_MSG), fake_resp]),
        ) as mock_acomp:
            chunks = asyncio.run(_run())

        assert len(chunks) == 1
        assert chunks[0].choices[0].delta.content == "Async litellm fallback"
        assert mock_acomp.call_count == 2
        retry_kwargs = mock_acomp.call_args_list[1].kwargs
        assert retry_kwargs["stream"] is False
        assert "stream_options" not in retry_kwargs

    def test_chat_completions_unrelated_400_raises_without_retry(self):
        litellm = pytest.importorskip("litellm")
        from praisonaiagents.llm.llm import LLM

        class _BadRequest400(Exception):
            status_code = 400

        llm = LLM(model="openai/gpt-6-luna")
        with patch.object(litellm, "completion", side_effect=_BadRequest400(UNRELATED_400_MSG)) as mock_comp:
            with pytest.raises(_BadRequest400, match="Invalid parameter"):
                llm._completion_with_retry(
                    model="openai/gpt-6-luna",
                    messages=[{"role": "user", "content": "hi"}],
                    stream=True,
                )
        assert mock_comp.call_count == 1
