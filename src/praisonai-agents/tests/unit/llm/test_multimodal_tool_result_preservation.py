"""Unit tests verifying multimodal ToolResult image preservation across all 4 LLM tool loops.

Covers:
- Loop A: ``LLM.get_response_stream`` (initial batch + follow-up batch)
- Loop B: ``LLM.get_response`` (no ``json.dumps`` clobber of ``ToolResult``)
- Loop C: ``OpenAIClient.achat_completion_with_tools`` & ``chat_completion_with_tools_stream``
  (no ``_serialize_tool_result`` TypeError clobber of ``ToolResult``)
- Loop D: ``LLM`` Ollama provider (``get_response``, ``get_response_async``)
  and ``OllamaAdapter.format_tool_result_message`` preserving ``image_part`` screenshots.
"""

from __future__ import annotations

import asyncio
import base64
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

from praisonaiagents.llm.adapters import OllamaAdapter
from praisonaiagents.llm.llm import LLM
from praisonaiagents.llm.openai_client import OpenAIClient
from praisonaiagents.tools.base import image_part, multimodal_content, text_part


FAKE_PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRfake-screenshot-bytes"
EXPECTED_B64 = base64.b64encode(FAKE_PNG).decode("ascii")
EXPECTED_DATA_URI = f"data:image/png;base64,{EXPECTED_B64}"


class _AttrDict(dict):
    """Minimal ModelResponse-like dict supporting both attribute and key access."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


def _make_screenshot_result() -> Any:
    return multimodal_content(
        text_part('{"width": 1440, "height": 900, "frontmost_app": "Safari"}'),
        image_part(FAKE_PNG, mime="image/png", name="frame-1.png"),
        output={"width": 1440, "height": 900, "frontmost_app": "Safari"},
    )


def _find_image_urls(messages: List[Dict[str, Any]]) -> List[str]:
    urls: List[str] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    img = part.get("image_url")
                    if isinstance(img, dict) and img.get("url"):
                        urls.append(str(img["url"]))
    return urls


def _make_tool_call_obj(tc_id: str, name: str, arguments: str = "{}") -> _AttrDict:
    return _AttrDict(
        id=tc_id,
        type="function",
        function=_AttrDict(name=name, arguments=arguments),
    )


def _make_completion_response(content: str = "", tool_calls: Any = None) -> _AttrDict:
    msg = _AttrDict(role="assistant", content=content, tool_calls=tool_calls)
    choice = _AttrDict(
        index=0,
        message=msg,
        finish_reason="tool_calls" if tool_calls else "stop",
    )
    return _AttrDict(choices=[choice], usage=None)


def _make_stream_tool_call_chunks(tc_id: str, name: str, arguments: str = "{}") -> List[SimpleNamespace]:
    delta_tc = SimpleNamespace(
        index=0,
        id=tc_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )
    chunk1 = SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=[delta_tc]), finish_reason=None)]
    )
    chunk2 = SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=None), finish_reason="tool_calls")]
    )
    return [chunk1, chunk2]


def _make_stream_text_chunks(text: str) -> List[SimpleNamespace]:
    return [
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=text, tool_calls=None), finish_reason=None)]
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=None), finish_reason="stop")]
        ),
    ]


_OBSERVE_TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "observe_screen_visual",
            "description": "Capture a screenshot.",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]


class TestLoopBGetResponse:
    """Loop B: LLM.get_response must not clobber multimodal ToolResult before multimodal formatting."""

    def test_get_response_preserves_multimodal_tool_result_image(self) -> None:
        llm = LLM(model="anthropic/claude-sonnet-4-20250514", verbose=False)
        captured_messages: List[List[Dict[str, Any]]] = []

        def fake_completion(**kwargs: Any) -> Any:
            captured_messages.append([dict(m) for m in kwargs.get("messages", [])])
            if len(captured_messages) == 1:
                return _make_completion_response(
                    tool_calls=[_make_tool_call_obj("call_b1", "observe_screen_visual", "{}")]
                )
            return _make_completion_response(content="I see Safari on screen.")

        def execute_tool(name: str, args: Dict[str, Any], *extra: Any, **kw: Any) -> Any:
            assert name == "observe_screen_visual"
            return _make_screenshot_result()

        with patch.object(llm, "_completion_with_retry", side_effect=fake_completion):
            result = llm.get_response(
                prompt="What is on screen?",
                tools=_OBSERVE_TOOL_SCHEMA,
                execute_tool_fn=execute_tool,
                stream=False,
                verbose=False,
            )

        assert "Safari" in str(result)
        assert len(captured_messages) >= 2
        second_turn = captured_messages[1]
        image_urls = _find_image_urls(second_turn)
        assert EXPECTED_DATA_URI in image_urls
        # Tool reply must precede user multimodal follow-up
        tool_idx = next(i for i, m in enumerate(second_turn) if m.get("role") == "tool")
        user_mm_idx = next(
            i for i, m in enumerate(second_turn)
            if m.get("role") == "user" and isinstance(m.get("content"), list)
        )
        assert tool_idx < user_mm_idx


class TestLoopAGetResponseStream:
    """Loop A: LLM.get_response_stream must preserve multimodal ToolResult images."""

    def test_get_response_stream_preserves_multimodal_tool_result_image(self) -> None:
        llm = LLM(model="openai/gpt-4o", verbose=False)
        captured_followup_messages: List[List[Dict[str, Any]]] = []

        def fake_completion(**kwargs: Any) -> Any:
            if kwargs.get("stream"):
                return iter(_make_stream_tool_call_chunks("call_a1", "observe_screen_visual", "{}"))
            captured_followup_messages.append([dict(m) for m in kwargs.get("messages", [])])
            return _make_completion_response(content="Streaming saw Safari.")

        def execute_tool(name: str, args: Dict[str, Any], *extra: Any, **kw: Any) -> Any:
            return _make_screenshot_result()

        with patch.object(llm, "_completion_with_retry", side_effect=fake_completion):
            chunks = list(
                llm.get_response_stream(
                    prompt="Look at the screen",
                    tools=_OBSERVE_TOOL_SCHEMA,
                    execute_tool_fn=execute_tool,
                    verbose=False,
                )
            )

        assert "Streaming saw Safari." in "".join(str(c) for c in chunks)
        assert len(captured_followup_messages) == 1
        followup_msgs = captured_followup_messages[0]
        assert EXPECTED_DATA_URI in _find_image_urls(followup_msgs)
        tool_idx = next(i for i, m in enumerate(followup_msgs) if m.get("role") == "tool")
        user_mm_idx = next(
            i for i, m in enumerate(followup_msgs)
            if m.get("role") == "user" and isinstance(m.get("content"), list)
        )
        assert tool_idx < user_mm_idx

    def test_first_and_follow_up_batches_append_the_same_messages(self) -> None:
        llm = LLM(model="openai/gpt-4o", verbose=False)
        requests: List[List[Dict[str, Any]]] = []

        def tool_round(call_id: str, text: str) -> List[SimpleNamespace]:
            chunks = _make_stream_tool_call_chunks(call_id, "observe_screen_visual", "{}")
            chunks[0].choices[0].delta.content = text
            chunks[0].choices[0].delta.reasoning_content = f"why {call_id}"
            return chunks

        replies = [tool_round("call_1", "Looking."), tool_round("call_2", "Again."),
                   _make_stream_text_chunks("Done.")]

        def fake_completion(**kwargs: Any) -> Any:
            requests.append([dict(m) for m in kwargs["messages"]])
            return iter(replies.pop(0))

        def execute_tool(name: str, args: Dict[str, Any], *extra: Any, **kw: Any) -> Any:
            return _make_screenshot_result()

        with patch("praisonaiagents.llm.llm._needs_reasoning", lambda model: True), \
                patch.object(llm, "_completion_with_retry", side_effect=fake_completion):
            chunks = list(llm.get_response_stream(
                prompt="Look", tools=_OBSERVE_TOOL_SCHEMA, execute_tool_fn=execute_tool, verbose=False))

        text = '{"width": 1440, "height": 900, "frontmost_app": "Safari"}'

        def appended(call_id: str, said: str) -> List[Dict[str, Any]]:
            return [
                {"role": "assistant", "content": said, "_reasoning_content": f"why {call_id}", "tool_calls": [
                    {"id": call_id, "type": "function",
                     "function": {"name": "observe_screen_visual", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": call_id, "content": text},
                {"role": "user", "content": [
                    {"type": "text", "text": text},
                    {"type": "image_url", "image_url": {"url": EXPECTED_DATA_URI}}]},
            ]

        assert chunks == ["Looking.", "Again.", "Done."]
        assert requests[-1] == [
            {"role": "user", "content": "Look"},
            *appended("call_1", "Looking."),
            *appended("call_2", "Again."),
        ]

    def test_get_response_stream_fallback_preserves_multimodal_tool_result_image(self) -> None:
        llm = LLM(model="anthropic/claude-sonnet-4-20250514", verbose=False)
        captured_messages: List[List[Dict[str, Any]]] = []

        def fake_completion(**kwargs: Any) -> Any:
            captured_messages.append([dict(m) for m in kwargs.get("messages", [])])
            if len(captured_messages) == 1:
                return _make_completion_response(
                    tool_calls=[_make_tool_call_obj("call_a2", "observe_screen_visual", "{}")]
                )
            return _make_completion_response(content="Fallback saw Safari.")

        def execute_tool(name: str, args: Dict[str, Any], *extra: Any, **kw: Any) -> Any:
            return _make_screenshot_result()

        with patch.object(llm, "_completion_with_retry", side_effect=fake_completion):
            chunks = list(
                llm.get_response_stream(
                    prompt="Look at the screen",
                    tools=_OBSERVE_TOOL_SCHEMA,
                    execute_tool_fn=execute_tool,
                    verbose=False,
                )
            )

        assert "Fallback saw Safari." in "".join(str(c) for c in chunks)
        assert len(captured_messages) >= 2
        assert EXPECTED_DATA_URI in _find_image_urls(captured_messages[1])


class TestLoopCOpenAIClient:
    """Loop C: OpenAIClient async + stream tool loops must preserve multimodal ToolResult."""

    def test_achat_completion_with_tools_preserves_multimodal_tool_result(self) -> None:
        client = OpenAIClient(api_key="test-key")
        captured_messages: List[List[Dict[str, Any]]] = []

        async def fake_create(**kwargs: Any) -> Any:
            captured_messages.append([dict(m) for m in kwargs.get("messages", [])])
            if len(captured_messages) == 1:
                return _make_completion_response(
                    tool_calls=[_make_tool_call_obj("call_c1", "observe_screen_visual", "{}")]
                )
            return _make_completion_response(content="Async OpenAI saw Safari.")

        fake_async_client = MagicMock()
        fake_async_client.chat.completions.create = AsyncMock(side_effect=fake_create)
        client._async_client = fake_async_client

        def execute_tool(name: str, args: Dict[str, Any], *extra: Any, **kw: Any) -> Any:
            return _make_screenshot_result()

        async def _run() -> Any:
            return await client.achat_completion_with_tools(
                messages=[{"role": "user", "content": "What is on screen?"}],
                model="gpt-4o",
                tools=_OBSERVE_TOOL_SCHEMA,
                execute_tool_fn=execute_tool,
                stream=False,
                verbose=False,
            )

        res = asyncio.run(_run())
        assert "Async OpenAI saw Safari." in str(res)
        assert len(captured_messages) == 2
        second_turn = captured_messages[1]
        assert EXPECTED_DATA_URI in _find_image_urls(second_turn)
        tool_idx = next(i for i, m in enumerate(second_turn) if m.get("role") == "tool")
        user_mm_idx = next(
            i for i, m in enumerate(second_turn)
            if m.get("role") == "user" and isinstance(m.get("content"), list)
        )
        assert tool_idx < user_mm_idx

    def test_chat_completion_with_tools_stream_preserves_multimodal_tool_result(self) -> None:
        client = OpenAIClient(api_key="test-key")
        captured_messages: List[List[Dict[str, Any]]] = []

        def fake_create(**kwargs: Any) -> Any:
            captured_messages.append([dict(m) for m in kwargs.get("messages", [])])
            if len(captured_messages) == 1:
                return iter(_make_stream_tool_call_chunks("call_c2", "observe_screen_visual", "{}"))
            return iter(_make_stream_text_chunks("Stream OpenAI saw Safari."))

        fake_sync_client = MagicMock()
        fake_sync_client.chat.completions.create = MagicMock(side_effect=fake_create)
        client._sync_client = fake_sync_client

        def execute_tool(name: str, args: Dict[str, Any], *extra: Any, **kw: Any) -> Any:
            return _make_screenshot_result()

        chunks = list(
            client.chat_completion_with_tools_stream(
                messages=[{"role": "user", "content": "What is on screen?"}],
                model="gpt-4o",
                tools=_OBSERVE_TOOL_SCHEMA,
                execute_tool_fn=execute_tool,
                verbose=False,
            )
        )

        assert "Stream OpenAI saw Safari." in "".join(str(c) for c in chunks)
        assert len(captured_messages) == 2
        second_turn = captured_messages[1]
        assert EXPECTED_DATA_URI in _find_image_urls(second_turn)
        tool_idx = next(i for i, m in enumerate(second_turn) if m.get("role") == "tool")
        user_mm_idx = next(
            i for i, m in enumerate(second_turn)
            if m.get("role") == "user" and isinstance(m.get("content"), list)
        )
        assert tool_idx < user_mm_idx


class TestLoopDOllamaMultimodal:
    """Loop D: Ollama provider loops and OllamaAdapter must preserve multimodal images."""

    def test_ollama_get_response_preserves_multimodal_tool_result(self) -> None:
        llm = LLM(model="ollama/qwen3-vl:8b", verbose=False)
        captured_messages: List[List[Dict[str, Any]]] = []

        def fake_completion(**kwargs: Any) -> Any:
            captured_messages.append([dict(m) for m in kwargs.get("messages", [])])
            if len(captured_messages) == 1:
                return _make_completion_response(
                    content="Checking the screen.",
                    tool_calls=[_make_tool_call_obj("call_d1", "observe_screen_visual", "{}")],
                )
            return _make_completion_response(content="Ollama VLM saw Safari.")

        def execute_tool(name: str, args: Dict[str, Any], *extra: Any, **kw: Any) -> Any:
            return _make_screenshot_result()

        with patch.object(llm, "_completion_with_retry", side_effect=fake_completion):
            result = llm.get_response(
                prompt="Describe the screen",
                tools=_OBSERVE_TOOL_SCHEMA,
                execute_tool_fn=execute_tool,
                stream=False,
                verbose=False,
            )

        assert "Ollama VLM saw Safari." in str(result)
        assert len(captured_messages) >= 2
        assert EXPECTED_DATA_URI in _find_image_urls(captured_messages[1])

    def test_ollama_get_response_async_preserves_multimodal_tool_result(self) -> None:
        llm = LLM(model="ollama/qwen3-vl:8b", verbose=False)
        captured_messages: List[List[Dict[str, Any]]] = []

        async def fake_acompletion(**kwargs: Any) -> Any:
            captured_messages.append([dict(m) for m in kwargs.get("messages", [])])
            if len(captured_messages) == 1:
                return _make_completion_response(
                    content="Checking the screen.",
                    tool_calls=[_make_tool_call_obj("call_d2", "observe_screen_visual", "{}")],
                )
            return _make_completion_response(content="Async Ollama VLM saw Safari.")

        def execute_tool(name: str, args: Dict[str, Any], *extra: Any, **kw: Any) -> Any:
            return _make_screenshot_result()

        async def _run() -> Any:
            with patch.object(llm, "_acompletion_with_retry", side_effect=fake_acompletion):
                return await llm.get_response_async(
                    prompt="Describe the screen",
                    tools=_OBSERVE_TOOL_SCHEMA,
                    execute_tool_fn=execute_tool,
                    stream=False,
                    verbose=False,
                )

        result = asyncio.run(_run())
        assert "Async Ollama VLM saw Safari." in str(result)
        assert len(captured_messages) >= 2
        assert EXPECTED_DATA_URI in _find_image_urls(captured_messages[1])

    def test_ollama_adapter_format_tool_result_preserves_image_parts(self) -> None:
        adapter = OllamaAdapter()
        mm_msg = adapter.format_tool_result_message(
            "observe_screen_visual", _make_screenshot_result(), "call_d3"
        )
        assert mm_msg["role"] == "user"
        assert isinstance(mm_msg["content"], list)
        assert EXPECTED_DATA_URI in _find_image_urls([mm_msg])

        # Plain-text tool results retain the original string natural-language format.
        plain_msg = adapter.format_tool_result_message("get_time", {"time": "12:00"}, "call_d4")
        assert plain_msg["role"] == "user"
        assert isinstance(plain_msg["content"], str)
        assert "get_time" in plain_msg["content"]
