"""Unit tests for P4 streaming hot-path and chat_mixin / turn_lock optimizations."""

import asyncio
import copy
import json
import pickle
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest


def _sse_event(delta=None, finish=None, **extra):
    choice = {"index": 0, "delta": delta or {}, "finish_reason": finish, "logprobs": None}
    data = {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "gpt-4o-mini",
        "choices": [choice],
        **extra,
    }
    return b"data: " + json.dumps(data).encode() + b"\n\n"


class _SSEServer:
    """Minimal local HTTP server returning scripted SSE responses."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                length = int(self.headers.get("content-length", "0"))
                outer.requests.append(json.loads(self.rfile.read(length)))
                payload = outer.responses.pop(0)
                body = b"".join(payload)
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class TestFastChunkViewContract:
    """_FastChunkView / _FastChunkChoiceView / _FastDeltaView match FastView & SDK."""

    def test_standard_text_chunk_uses_slotted_view_without_kids_dict(self):
        from praisonaiagents.llm._fast_views import (
            FastView,
            _FastChunkChoiceView,
            _FastChunkView,
            _FastDeltaView,
            build_sdk_object,
            parse_chunk,
        )
        from openai.types.chat import ChatCompletionChunk

        raw = {
            "id": "c1",
            "object": "chat.completion.chunk",
            "created": 123,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "hello"},
                    "finish_reason": None,
                    "logprobs": None,
                }
            ],
            "system_fingerprint": "fp_1",
        }
        view = parse_chunk(raw)
        sdk = build_sdk_object(copy.deepcopy(raw), ChatCompletionChunk)

        assert isinstance(view, FastView)
        assert isinstance(view, _FastChunkView)
        assert isinstance(view.choices[0], _FastChunkChoiceView)
        assert isinstance(view.choices[0].delta, _FastDeltaView)

        # Hot-path reads must not allocate _kids dicts.
        assert view.usage is None
        assert view.choices[0].finish_reason is None
        assert view.choices[0].delta.content == "hello"
        assert view.choices[0].delta.tool_calls is None
        assert view.choices[0].delta.refusal is None
        assert view.id == "c1"
        assert view.model == "gpt-4o-mini"
        assert view.choices[0].index == 0
        assert view.choices[0].delta.role == "assistant"
        assert view._kids is None
        assert view.choices[0]._kids is None
        assert view.choices[0].delta._kids is None

        # Absent extra field raises AttributeError without allocating _kids.
        with pytest.raises(AttributeError):
            _ = view.choices[0].delta.reasoning_content
        assert view.choices[0].delta._kids is None

        # Full SDK parity for model_dump, to_dict, str, repr, eq.
        assert view.model_dump() == sdk.model_dump()
        assert view.to_dict() == sdk.to_dict()
        assert str(view) == str(sdk)
        assert repr(view) == repr(sdk)
        assert view == sdk
        assert view.choices[0] == sdk.choices[0]
        assert view.choices[0].delta == sdk.choices[0].delta

    def test_reasoning_content_extra_fields_and_finish_reason(self):
        from praisonaiagents.llm._fast_views import _FastChunkView, build_sdk_object, parse_chunk
        from openai.types.chat import ChatCompletionChunk

        raw = {
            "id": "c2",
            "object": "chat.completion.chunk",
            "created": 124,
            "model": "deepseek-reasoner",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "ans", "reasoning_content": "step 1"},
                    "finish_reason": "stop",
                    "logprobs": None,
                }
            ],
            "provider_extra": "kept",
        }
        view = parse_chunk(raw)
        sdk = build_sdk_object(copy.deepcopy(raw), ChatCompletionChunk)

        assert isinstance(view, _FastChunkView)
        assert view.choices[0].delta.reasoning_content == "step 1"
        assert view.choices[0].delta.content == "ans"
        assert view.choices[0].finish_reason == "stop"
        assert view.provider_extra == "kept"
        assert view.model_dump() == sdk.model_dump()
        assert view == sdk

    def test_tool_calls_and_usage_chunks_preserve_contract(self):
        from praisonaiagents.llm._fast_views import FastView, build_sdk_object, parse_chunk
        from openai.types.chat import ChatCompletionChunk

        tool_raw = {
            "id": "c3",
            "object": "chat.completion.chunk",
            "created": 125,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "search", "arguments": "{}"},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        }
        usage_raw = {
            "id": "c4",
            "object": "chat.completion.chunk",
            "created": 126,
            "model": "gpt-4o-mini",
            "choices": [],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
        for raw in (tool_raw, usage_raw):
            view = parse_chunk(raw)
            sdk = build_sdk_object(copy.deepcopy(raw), ChatCompletionChunk)
            assert isinstance(view, FastView)
            assert view.model_dump() == sdk.model_dump()
            assert view == sdk

    def test_copy_deepcopy_pickle_and_mutations(self):
        from praisonaiagents.llm._fast_views import _FastChunkView, parse_chunk

        raw = {
            "id": "c5",
            "object": "chat.completion.chunk",
            "created": 127,
            "model": "gpt-4o-mini",
            "choices": [
                {"index": 0, "delta": {"content": "orig"}, "finish_reason": None, "logprobs": None}
            ],
        }
        view = parse_chunk(raw)
        assert isinstance(view, _FastChunkView)

        shallow = copy.copy(view)
        deep = copy.deepcopy(view)
        pickled = pickle.loads(pickle.dumps(view))

        assert shallow == view and deep == view and pickled == view
        assert shallow.model_dump() == view.model_dump()
        assert deep.model_dump() == view.model_dump()
        assert pickled.model_dump() == view.model_dump()

        # Mutate delta content via shallow copy: shared with view, isolated from deep/pickled.
        shallow.choices[0].delta.content = "edited"
        assert view.choices[0].delta.content == "edited"
        assert view.model_dump()["choices"][0]["delta"]["content"] == "edited"
        assert deep.choices[0].delta.content == "orig"
        assert pickled.choices[0].delta.content == "orig"

        # In-place list edit on choices flushes to model_dump().
        deep.choices.clear()
        assert deep.model_dump()["choices"] == []


class TestTurnLockPlaceAndStreamIds:
    """turn_lock._place() avoids RuntimeError in sync threads and works in async tasks."""

    def test_place_sync_never_raises_and_returns_thread(self, monkeypatch):
        from praisonaiagents.agent import turn_lock

        called = []

        def fail_if_called(*args, **kwargs):
            called.append(True)
            raise AssertionError("asyncio.current_task() should not be called when no loop is running")

        monkeypatch.setattr(asyncio, "current_task", fail_if_called)
        assert turn_lock._place() is threading.current_thread()
        assert called == []

    def test_place_async_returns_current_task_including_nested(self):
        from praisonaiagents.agent import turn_lock

        async def run():
            outer_task = asyncio.current_task()
            assert turn_lock._place() is outer_task

            async def child():
                return turn_lock._place(), asyncio.current_task()

            child_place, child_task = await asyncio.create_task(child())
            assert child_place is child_task
            assert child_place is not outer_task

        asyncio.run(run())

    def test_serial_stream_turn_reuses_turn_ids_dict_and_isolates_outer_context(self):
        from praisonaiagents.agent import turn_lock

        seen_dicts = []

        class _Dummy:
            @turn_lock.serial_stream_turn
            def stream(self):
                for i in range(5):
                    seen_dicts.append(turn_lock._turn_ids.get())
                    yield i

        d = _Dummy()
        gen = d.stream()
        assert next(gen) == 0
        assert next(gen) == 1
        # Same outer context -> same bound dict reused (zero per-chunk dict alloc).
        assert seen_dicts[0] is seen_dicts[1]

        # Advance under a different outer _turn_ids context -> fresh dict includes outer key.
        tok = turn_lock._turn_ids.set({999: "outer-run"})
        try:
            assert next(gen) == 2
        finally:
            turn_lock._turn_ids.reset(tok)
        assert seen_dicts[2][999] == "outer-run"
        assert id(d) in seen_dicts[2]
        assert seen_dicts[2] is not seen_dicts[1]
        assert list(gen) == [3, 4]


class TestContinuationFastPath:
    """_continuation.is_cut short-circuits on finish_reason=None and caches classifier."""

    def test_is_cut_short_circuits_without_calling_classifier_when_finish_none(self, monkeypatch):
        from praisonaiagents.llm import _continuation

        calls = []

        def fake_classify(fr):
            calls.append(fr)
            return "length_truncated" if fr == "length" else None

        monkeypatch.setattr(_continuation, "_classify_finish_reason", fake_classify)
        chunk_none = SimpleNamespace(choices=[SimpleNamespace(finish_reason=None)])
        chunk_stop = SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop")])
        chunk_len = SimpleNamespace(choices=[SimpleNamespace(finish_reason="length")])

        assert _continuation.is_cut(chunk_none) is False
        assert calls == []
        assert _continuation.is_cut(chunk_stop) is False
        assert _continuation.is_cut(chunk_len) is True
        assert calls == ["stop", "length"]

    def test_continue_cut_stream_skips_copy_when_not_cut_and_fast_paths_zero_remaining(self):
        from praisonaiagents.llm._continuation import OutputContinuation, continue_cut_stream

        closed = []
        items = [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="a", tool_calls=None), finish_reason=None)]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="b", tool_calls=None), finish_reason="stop")]),
        ]
        stream = iter(items)
        out = list(continue_cut_stream(stream, [{"role": "user", "content": "hi"}], OutputContinuation(False), None, closed.append))
        assert out == items
        assert closed == [stream]


class TestIterStreamHotPathAndPersistence:
    """Verify interrupt/persist accuracy, silent event gating, and callback/metrics parity."""

    def test_silent_iter_stream_avoids_stream_emitter_and_stream_events(self, monkeypatch, tmp_path):
        from praisonaiagents import Agent
        from praisonaiagents.llm import openai_client

        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setattr(openai_client, "_global_client", None)

        pieces = [
            _sse_event({"role": "assistant", "content": ""}),
            *[_sse_event({"content": f"w{i} "}) for i in range(50)],
            _sse_event({}, finish="stop"),
            b"data: [DONE]\n\n",
        ]
        srv = _SSEServer([pieces])
        try:
            monkeypatch.setenv("OPENAI_BASE_URL", srv.url)
            agent = Agent(instructions="Be concise.", llm="gpt-4o-mini", output="silent")
            assert agent._get_existing_stream_emitter() is None
            result = "".join(agent.iter_stream("hi"))
            assert result == "".join(f"w{i} " for i in range(50))
            # Silent stream must not eagerly allocate a StreamEventEmitter.
            assert agent._get_existing_stream_emitter() is None
        finally:
            srv.close()

    def test_iter_stream_emits_all_events_with_callbacks_and_metrics(self, monkeypatch, tmp_path):
        from praisonaiagents import Agent
        from praisonaiagents.llm import openai_client
        from praisonaiagents.streaming.events import StreamEventType

        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setattr(openai_client, "_global_client", None)

        pieces = [
            _sse_event({"role": "assistant", "content": ""}),
            _sse_event({"reasoning_content": "think"}),
            _sse_event({"content": "Hello "}),
            _sse_event({"content": "world"}),
            _sse_event({}, finish="stop"),
            b"data: [DONE]\n\n",
        ]
        srv = _SSEServer([pieces])
        try:
            monkeypatch.setenv("OPENAI_BASE_URL", srv.url)
            agent = Agent(instructions="Be concise.", llm="gpt-4o-mini", output="silent")
            events = []
            agent.stream_emitter.enable_metrics()
            agent.stream_emitter.add_callback(events.append)

            result = "".join(agent.iter_stream("hi"))
            assert result == "Hello world"

            types = [e.type for e in events]
            assert types == [
                StreamEventType.REQUEST_START,
                StreamEventType.HEADERS_RECEIVED,
                StreamEventType.DELTA_TEXT,   # reasoning
                StreamEventType.FIRST_TOKEN,  # "Hello "
                StreamEventType.DELTA_TEXT,   # "world"
                StreamEventType.LAST_TOKEN,
                StreamEventType.STREAM_END,
            ]
            assert events[2].is_reasoning is True and events[2].content == "think"
            assert events[3].content == "Hello "
            assert events[4].content == "world"
            assert events[-1].metadata["response_length"] == len("Hello world")
            metrics = agent.stream_emitter.get_metrics()
            assert metrics is not None and metrics.token_count >= 2
        finally:
            srv.close()

    def test_iter_stream_interrupt_persists_accumulated_response_parts(self, monkeypatch, tmp_path):
        from praisonaiagents import Agent
        from praisonaiagents.llm import openai_client
        from praisonaiagents.session.store import DefaultSessionStore

        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setattr(openai_client, "_global_client", None)

        pieces = [
            _sse_event({"role": "assistant", "content": ""}),
            _sse_event({"content": "part1 "}),
            _sse_event({"content": "part2 "}),
            _sse_event({"content": "part3 "}),
            _sse_event({"content": "part4"}),
            _sse_event({}, finish="stop"),
            b"data: [DONE]\n\n",
        ]
        srv = _SSEServer([pieces])
        try:
            monkeypatch.setenv("OPENAI_BASE_URL", srv.url)
            with tempfile.TemporaryDirectory() as sdir:
                store = DefaultSessionStore(session_dir=sdir)
                agent = Agent(instructions="Be concise.", llm="gpt-4o-mini", output="silent")
                agent._session_store = store
                agent._session_id = "sess-interrupt"

                gen = agent.iter_stream("tell me a story")
                got = [next(gen), next(gen)]
                gen.close()  # Simulate Ctrl-C / consumer GeneratorExit mid-stream.

                assert got == ["part1 ", "part2 "]
                resumed = DefaultSessionStore(session_dir=sdir)
                history = resumed.get_chat_history("sess-interrupt")
                assert history[-1]["role"] == "assistant"
                assert history[-1]["content"] == "part1 part2 "
        finally:
            srv.close()

    def test_iter_stream_post_tool_interrupt_persists_followup_parts(self, monkeypatch, tmp_path):
        from praisonaiagents import Agent
        from praisonaiagents.llm import openai_client
        from praisonaiagents.session.store import DefaultSessionStore

        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setattr(openai_client, "_global_client", None)

        def ping(msg: str) -> str:
            """Echo a message."""
            return f"pong:{msg}"

        round1 = [
            _sse_event({"role": "assistant", "content": "pre-tool "}),
            _sse_event({
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "ping", "arguments": '{"msg":"ok"}'},
                    }
                ]
            }),
            _sse_event({}, finish="tool_calls"),
            b"data: [DONE]\n\n",
        ]
        round2 = [
            _sse_event({"role": "assistant", "content": ""}),
            _sse_event({"content": "after1 "}),
            _sse_event({"content": "after2 "}),
            _sse_event({"content": "after3"}),
            _sse_event({}, finish="stop"),
            b"data: [DONE]\n\n",
        ]
        srv = _SSEServer([round1, round2])
        try:
            monkeypatch.setenv("OPENAI_BASE_URL", srv.url)
            with tempfile.TemporaryDirectory() as sdir:
                store = DefaultSessionStore(session_dir=sdir)
                agent = Agent(instructions="Be concise.", llm="gpt-4o-mini", tools=[ping], output="silent")
                agent._session_store = store
                agent._session_id = "sess-post-tool"

                gen = agent.iter_stream("run ping")
                got = [next(gen), next(gen), next(gen)]  # "pre-tool ", "after1 ", "after2 "
                gen.close()

                assert got == ["pre-tool ", "after1 ", "after2 "]
                resumed = DefaultSessionStore(session_dir=sdir)
                history = resumed.get_chat_history("sess-post-tool")
                assert history[-1]["role"] == "assistant"
                assert history[-1]["content"] == "after1 after2 "
        finally:
            srv.close()

    def test_iter_stream_metrics_only_without_callbacks_still_records_metrics(self, monkeypatch, tmp_path):
        from praisonaiagents import Agent
        from praisonaiagents.llm import openai_client

        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setattr(openai_client, "_global_client", None)

        pieces = [
            _sse_event({"role": "assistant", "content": ""}),
            _sse_event({"content": "a"}),
            _sse_event({"content": "b"}),
            _sse_event({}, finish="stop"),
            b"data: [DONE]\n\n",
        ]
        srv = _SSEServer([pieces])
        try:
            monkeypatch.setenv("OPENAI_BASE_URL", srv.url)
            agent = Agent(instructions="x", llm="gpt-4o-mini", output="silent")
            agent.stream_emitter.enable_metrics()
            assert agent.stream_emitter.has_callbacks is False
            assert "".join(agent.iter_stream("hi")) == "ab"
            metrics = agent.stream_emitter.get_metrics()
            assert metrics is not None and metrics.token_count == 2
            assert metrics.first_token > 0 and metrics.stream_end >= metrics.last_token > 0
        finally:
            srv.close()

    def test_bind_turn_loop_guard_uses_slotted_cm_and_restores_on_error(self):
        from praisonaiagents.agent.chat_mixin import (
            _ContextVarCM,
            _bind_turn_loop_guard,
            _turn_loop_guard,
        )

        slot1 = ["a", None, None, []]
        slot2 = ["b", None, None, []]
        cm1 = _bind_turn_loop_guard(slot1)
        assert isinstance(cm1, _ContextVarCM)
        assert _turn_loop_guard.get() is None

        with cm1:
            assert _turn_loop_guard.get() is slot1
            with pytest.raises(RuntimeError):
                with _bind_turn_loop_guard(slot2):
                    assert _turn_loop_guard.get() is slot2
                    raise RuntimeError("boom")
            assert _turn_loop_guard.get() is slot1
        assert _turn_loop_guard.get() is None

    def test_history_with_images_avoids_copy_for_plain_dict_list(self, monkeypatch, tmp_path):
        from praisonaiagents import Agent

        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        agent = Agent(instructions="x", llm="gpt-4o-mini", output="silent")
        history = [{"role": "user", "content": f"m{i}"} for i in range(100)]
        assert agent._history_with_images(history) is history

    def test_intermediate_provider_stream_closed_between_tool_rounds_when_continuation_off(
        self, monkeypatch, tmp_path
    ):
        from praisonaiagents import Agent
        from praisonaiagents.config.feature_configs import ExecutionConfig
        from praisonaiagents.llm import openai_client

        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setattr(openai_client, "_global_client", None)

        def ping(msg: str) -> str:
            """Echo a message."""
            return f"pong:{msg}"

        closed = []

        class _TrackedStream:
            def __init__(self, tag, items):
                self._tag = tag
                self._items = iter(items)

            def __iter__(self):
                return self

            def __next__(self):
                return next(self._items)

            def close(self):
                closed.append(self._tag)

        def _chunk(content=None, tool_calls=None, finish=None):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content=content, tool_calls=tool_calls, refusal=None),
                        finish_reason=finish,
                    )
                ],
                usage=None,
            )

        round1_tc = SimpleNamespace(
            index=0,
            id="call_1",
            type="function",
            function=SimpleNamespace(name="ping", arguments='{"msg":"ok"}'),
        )
        streams = [
            _TrackedStream("round1", [_chunk(tool_calls=[round1_tc]), _chunk(finish="tool_calls")]),
            _TrackedStream("round2", [_chunk(content="done"), _chunk(finish="stop")]),
        ]

        agent = Agent(
            instructions="Be concise.",
            llm="gpt-4o-mini",
            tools=[ping],
            output="silent",
            execution=ExecutionConfig(output_continuation=False),
        )
        fake_completions = SimpleNamespace(create=lambda **kw: streams.pop(0))
        fake_sync_client = SimpleNamespace(chat=SimpleNamespace(completions=fake_completions))
        monkeypatch.setattr(agent._openai_client, "_sync_client", fake_sync_client, raising=False)
        monkeypatch.setattr(type(agent._openai_client), "sync_client", property(lambda _s: fake_sync_client))

        out = "".join(agent.iter_stream("run ping"))
        assert out == "done"
        assert closed == ["round1", "round2"]

    def test_existing_stream_emitter_finds_plain_attr_on_tool_execution_mixin_subclass(self, monkeypatch, tmp_path):
        from praisonaiagents import Agent
        from praisonaiagents.agent.chat_mixin import _existing_stream_emitter
        from praisonaiagents.agent.tool_execution import ToolExecutionMixin

        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        fake = SimpleNamespace(emit=lambda e: None, has_callbacks=True)

        class _InstanceAttrSubclass(ToolExecutionMixin):
            def __init__(self):
                self.stream_emitter = fake

        class _ClassAttrSubclass(ToolExecutionMixin):
            stream_emitter = fake

        class _CustomPropertyDouble:
            @property
            def stream_emitter(self):
                return fake

        class _MangledSubclass(ToolExecutionMixin):
            def __init__(self):
                self.__stream_emitter = fake

        class _CustomGetterSubclass(ToolExecutionMixin):
            def _get_existing_stream_emitter(self):
                return fake

        class _SlottedStreamEmitter:
            __slots__ = ("stream_emitter",)

        class _SlottedPrivateEmitter:
            __slots__ = ("_stream_emitter",)

        class _SlottedMixinMangled(ToolExecutionMixin):
            __slots__ = ("__stream_emitter",)

            def __init__(self, emitter=None):
                if emitter is not None:
                    self.__stream_emitter = emitter

        class _SlottedMixinPrivate(ToolExecutionMixin):
            __slots__ = ("_stream_emitter",)

            def __init__(self, emitter=None):
                if emitter is not None:
                    self._stream_emitter = emitter

        class _AgentSub(Agent):
            pass

        assert _existing_stream_emitter(_InstanceAttrSubclass()) is fake
        assert _existing_stream_emitter(_ClassAttrSubclass()) is fake
        mangled_obj = _MangledSubclass()
        assert mangled_obj._get_existing_stream_emitter() is fake
        assert _existing_stream_emitter(mangled_obj) is fake
        assert _existing_stream_emitter(_CustomGetterSubclass()) is fake
        assert _existing_stream_emitter(_CustomPropertyDouble()) is fake

        # Slotted classes must return actual slot values (or None if unset), never raw member_descriptors.
        unset_slotted = _SlottedStreamEmitter()
        assert _existing_stream_emitter(unset_slotted) is None
        set_slotted = _SlottedStreamEmitter()
        set_slotted.stream_emitter = fake
        assert _existing_stream_emitter(set_slotted) is fake

        unset_priv = _SlottedPrivateEmitter()
        assert _existing_stream_emitter(unset_priv) is None
        set_priv = _SlottedPrivateEmitter()
        set_priv._stream_emitter = fake
        assert _existing_stream_emitter(set_priv) is fake

        assert _SlottedMixinMangled()._get_existing_stream_emitter() is None
        assert _SlottedMixinMangled(fake)._get_existing_stream_emitter() is fake
        assert _existing_stream_emitter(_SlottedMixinMangled(fake)) is fake
        assert _SlottedMixinPrivate()._get_existing_stream_emitter() is None
        assert _SlottedMixinPrivate(fake)._get_existing_stream_emitter() is fake
        assert _existing_stream_emitter(_SlottedMixinPrivate(fake)) is fake

        # Agent subclass inheriting Agent.stream_emitter must not trigger lazy emitter allocation.
        sub = _AgentSub(instructions="x", llm="gpt-4o-mini", output="silent")
        assert _existing_stream_emitter(sub) is None
        assert sub._Agent__stream_emitter is None
        em = sub.stream_emitter
        assert _existing_stream_emitter(sub) is em

        # Instance stream_emitter=None must shadow plain class attr, while data descriptor (@property) wins.
        shadowed = _ClassAttrSubclass()
        shadowed.stream_emitter = None
        assert _existing_stream_emitter(shadowed) is None

        prop_double = _CustomPropertyDouble()
        prop_double.__dict__["stream_emitter"] = None
        assert _existing_stream_emitter(prop_double) is fake

        # Unhashable metaclass must not crash _get_existing_stream_emitter cache lookup.
        class _UnhashableMeta(type):
            __hash__ = None

        class _UnhashableMixin(ToolExecutionMixin, metaclass=_UnhashableMeta):
            def __init__(self):
                self.__stream_emitter = fake

        unhashable_obj = _UnhashableMixin()
        assert unhashable_obj._get_existing_stream_emitter() is fake
        assert _existing_stream_emitter(unhashable_obj) is fake

    def test_existing_stream_emitter_o1_and_monkeypatch_safe_on_agent(self, monkeypatch, tmp_path):
        from praisonaiagents import Agent
        from praisonaiagents.agent import chat_mixin, tool_execution
        from praisonaiagents.agent.chat_mixin import _existing_stream_emitter
        from praisonaiagents.agent.tool_execution import ToolExecutionMixin

        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        agent = Agent(instructions="x", llm="gpt-4o-mini", output="silent")
        fake_a = SimpleNamespace(emit=lambda e: None, has_callbacks=True)
        fake_b = SimpleNamespace(emit=lambda e: None, has_callbacks=True)
        fake_c = SimpleNamespace(emit=lambda e: None, has_callbacks=True)

        # Standard Agent hot path is O(1) without scanning MRO / caching Agent in mangled-keys cache.
        tool_execution._MANGLED_STREAM_EMITTER_KEYS_CACHE.pop(Agent, None)
        assert agent._get_existing_stream_emitter() is None
        assert _existing_stream_emitter(agent) is None
        assert Agent not in tool_execution._MANGLED_STREAM_EMITTER_KEYS_CACHE
        assert agent._Agent__stream_emitter is None

        # Monkeypatching ToolExecutionMixin._get_existing_stream_emitter is respected live.
        with monkeypatch.context() as mp:
            mp.setattr(ToolExecutionMixin, "_get_existing_stream_emitter", lambda _self: fake_a)
            assert _existing_stream_emitter(agent) is fake_a

        # Monkeypatching Agent._get_existing_stream_emitter is respected live.
        with monkeypatch.context() as mp:
            mp.setattr(Agent, "_get_existing_stream_emitter", lambda _self: fake_b)
            assert _existing_stream_emitter(agent) is fake_b

        # Monkeypatching Agent.stream_emitter (plain attr or custom property) is respected live,
        # even if patched before _AGENT_STREAM_EMITTER_PROP has been bound.
        with monkeypatch.context() as mp:
            mp.setattr(chat_mixin, "_AGENT_CLS", None)
            mp.setattr(chat_mixin, "_AGENT_STREAM_EMITTER_PROP", None)
            mp.setattr(Agent, "stream_emitter", fake_c)
            assert _existing_stream_emitter(agent) is fake_c
            assert chat_mixin._AGENT_STREAM_EMITTER_PROP is None

        with monkeypatch.context() as mp:
            mp.setattr(Agent, "stream_emitter", fake_c)
            assert _existing_stream_emitter(agent) is fake_c

        with monkeypatch.context() as mp:
            mp.setattr(Agent, "stream_emitter", property(lambda _self: fake_a))
            assert _existing_stream_emitter(agent) is fake_a

        # Restored Agent still resolves initialized emitter and respects instance overrides.
        assert _existing_stream_emitter(agent) is None
        em = agent.stream_emitter
        assert _existing_stream_emitter(agent) is em
        agent._get_existing_stream_emitter = lambda: None
        assert _existing_stream_emitter(agent) is None

    def test_overridden_persist_assistant_delta_is_still_called(self, monkeypatch, tmp_path):
        from praisonaiagents import Agent
        from praisonaiagents.llm import openai_client

        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setattr(openai_client, "_global_client", None)

        pieces = [
            _sse_event({"role": "assistant", "content": ""}),
            _sse_event({"content": "hi "}),
            _sse_event({"content": "there"}),
            _sse_event({}, finish="stop"),
            b"data: [DONE]\n\n",
        ]
        srv = _SSEServer([pieces])
        try:
            monkeypatch.setenv("OPENAI_BASE_URL", srv.url)
            agent = Agent(instructions="x", llm="gpt-4o-mini", output="silent")
            recorded = []
            monkeypatch.setattr(
                agent,
                "_persist_assistant_delta",
                lambda content, *, force=False: recorded.append((content, force)),
            )
            assert "".join(agent.iter_stream("hello")) == "hi there"
            assert recorded == [("hi ", False), ("hi there", False)]
        finally:
            srv.close()

    def test_sse_events_bare_data_line_whatwg_parity(self):
        from praisonaiagents.llm._fast_stream import _Events

        ev = _Events()
        assert ev.feed(b"data\n\n") == [""]
        assert ev.feed(b"data: line1\ndata\ndata: line2\n\n") == ["line1\n\nline2"]
        assert ev.feed(b"data:\n\n") == [""]
