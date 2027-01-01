"""Focused unit tests for P1 fast-path optimizations:
- _fast_client._wire copy-on-write and FastView unwrapping
- _fast_views._CHILDREN_BY_KIND and FastView attribute/dump contracts
- loop_detection._stable_json fast path and non-string/mixed dict key fallback
- chat_mixin._retrying and _bind_native_call_options slotted context managers
- tools.schema._offered_name cached BaseTool resolution
"""

import math
from types import SimpleNamespace

import pytest


class TestWireCopyOnWrite:
    def test_plain_json_returned_in_place_without_copy(self):
        from praisonaiagents.llm._fast_client import _wire

        inner_msg = {"role": "user", "content": "hello", "count": 3, "ok": True, "score": 1.5, "extra": None}
        messages = [inner_msg]
        payload = {"model": "gpt-4o-mini", "messages": messages}

        wired = _wire(payload)
        assert wired is payload
        assert wired["messages"] is messages
        assert wired["messages"][0] is inner_msg

    def test_nested_fastview_unwrapped_without_mutating_original(self):
        from praisonaiagents.llm._fast_client import _wire
        from praisonaiagents.llm._fast_views import parse_completion

        completion_raw = {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "logprobs": None,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "add", "arguments": '{"a":1,"b":2}'},
                            }
                        ],
                    },
                }
            ],
        }
        view = parse_completion(completion_raw)
        msg_view = view.choices[0].message
        # Mutate handed-out list in place to verify _flush() runs during _wire().
        msg_view.tool_calls.clear()

        untouched_msg = {"role": "user", "content": "hi"}
        original_list = [untouched_msg, msg_view]
        payload = {"model": "gpt-4o-mini", "messages": original_list}

        wired = _wire(payload)
        assert wired is not payload
        assert wired["messages"] is not original_list
        # Unmodified sibling stays identical (no unnecessary copy).
        assert wired["messages"][0] is untouched_msg
        # FastView was unwrapped and flushed.
        assert isinstance(wired["messages"][1], dict)
        assert wired["messages"][1]["role"] == "assistant"
        assert wired["messages"][1]["tool_calls"] == []
        # Original container still holds the original FastView reference.
        assert original_list[1] is msg_view

    def test_nested_tuple_triggers_cow_without_mutating_original(self):
        from praisonaiagents.llm._fast_client import _wire

        payload = {"model": "gpt-4o-mini", "stop": ("END", "STOP")}
        wired = _wire(payload)
        assert wired is not payload
        assert wired["stop"] == ["END", "STOP"]
        assert isinstance(wired["stop"], list)
        assert isinstance(payload["stop"], tuple)

    @pytest.mark.parametrize(
        "bad",
        [
            {1: "non-string-key"},
            {"nested": {1: "non-string-key"}},
            {"temp": float("nan")},
            {"temp": float("inf")},
            {"temp": float("-inf")},
            {"obj": object()},
            {"items": [1, object()]},
        ],
    )
    def test_ineligible_values_raise_without_mutating(self, bad):
        from praisonaiagents.llm._fast_client import _Ineligible, _wire

        snapshot = repr(bad)
        with pytest.raises(_Ineligible):
            _wire(bad)
        assert repr(bad) == snapshot


class TestFastViewContracts:
    def test_cached_and_missing_field_access_and_dump(self):
        from praisonaiagents.llm._fast_views import FastView, _CHILDREN_BY_KIND, parse_completion

        assert "ChatCompletion" in _CHILDREN_BY_KIND
        assert "Function" not in _CHILDREN_BY_KIND

        view = parse_completion(
            {
                "id": "chatcmpl-2",
                "object": "chat.completion",
                "created": 123,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "ok"},
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            }
        )
        assert isinstance(view, FastView)
        # First read populates _kids; second read hits cached fast path.
        assert view.choices[0].message.content == "ok"
        assert view.choices[0].message.content == "ok"
        # Declared field absent from JSON reads as None.
        assert view.choices[0].message.refusal is None
        assert view.system_fingerprint is None
        # Private attribute not set raises AttributeError.
        with pytest.raises(AttributeError):
            _ = view._nonexistent
        # Native dump preserves SDK field order without importing openai.
        dumped = view.choices[0].message.model_dump()
        assert dumped["role"] == "assistant"
        assert dumped["content"] == "ok"
        assert dumped["refusal"] is None


    def test_assigned_extra_cannot_hide_a_model_helper(self):
        from praisonaiagents.llm._fast_views import FastView

        message = FastView({"role": "assistant", "content": "ok"}, "Message")
        message.model_dump = "an extra model field"

        assert message.model_dump()["content"] == "ok"


class TestStableJsonFallback:
    def test_standard_json_matches_compact_sorted_format(self):
        from praisonaiagents.agent.loop_detection import _stable_json

        assert _stable_json({"b": 2, "a": [1, {"y": True, "x": None}]}) == '{"a":[1,{"x":null,"y":true}],"b":2}'
        assert _stable_json({"b": 2, "a": 1}) == _stable_json({"a": 1, "b": 2})

    def test_non_string_and_mixed_dict_keys_deterministic(self):
        from praisonaiagents.agent.loop_detection import _stable_json, hash_tool_call

        # Tuple dict keys trigger TypeError in json.dumps -> fallback
        t1 = _stable_json({(2, 1): "b", (1, 2): "a"})
        t2 = _stable_json({(1, 2): "a", (2, 1): "b"})
        assert t1 == t2

        # Mixed int and str keys trigger TypeError during sort_keys -> fallback
        m1 = _stable_json({1: "one", "a": "alpha", 2: "two"})
        m2 = _stable_json({"a": "alpha", 2: "two", 1: "one"})
        assert m1 == m2
        assert hash_tool_call("tool", {1: "one", "a": "alpha"}) == hash_tool_call("tool", {"a": "alpha", 1: "one"})

    def test_distinct_mapping_key_types_remain_distinct_inside_sequences(self):
        from praisonaiagents.agent.loop_detection import _stable_json

        integer_key = {"state": [{1: "ready"}]}
        string_key = {"state": [{"1": "ready"}]}
        assert _stable_json(integer_key) != _stable_json(string_key)

    def test_unserializable_str_raising_object_handled(self):
        from praisonaiagents.agent.loop_detection import _stable_json

        class BrokenStr:
            def __str__(self):
                raise RuntimeError("boom")

        assert _stable_json(BrokenStr()) == '"<unserializable>"'
        assert _stable_json({"x": BrokenStr()}) == '{"x":"<unserializable>"}'


class TestSlottedContextManagers:
    def test_retrying_noop_and_nested_shadowing(self):
        from praisonaiagents.agent.chat_mixin import (
            _NOOP_CM,
            _ContextVarCM,
            _retrying,
            _retrying_agent,
        )

        assert _retrying_agent.get() is None
        # Unset + None -> singleton no-op CM.
        cm_noop = _retrying(None)
        assert cm_noop is _NOOP_CM
        with cm_noop:
            assert _retrying_agent.get() is None

        agent = SimpleNamespace(name="a1")
        cm = _retrying(agent)
        assert isinstance(cm, _ContextVarCM)
        with cm:
            assert _retrying_agent.get() is agent
            # Nested None must shadow the outer retrying agent and restore it on exit.
            inner = _retrying(None)
            assert inner is not _NOOP_CM
            with inner:
                assert _retrying_agent.get() is None
            assert _retrying_agent.get() is agent
        assert _retrying_agent.get() is None

        # Restores even on exception.
        with pytest.raises(ValueError):
            with _retrying(agent):
                assert _retrying_agent.get() is agent
                raise ValueError("fail")
        assert _retrying_agent.get() is None

    def test_bind_native_call_options_noop_and_shadowing(self):
        from praisonaiagents.agent.chat_mixin import (
            _NOOP_CM,
            _ContextVarCM,
            _bind_native_call_options,
            _native_call_kwargs,
            _native_call_options,
        )

        agent1 = SimpleNamespace(tool_choice=None, _yaml_tool_choice=None)
        agent2 = SimpleNamespace(tool_choice="auto", _yaml_tool_choice=None)

        assert _native_call_options.get() is None
        # Fast no-op path when unused.
        assert _bind_native_call_options(agent1, None, None) is _NOOP_CM
        assert _native_call_kwargs(agent1) == {"tool_choice": None}

        # Active binding sets tool_choice and seed, restores on exit.
        outer = _bind_native_call_options(agent1, "required", 42)
        assert isinstance(outer, _ContextVarCM)
        with outer:
            assert _native_call_kwargs(agent1) == {"tool_choice": "required", "seed": 42}
            # An inner agent without overrides still shadows the outer options.
            with _bind_native_call_options(agent2, None, None):
                assert _native_call_kwargs(agent2) == {"tool_choice": "auto"}
                assert _native_call_kwargs(agent1) == {"tool_choice": None}
            assert _native_call_kwargs(agent1) == {"tool_choice": "required", "seed": 42}
            # Same agent with None options MUST shadow outer binding.
            inner = _bind_native_call_options(agent1, None, None)
            assert inner is not _NOOP_CM
            with inner:
                assert _native_call_kwargs(agent1) == {"tool_choice": None}
            assert _native_call_kwargs(agent1) == {"tool_choice": "required", "seed": 42}
        assert _native_call_options.get() is None

        # Respects _yaml_tool_choice on agent.
        agent_yaml = SimpleNamespace(tool_choice=None, _yaml_tool_choice="required")
        with _bind_native_call_options(agent_yaml, None, None):
            assert _native_call_kwargs(agent_yaml) == {"tool_choice": "required"}
        assert _native_call_options.get() is None


class TestOfferedNameHoistedBaseTool:
    def test_offered_name_handles_all_tool_kinds(self):
        from praisonaiagents.tools.base import BaseTool
        from praisonaiagents.tools.schema import _offered_name

        class MyTool(BaseTool):
            name = "my_custom_tool"
            description = "desc"

            def run(self, x: str) -> str:
                return x

        def sample_fn(a: int) -> int:
            return a

        assert _offered_name({"type": "function", "function": {"name": "dict_tool"}}) == "dict_tool"
        assert _offered_name(MyTool()) == "my_custom_tool"
        assert _offered_name(sample_fn) == "sample_fn"
