"""Unit tests for P1 context-policy and P2 tool-turn hot-path optimizations."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


# ── 1. Context policy & budget caching (context/adapters.py) ────────────────


class TestContextPolicyAndBudgetHotPath:
    def test_get_default_policy_returns_isolated_instances(self):
        from praisonaiagents.context import adapters
        from praisonaiagents.context.policy import get_default_policy

        p1 = get_default_policy()
        p2 = get_default_policy()
        assert p1 is not p2
        assert p1 == p2 == adapters.BALANCED_POLICY

        p1.trigger_at = 0.95
        p1.model_overrides = {"gpt-4o": {"trigger_at": 0.85}}
        assert p2.trigger_at == adapters.BALANCED_POLICY.trigger_at
        assert p2.model_overrides is None

    def test_get_default_policy_isolates_nested_model_overrides(self, monkeypatch):
        from praisonaiagents.context import adapters

        monkeypatch.setattr(
            adapters.BALANCED_POLICY,
            "model_overrides",
            {"gpt-4o": {"trigger_at": 0.88}},
        )
        p1 = adapters.get_default_policy_impl()
        p2 = adapters.get_default_policy_impl()
        assert p1.model_overrides == {"gpt-4o": {"trigger_at": 0.88}}
        p1.model_overrides["gpt-4o"]["trigger_at"] = 0.50
        assert p2.model_overrides["gpt-4o"]["trigger_at"] == 0.88
        assert adapters.BALANCED_POLICY.model_overrides["gpt-4o"]["trigger_at"] == 0.88

    def test_compute_context_budget_matches_budgeter_and_caches(self):
        from praisonaiagents.context import adapters, budgeter
        from praisonaiagents.context.policy import get_default_policy

        adapters._MODEL_BUDGET_CACHE.clear()
        policy = get_default_policy()
        messages = [{"role": "user", "content": "Hello world"}]

        r1 = policy.compute_context_budget(messages=messages, model="gpt-4o-mini")
        r2 = policy.compute_context_budget(messages=messages, model="gpt-4o-mini")

        expected_limit = budgeter.get_model_limit("gpt-4o-mini")
        expected_usable = budgeter.ContextBudgeter(
            model="gpt-4o-mini", model_limit=expected_limit
        ).usable

        assert r1.available_tokens == expected_usable
        assert r1.details["model_limit"] == expected_limit
        assert (
            r2.route, r2.current_tokens, r2.available_tokens,
            r2.utilization, r2.needs_action, r2.recommended_strategy, r2.details,
        ) == (
            r1.route, r1.current_tokens, r1.available_tokens,
            r1.utilization, r1.needs_action, r1.recommended_strategy, r1.details,
        )
        assert len(adapters._MODEL_BUDGET_CACHE) >= 1

    def test_compute_context_budget_respects_litellm_and_local_probe_updates(self, monkeypatch):
        import sys
        from praisonaiagents.context import adapters
        from praisonaiagents.context.policy import get_default_policy
        from praisonaiagents.local import embed

        adapters._MODEL_BUDGET_CACHE.clear()
        policy = get_default_policy()
        msgs = [{"role": "user", "content": "hi"}]

        fake_cost_a = {"custom-speed-model": {"max_input_tokens": 16000, "max_output_tokens": 2000}}
        monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(model_cost=fake_cost_a))
        res_a = policy.compute_context_budget(messages=msgs, model="custom-speed-model")
        assert res_a.details["model_limit"] == 16000
        assert res_a.available_tokens == 14000

        # Replacing litellm.model_cost invalidates the cached entry immediately.
        fake_cost_b = {"custom-speed-model": {"max_input_tokens": 32000, "max_output_tokens": 4000}}
        monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(model_cost=fake_cost_b))
        res_b = policy.compute_context_budget(messages=msgs, model="custom-speed-model")
        assert res_b.details["model_limit"] == 32000
        assert res_b.available_tokens == 28000

        # Probing a local model window updates the cached budget too.
        monkeypatch.setitem(embed._MODEL_FACTS, "custom-speed-model", {"context_length": 40960})
        res_c = policy.compute_context_budget(messages=msgs, model="custom-speed-model")
        assert res_c.details["model_limit"] == 40960

    def test_get_default_policy_covers_all_dataclass_fields(self):
        import dataclasses
        from praisonaiagents.context.adapters import (
            ContextCompactionPolicyAdapter,
            get_default_policy_impl,
        )

        expected_fields = {
            "trigger_at",
            "strategy",
            "preserve_last_n_turns",
            "max_compaction_attempts",
            "target_utilization",
            "aggressive_tool_truncation",
            "model_overrides",
        }
        actual_fields = {f.name for f in dataclasses.fields(ContextCompactionPolicyAdapter)}
        assert actual_fields == expected_fields
        inst = get_default_policy_impl()
        assert set(vars(inst).keys()) == actual_fields

    def test_compute_context_budget_invalidates_on_inplace_litellm_mutation(self, monkeypatch):
        import sys
        from praisonaiagents.context import adapters
        from praisonaiagents.context.policy import get_default_policy

        adapters._MODEL_BUDGET_CACHE.clear()
        policy = get_default_policy()
        msgs = [{"role": "user", "content": "hi"}]

        shared_cost = {
            "inplace-model": {"max_input_tokens": 16000, "max_output_tokens": 2000}
        }
        monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(model_cost=shared_cost))

        r1 = policy.compute_context_budget(messages=msgs, model="inplace-model")
        assert r1.details["model_limit"] == 16000
        assert r1.available_tokens == 14000

        # Mutate the existing entry in-place (same dict id and len).
        shared_cost["inplace-model"]["max_input_tokens"] = 64000
        shared_cost["inplace-model"]["max_output_tokens"] = 4000
        r2 = policy.compute_context_budget(messages=msgs, model="inplace-model")
        assert r2.details["model_limit"] == 64000
        assert r2.available_tokens == 60000

        # Provider-prefixed model name resolves via base key and observes in-place updates too.
        r3 = policy.compute_context_budget(messages=msgs, model="openai/inplace-model")
        assert r3.details["model_limit"] == 64000
        shared_cost["inplace-model"]["max_input_tokens"] = 32000
        r4 = policy.compute_context_budget(messages=msgs, model="openai/inplace-model")
        assert r4.details["model_limit"] == 32000

    def test_compute_context_budget_bypasses_cache_when_bundled_cost_patched_or_non_str_model(self, monkeypatch):
        import sys
        from praisonaiagents.context import adapters, budgeter
        from praisonaiagents.context.policy import get_default_policy

        adapters._MODEL_BUDGET_CACHE.clear()
        policy = get_default_policy()
        msgs = [{"role": "user", "content": "hi"}]

        # Populate cache first for a model with no live litellm module.
        monkeypatch.delitem(sys.modules, "litellm", raising=False)
        r_before = policy.compute_context_budget(messages=msgs, model="patched-bundled-model")
        assert r_before.details["model_limit"] == budgeter.MODEL_LIMITS["default"]

        # Patching _bundled_model_cost must bypass the cached entry.
        monkeypatch.setattr(
            budgeter,
            "_bundled_model_cost",
            lambda: {"patched-bundled-model": {"max_input_tokens": 50000, "max_output_tokens": 5000}},
        )
        r_after = policy.compute_context_budget(messages=msgs, model="patched-bundled-model")
        assert r_after.details["model_limit"] == 50000
        assert r_after.available_tokens == 45000

        # Non-string models (None and unhashable dict) must not crash.
        for bad_model in (None, {"model": "gpt-4o"}):
            r_bad = policy.compute_context_budget(messages=msgs, model=bad_model)
            assert r_bad.details["model_limit"] == budgeter.MODEL_LIMITS["default"]
            assert r_bad.available_tokens > 0

        # Local probe error must be logged/ignored rather than crashing budget lookup.
        from praisonaiagents.local import embed

        monkeypatch.setitem(embed._MODEL_FACTS, "broken-local", {"context_length": 4096})
        monkeypatch.setattr(embed, "context_length_for", lambda _m: (_ for _ in ()).throw(RuntimeError("boom")))
        r_err = policy.compute_context_budget(messages=msgs, model="gpt-4o-mini")
        assert r_err.available_tokens > 0

    def test_compute_context_budget_embed_patch_never_reads_stale_or_poisons_cache(self, monkeypatch):
        import sys
        from praisonaiagents.context import adapters, budgeter
        from praisonaiagents.context.policy import get_default_policy
        from praisonaiagents.local import embed

        adapters._MODEL_BUDGET_CACHE.clear()
        monkeypatch.delitem(sys.modules, "litellm", raising=False)
        monkeypatch.setattr(embed, "_MODEL_FACTS", {})
        policy = get_default_policy()
        msgs = [{"role": "user", "content": "hi"}]

        # 1. Cold cache + patched context_length_for (even before _DEFAULT_EMBED_CONTEXT_LENGTH_FOR is bound)
        #    must return patched limit AND must NOT poison _MODEL_BUDGET_CACHE for subsequent unpatched calls.
        with monkeypatch.context() as mp:
            mp.setattr(adapters, "_DEFAULT_EMBED_CONTEXT_LENGTH_FOR", None)
            mp.setattr(embed, "context_length_for", lambda _m: 40960)
            r_patched = policy.compute_context_budget(messages=msgs, model="poison-check-model")
            assert r_patched.details["model_limit"] == 40960
            assert adapters._DEFAULT_EMBED_CONTEXT_LENGTH_FOR is None
            assert not any(k[0] == "poison-check-model" for k in adapters._MODEL_BUDGET_CACHE)

        # After unpatching, uncached default must be observed cleanly.
        r_unpatched = policy.compute_context_budget(messages=msgs, model="poison-check-model")
        assert r_unpatched.details["model_limit"] == budgeter.MODEL_LIMITS["default"]

        # 2. Warm cache + patched context_length_for with empty _MODEL_FACTS must bypass stale cache.
        with monkeypatch.context() as mp:
            mp.setattr(embed, "context_length_for", lambda _m: 24576)
            r_after_warm = policy.compute_context_budget(messages=msgs, model="poison-check-model")
            assert r_after_warm.details["model_limit"] == 24576

        # 3. Patching _raw_output_reserve or _fit_reserve_to_window bypasses warmed cache too.
        with monkeypatch.context() as mp:
            mp.setattr(budgeter, "_raw_output_reserve", lambda _m: 1000)
            r_raw = policy.compute_context_budget(messages=msgs, model="poison-check-model")
            assert r_raw.available_tokens == budgeter.MODEL_LIMITS["default"] - 1000

        with monkeypatch.context() as mp:
            mp.setattr(budgeter, "_fit_reserve_to_window", lambda _lim, _res: 2500)
            r_fit = policy.compute_context_budget(messages=msgs, model="poison-check-model")
            assert r_fit.available_tokens == budgeter.MODEL_LIMITS["default"] - 2500

        # 4. Cold-start @functools.wraps patch on embed.context_length_for must not bind as default.
        import functools

        real_embed_fn = embed.context_length_for

        @functools.wraps(real_embed_fn)
        def wrapped_embed_fn(_m):
            return 32768

        with monkeypatch.context() as mp:
            mp.setattr(adapters, "_DEFAULT_EMBED_CONTEXT_LENGTH_FOR", None)
            mp.setattr(embed, "context_length_for", wrapped_embed_fn)
            r_wrapped = policy.compute_context_budget(messages=msgs, model="wrapped-embed-model")
            assert r_wrapped.details["model_limit"] == 32768
            assert adapters._DEFAULT_EMBED_CONTEXT_LENGTH_FOR is None
            assert not any(k[0] == "wrapped-embed-model" for k in adapters._MODEL_BUDGET_CACHE)


# ── 2. estimate_tool_schema_tokens fast path (context/tokens.py) ────────────


class TestEstimateToolSchemaTokensFastPath:
    def test_callable_tool_avoids_json_dumps_type_error(self, monkeypatch):
        from praisonaiagents.context import tokens
        from praisonaiagents.tools import BaseTool

        def add(a: int, b: int) -> int:
            """Add two numbers."""
            return a + b

        class DummyTool(BaseTool):
            name = "dummy"
            description = "Dummy tool"

            def run(self, x: str) -> str:
                return x

        dumps_calls = []
        real_dumps = json.dumps

        def spy_dumps(obj, *args, **kwargs):
            dumps_calls.append(obj)
            return real_dumps(obj, *args, **kwargs)

        monkeypatch.setattr(tokens.json, "dumps", spy_dumps)

        assert tokens.estimate_tool_schema_tokens([add]) == 100
        assert tokens.estimate_tool_schema_tokens([add, DummyTool()]) == 200
        # Never attempted json.dumps on non-JSON-serializable callables/BaseTool.
        assert dumps_calls == []

    def test_mixed_callable_and_dict_matches_expected_without_batch_error(self, monkeypatch):
        from praisonaiagents.context import tokens

        def add(a: int, b: int) -> int:
            return a + b

        valid_dict = {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
        expected_dict_tokens = tokens.estimate_tokens_heuristic(json.dumps(valid_dict))

        errors = []
        real_dumps = json.dumps

        def spy_dumps(obj, *args, **kwargs):
            try:
                return real_dumps(obj, *args, **kwargs)
            except Exception as exc:
                errors.append(exc)
                raise

        monkeypatch.setattr(tokens.json, "dumps", spy_dumps)
        got = tokens.estimate_tool_schema_tokens([add, valid_dict])
        assert got == 100 + expected_dict_tokens
        assert errors == []

    def test_json_serializable_strings_and_dicts_preserve_exact_semantics(self):
        from praisonaiagents.context import tokens

        names = ["get_weather"]
        assert tokens.estimate_tool_schema_tokens(names) == tokens.estimate_tokens_heuristic(
            json.dumps(names)
        )
        schemas = [{"type": "function", "function": {"name": "a"}}]
        assert tokens.estimate_tool_schema_tokens(schemas) == tokens.estimate_tokens_heuristic(
            json.dumps(schemas)
        )


# ── 3. Async tool policy/guardrail thread-hop skip (execution_mixin.py) ─────


class TestAsyncToolGuardrailFastPath:
    def test_async_tool_skips_to_thread_when_no_policy_or_guardrails(self, monkeypatch):
        from praisonaiagents import Agent

        async def add(a: int, b: int) -> int:
            return a + b

        agent = Agent(name="fast-async", instructions="test", tools=[add], output="silent")

        thread_calls = []
        real_to_thread = asyncio.to_thread

        async def spy_to_thread(func, *args, **kwargs):
            thread_calls.append(getattr(func, "__name__", repr(func)))
            return await real_to_thread(func, *args, **kwargs)

        monkeypatch.setattr(asyncio, "to_thread", spy_to_thread)

        result = asyncio.run(agent.execute_tool_async("add", {"a": 2, "b": 3}))
        assert result == 5
        assert "_check_tool_policy_and_guardrails" not in thread_calls
        assert "_apply_tool_result_guardrails" not in thread_calls

    def test_async_tool_still_enforces_policy_and_guardrails_via_to_thread(self, monkeypatch):
        from praisonaiagents import Agent, tool

        class DenyPolicy:
            def check_tool(self, name, arguments):
                return SimpleNamespace(allowed=False, reason="blocked by policy")

        async def add(a: int, b: int) -> int:
            return a + b

        agent = Agent(name="policy-async", instructions="test", tools=[add], output="silent")
        agent._policy = DenyPolicy()

        thread_calls = []
        real_to_thread = asyncio.to_thread

        async def spy_to_thread(func, *args, **kwargs):
            thread_calls.append(getattr(func, "__name__", repr(func)))
            return await real_to_thread(func, *args, **kwargs)

        monkeypatch.setattr(asyncio, "to_thread", spy_to_thread)

        result = asyncio.run(agent.execute_tool_async("add", {"a": 2, "b": 3}))
        assert isinstance(result, dict) and result.get("policy_denied") is True
        assert "_check_tool_policy_and_guardrails" in thread_calls

        # Per-tool input & output guardrails must still run.
        @tool(
            input_guardrails=[lambda args: (False, "no negatives") if args.get("a", 0) < 0 else (True, args)],
            output_guardrails=[lambda res: (True, f"redacted:{res}")],
        )
        async def guarded_add(a: int, b: int) -> int:
            return a + b

        agent2 = Agent(name="guarded-async", instructions="test", tools=[guarded_add], output="silent")
        thread_calls.clear()

        denied = asyncio.run(agent2.execute_tool_async("guarded_add", {"a": -1, "b": 2}))
        assert isinstance(denied, dict) and denied.get("guardrail_denied") is True
        assert "_check_tool_policy_and_guardrails" in thread_calls

        thread_calls.clear()
        ok = asyncio.run(agent2.execute_tool_async("guarded_add", {"a": 2, "b": 3}))
        assert ok == "redacted:5"
        assert "_check_tool_policy_and_guardrails" in thread_calls
        assert "_apply_tool_result_guardrails" in thread_calls

    def test_async_tool_still_enforces_tool_availability(self):
        from praisonaiagents import Agent, BaseTool

        class UnavailableTool(BaseTool):
            name = "unavailable_tool"
            description = "Never available"

            def check_availability(self):
                return False, "missing credentials"

            def run(self) -> str:
                return "should not run"

        agent = Agent(
            name="avail-async",
            instructions="test",
            tools=[UnavailableTool()],
            output="silent",
        )
        result = asyncio.run(agent.execute_tool_async("unavailable_tool", {}))
        assert isinstance(result, dict)
        assert "not available" in result.get("error", "")

    def test_async_tool_respects_direct_patch_on_tool_execution_mixin(self, monkeypatch):
        from praisonaiagents import Agent
        from praisonaiagents.agent.tool_execution import ToolExecutionMixin

        async def add(a: int, b: int) -> int:
            return a + b

        agent = Agent(name="patch-mixin-async", instructions="test", tools=[add], output="silent")
        seen = []

        def fake_check(self, fn_name, args, tools=None):
            seen.append(fn_name)
            return {"error": "blocked by mixin patch", "policy_denied": True}

        monkeypatch.setattr(ToolExecutionMixin, "_check_tool_policy_and_guardrails", fake_check)
        res = asyncio.run(agent.execute_tool_async("add", {"a": 1, "b": 2}))
        assert seen == ["add"]
        assert isinstance(res, dict) and res.get("policy_denied") is True


# ── 4. _offered_first fast path (agent/tool_execution.py) ───────────────────


class TestOfferedFirstFastPath:
    def test_single_and_empty_tool_lists_skip_sort(self):
        from praisonaiagents.agent.tool_execution import _offered_first

        def add(a: int, b: int) -> int:
            return a + b

        single = [add]
        assert _offered_first(single, "add") is single
        empty = []
        assert _offered_first(empty, "add") is empty

    def test_multi_tool_list_orders_offered_name_first(self):
        from praisonaiagents import tool
        from praisonaiagents.agent.tool_execution import _offered_first

        @tool(name="search_a")
        def search(q: str) -> str:
            return q

        def search_exact(q: str) -> str:
            return q

        search_exact.__name__ = "search"
        ordered = _offered_first([search, search_exact], "search")
        assert ordered[0] is search_exact


# ── 5. format_tools & llm_end fast paths (llm/openai_client.py) ─────────────


class TestOpenAIClientHotPaths:
    def test_format_tools_fast_path_skips_cache_key_hashing_for_ready_schemas(self, monkeypatch):
        from praisonaiagents.llm.openai_client import OpenAIClient
        from praisonaiagents.tools import schema as schema_mod

        client = OpenAIClient(api_key="test")
        ready_schema = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "strict": True,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "tags": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["city"],
                        "additionalProperties": False,
                    },
                },
            }
        ]

        def fail_if_called(_tools):
            raise AssertionError("tools_cache_key should not run for ready OpenAI dicts")

        monkeypatch.setattr(schema_mod, "tools_cache_key", fail_if_called)

        out = client.format_tools(ready_schema)
        assert out == ready_schema
        # Outer dicts are shallow-copied so top-level mutation does not bleed.
        assert out[0] is not ready_schema[0]

    def test_format_tools_falls_back_for_array_fix_callables_hosted_and_malformed(self):
        from praisonaiagents.llm.openai_client import OpenAIClient
        from praisonaiagents.tools import BaseTool, WebSearchTool

        client = OpenAIClient(api_key="test")

        # Missing array "items" must still be normalized by _fix_array_schemas.
        unfixed = [
            {
                "type": "function",
                "function": {
                    "name": "tag_items",
                    "parameters": {
                        "type": "object",
                        "properties": {"tags": {"type": "array"}},
                    },
                },
            }
        ]
        fixed = client.format_tools(unfixed)
        assert fixed[0]["function"]["parameters"]["properties"]["tags"]["items"] == {"type": "string"}

        # Callables, BaseTool, hosted tools, and malformed dicts all keep exact behavior.
        def add(a: int, b: int) -> int:
            """Add two integers."""
            return a + b

        class EchoTool(BaseTool):
            name = "echo"
            description = "Echo text"

            def run(self, text: str) -> str:
                return text

        mixed = client.format_tools([add, EchoTool(), WebSearchTool(), {"type": "function"}])
        names = [t["function"]["name"] if t.get("type") == "function" else t.get("type") for t in mixed]
        assert "add" in names
        assert "echo" in names
        assert "web_search_preview" in names
        assert len(mixed) == 3

        # Unserializable & circular dicts still return None cleanly.
        assert client.format_tools([
            {"type": "function", "function": {"name": "bad", "parameters": {"default": object()}}}
        ]) is None
        circular = {"type": "function", "function": {"name": "cyc", "parameters": {}}}
        circular["function"]["parameters"]["self"] = circular
        assert client.format_tools([circular]) is None

    def test_llm_end_skips_cost_calculation_when_no_callback_registered(self, monkeypatch):
        import praisonaiagents.llm._cost as _cost
        import praisonaiagents.main as _main
        from praisonaiagents.llm.openai_client import OpenAIClient

        client = OpenAIClient(api_key="test")
        fake_response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Hello", tool_calls=None), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )

        async def fake_acreate(**kwargs):
            return fake_response

        monkeypatch.setattr(client, "acreate_completion", fake_acreate)
        monkeypatch.setattr(_main, "sync_display_callbacks", {})

        cost_calls = []
        monkeypatch.setattr(_cost, "calculate_cost", lambda *a, **kw: cost_calls.append((a, kw)) or 0.001)

        out = asyncio.run(
            client.achat_completion_with_tools(
                messages=[{"role": "user", "content": "hi"}],
                model="gpt-4o-mini",
                stream=False,
            )
        )
        assert out is fake_response
        assert cost_calls == []

        # When an llm_end callback IS registered, cost calculation and dispatch still run.
        seen = []
        monkeypatch.setattr(_main, "sync_display_callbacks", {"llm_end": lambda **kw: seen.append(kw)})
        out2 = asyncio.run(
            client.achat_completion_with_tools(
                messages=[{"role": "user", "content": "hi"}],
                model="gpt-4o-mini",
                stream=False,
            )
        )
        assert out2 is fake_response
        assert len(cost_calls) == 1
        assert len(seen) == 1
        assert seen[0]["cost"] == 0.001
        assert seen[0]["tokens_in"] == 10
        assert seen[0]["tokens_out"] == 5
