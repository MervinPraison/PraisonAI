"""Unit tests for GPT-6 / GPT-6 Luna compatibility across capabilities,
OpenAIClient (Responses API & Chat Completions), LLM, thinking/effort, and
Agent self-reflection.
"""

import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel

os.environ.setdefault("OPENAI_API_KEY", "sk-test-not-real")

import praisonaiagents.llm.model_capabilities as mc
from praisonaiagents.llm.openai_client import OpenAIClient, _normalize_chat_params
from praisonaiagents.thinking.effort import (
    EFFORT_LEVELS,
    normalize_effort,
    resolve_reasoning_params,
)


LUNA_VARIANTS = [
    "gpt-6-luna",
    "openai/gpt-6-luna",
    "azure/gpt-6-luna",
    "openrouter/openai/gpt-6-luna",
    "gpt-6-luna-2026-09-22",
]

NON_LUNA_GPT6 = ["gpt-6", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.2-astra"]
GPT6_OFF_CASES = [
    ("gpt-6-luna", "none"),
    ("gpt-6.1-terra", "none"),
    ("gpt-6.2-sol", None),
    ("gpt-6.2-astra", None),
    ("gpt-6", None),
]

SAMPLE_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get weather",
        "parameters": {"type": "object", "properties": {}},
    },
}


class _AnswerSchema(BaseModel):
    answer: str


class TestModelCapabilitiesGpt6Luna:
    """is_reasoning_model, is_gpt6_luna_model, and lean fallback capability checks."""

    @pytest.fixture
    def no_litellm(self, monkeypatch):
        monkeypatch.setattr(mc, "_get_litellm", lambda: None)
        cached_fns = (
            mc.is_reasoning_model,
            mc.supports_structured_outputs,
            mc.supports_function_calling,
            mc.supports_parallel_function_calling,
            mc.supports_prompt_caching,
            mc.supports_vision,
            mc.supports_pdf_input,
        )
        for fn in cached_fns:
            fn.cache_clear()
        yield
        for fn in cached_fns:
            fn.cache_clear()

    @pytest.mark.parametrize("model", LUNA_VARIANTS)
    def test_is_gpt6_luna_model_variants(self, model):
        assert mc.is_gpt6_luna_model(model) is True

    @pytest.mark.parametrize("model", ["gpt-6", "gpt-6-lunar", "gpt-5", "gpt-4o", "", None])
    def test_is_gpt6_luna_model_non_luna(self, model):
        assert mc.is_gpt6_luna_model(model) is False

    @pytest.mark.parametrize(
        "model",
        LUNA_VARIANTS
        + [
            "gpt-6",
            "openai/gpt-6",
            "gpt-6.1-terra",
            "gpt-6.2-sol",
            "openai/gpt-6.2-sol",
            "azure/gpt-6.2-sol",
            "gpt-6.2-sol-2026-11-01",
            "gpt-6.2-astra",
        ],
    )
    def test_is_gpt6_model_variants(self, model):
        assert mc.is_gpt6_model(model) is True

    @pytest.mark.parametrize("model", ["gpt-5", "gpt-4o", "gpt-60", "o3", "", None])
    def test_is_gpt6_model_non_gpt6(self, model):
        assert mc.is_gpt6_model(model) is False

    @pytest.mark.parametrize("model", LUNA_VARIANTS + ["gpt-6", "openai/gpt-6"])
    def test_is_reasoning_model_and_fallbacks_without_litellm(self, model, no_litellm):
        assert mc.is_reasoning_model(model) is True
        assert mc.supports_structured_outputs(model) is True
        assert mc.supports_function_calling(model) is True
        assert mc.supports_parallel_function_calling(model) is True
        assert mc.supports_prompt_caching(model) is True
        assert mc.supports_vision(model) is True
        assert mc.supports_pdf_input(model) is True


class TestResponsesApiSupport:
    """OpenAIClient and LLM Responses API routing and input normalization."""

    @pytest.mark.parametrize("model", ["gpt-6-luna", "openai/gpt-6-luna", "azure/gpt-6-luna", "gpt-6"])
    def test_openai_client_supports_responses_api(self, model):
        assert OpenAIClient._supports_responses_api(model) is True

    @pytest.mark.parametrize(
        "model",
        [
            "gpt-6-luna",
            "openai/gpt-6-luna",
            "azure/gpt-6-luna",
            "gpt-5",
            "openai/gpt-5",
            "azure/gpt-5",
        ],
    )
    def test_llm_supports_responses_api(self, model):
        pytest.importorskip("litellm")
        from praisonaiagents.llm.llm import LLM

        llm = LLM(model=model)
        assert llm._supports_responses_api() is True

    def test_build_responses_input_maps_token_limits(self):
        client = OpenAIClient.__new__(OpenAIClient)
        msgs = [{"role": "user", "content": "hello"}]

        p1 = client._build_responses_input(msgs, "gpt-6-luna", temperature=0.3, max_tokens=256)
        assert p1["max_output_tokens"] == 256
        assert "max_tokens" not in p1
        assert (p1["temperature"], p1["reasoning"]) == (0.3, {"effort": "none"})

        p2 = client._build_responses_input(
            msgs, "gpt-6-luna", temperature=1.0, max_completion_tokens=512, max_tokens=256
        )
        assert p2["max_output_tokens"] == 512
        assert not {"temperature", "reasoning"} & set(p2)

        p3 = client._build_responses_input(
            msgs, "gpt-6-luna", temperature=1.0, max_output_tokens=1024, max_completion_tokens=512
        )
        assert p3["max_output_tokens"] == 1024

        p4 = client._build_responses_input(
            msgs, "gpt-6-luna", temperature=1.0, max_tokens=None, max_completion_tokens=None
        )
        assert "max_output_tokens" not in p4

    def test_build_responses_input_normalizes_off_and_minimal_for_luna(self):
        client = OpenAIClient.__new__(OpenAIClient)
        msgs = [{"role": "user", "content": "hello"}]

        p_off = client._build_responses_input(msgs, "gpt-6-luna", reasoning_effort="off")
        assert p_off["reasoning"] == {"effort": "none"}

        p_min = client._build_responses_input(msgs, "openai/gpt-6-luna", reasoning_effort="minimal")
        assert p_min["reasoning"] == {"effort": "low"}

        # Reasoning models outside GPT-6 pass through untouched.
        p_other = client._build_responses_input(msgs, "gpt-5", reasoning_effort="minimal")
        assert p_other["reasoning"] == {"effort": "minimal"}

    @pytest.mark.parametrize("model, expected", GPT6_OFF_CASES)
    def test_native_responses_maps_off_only_when_supported(self, model, expected):
        client = OpenAIClient.__new__(OpenAIClient)
        params = client._build_responses_input(
            [{"role": "user", "content": "hello"}], model, reasoning_effort="off"
        )
        if expected is None:
            assert "reasoning" not in params
        else:
            assert params["reasoning"] == {"effort": expected}

    @pytest.mark.parametrize("model", NON_LUNA_GPT6)
    def test_native_responses_preserves_minimal_alias_for_gpt6(self, model):
        client = OpenAIClient.__new__(OpenAIClient)
        params = client._build_responses_input(
            [{"role": "user", "content": "hello"}], model, reasoning_effort="minimal"
        )
        assert params["reasoning"] == {"effort": "low"}

    @pytest.mark.parametrize("model", NON_LUNA_GPT6)
    def test_responses_keeps_explicit_effort_and_responses_tools(self, model):
        client = OpenAIClient(api_key="sk-test")
        responses = MagicMock()
        responses.create.return_value = {
            "status": "completed",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
        }
        client._sync_client = SimpleNamespace(responses=responses)

        result = client.create_completion(
            [{"role": "user", "content": "hello"}],
            model=model,
            tools=[SAMPLE_TOOL],
            reasoning_effort="high",
        )

        assert result.choices[0].message.content == "ok"
        sent = responses.create.call_args.kwargs
        assert sent["tools"][0]["name"] == SAMPLE_TOOL["function"]["name"]
        assert sent["reasoning"] == {"effort": "high"}

    @pytest.mark.parametrize("model, expected", GPT6_OFF_CASES)
    def test_llm_responses_maps_explicit_off_by_model(self, model, expected):
        pytest.importorskip("litellm")
        from praisonaiagents.llm.llm import LLM

        llm = LLM(model=f"openai/{model}", reasoning_effort="off")
        sent = llm._build_responses_params(
            [{"role": "user", "content": "hello"}], tools=[SAMPLE_TOOL]
        )

        assert sent["tools"][0]["name"] == SAMPLE_TOOL["function"]["name"]
        if expected is None:
            assert "reasoning" not in sent
        else:
            assert sent["reasoning"] == {"effort": expected}

    def test_llm_build_responses_params_response_format_api_version_and_max_tokens(self):
        pytest.importorskip("litellm")
        from praisonaiagents.llm.llm import LLM

        msgs = [{"role": "user", "content": "hi"}]

        # 1. response_format json_object + azure api_version + per-call max_tokens
        llm_json = LLM(
            model="azure/gpt-6-luna",
            api_version="2025-04-01-preview",
            response_format={"type": "json_object"},
        )
        p_json = llm_json._build_responses_params(msgs, max_tokens=256)
        assert p_json["api_version"] == "2025-04-01-preview"
        assert p_json["text"] == {"format": {"type": "json_object"}}
        assert "response_format" not in p_json
        assert p_json["max_output_tokens"] == 256
        assert "max_tokens" not in p_json

        # 2. response_format json_schema + per-call max_completion_tokens
        schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        llm_schema = LLM(
            model="azure/gpt-5",
            api_version="2025-03-01-preview",
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "my_schema", "schema": schema, "strict": True},
            },
            max_tokens=100,
        )
        p_schema = llm_schema._build_responses_params(
            msgs, max_completion_tokens=512, max_tokens=256
        )
        assert p_schema["api_version"] == "2025-03-01-preview"
        assert p_schema["text"] == {
            "format": {
                "type": "json_schema",
                "name": "my_schema",
                "schema": schema,
                "strict": True,
            }
        }
        assert p_schema["max_output_tokens"] == 512
        assert "max_tokens" not in p_schema
        assert "max_completion_tokens" not in p_schema

        # 3. explicit max_output_tokens takes precedence over max_completion_tokens/max_tokens
        p_explicit = llm_schema._build_responses_params(
            msgs, max_output_tokens=1024, max_completion_tokens=512, max_tokens=256
        )
        assert p_explicit["max_output_tokens"] == 1024
        assert "max_tokens" not in p_explicit
        assert "max_completion_tokens" not in p_explicit


class TestNormalizeChatParamsGpt6Luna:
    """_normalize_chat_params rules for gpt-6-luna on Chat Completions."""

    def test_default_call_strips_temperature_and_maps_max_tokens(self):
        params = _normalize_chat_params(
            {
                "model": "gpt-6-luna",
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 1.0,
                "max_tokens": 200,
            }
        )
        assert "temperature" not in params
        assert "max_tokens" not in params
        assert params["max_completion_tokens"] == 200
        assert "reasoning_effort" not in params

    @pytest.mark.parametrize("model", LUNA_VARIANTS)
    def test_tools_inject_reasoning_effort_none(self, model):
        params = _normalize_chat_params(
            {
                "model": model,
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [SAMPLE_TOOL],
            }
        )
        assert params["reasoning_effort"] == "none"

    @pytest.mark.parametrize("model", NON_LUNA_GPT6)
    def test_non_luna_tools_and_sampling_do_not_force_reasoning_off(self, model):
        params = _normalize_chat_params({
            "model": f"openai/{model}",
            "tools": [SAMPLE_TOOL],
            "temperature": 0.5,
            "top_p": 0.8,
            "max_tokens": 128,
        })

        assert "reasoning_effort" not in params
        assert "temperature" not in params
        assert "top_p" not in params
        assert "max_tokens" not in params
        assert params["max_completion_tokens"] == 128

    @pytest.mark.parametrize("model, expected", GPT6_OFF_CASES)
    def test_native_chat_maps_explicit_off_by_model(self, model, expected):
        params = _normalize_chat_params({
            "model": f"openai/{model}",
            "reasoning_effort": "off",
            "temperature": 0.5,
        })

        if expected is None:
            assert "reasoning_effort" not in params
        else:
            assert params["reasoning_effort"] == expected
        if model != "gpt-6-luna":
            assert "temperature" not in params

    @pytest.mark.parametrize("model", NON_LUNA_GPT6)
    def test_native_chat_preserves_minimal_alias_for_gpt6(self, model):
        params = _normalize_chat_params({"model": model, "reasoning_effort": "minimal"})
        assert params["reasoning_effort"] == "low"

    def test_non_default_sampling_injects_none_and_keeps_sampling_params(self):
        params = _normalize_chat_params(
            {
                "model": "gpt-6-luna",
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.4,
                "top_p": 0.9,
                "logprobs": True,
                "presence_penalty": 0.5,
                "max_tokens": 128,
            }
        )
        assert params["reasoning_effort"] == "none"
        assert params["temperature"] == 0.4
        assert params["top_p"] == 0.9
        assert params["logprobs"] is True
        assert "presence_penalty" not in params
        assert "max_tokens" not in params
        assert params["max_completion_tokens"] == 128

    def test_explicit_high_reasoning_effort_respected_and_strips_temperature(self):
        params = _normalize_chat_params(
            {
                "model": "gpt-6-luna",
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.4,
                "tools": [SAMPLE_TOOL],
                "reasoning_effort": "high",
                "logprobs": True,
                "top_logprobs": 5,
            }
        )
        assert params["reasoning_effort"] == "high"
        assert "temperature" not in params
        assert "logprobs" not in params
        assert "top_logprobs" not in params

    def test_logprobs_and_top_logprobs_stripped_on_non_luna_reasoning_model(self):
        params = _normalize_chat_params(
            {
                "model": "gpt-5",
                "messages": [{"role": "user", "content": "hi"}],
                "logprobs": True,
                "top_logprobs": 3,
            }
        )
        assert "logprobs" not in params
        assert "top_logprobs" not in params

    def test_normalize_chat_params_maps_off_to_none_and_minimal_to_low_for_luna(self):
        p_off = _normalize_chat_params(
            {
                "model": "gpt-6-luna",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "off",
            }
        )
        assert p_off["reasoning_effort"] == "none"

        p_min = _normalize_chat_params(
            {
                "model": "gpt-6-luna",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "minimal",
                "temperature": 0.2,
            }
        )
        assert p_min["reasoning_effort"] == "low"
        assert "temperature" not in p_min


class TestStructuredOutputParse:
    """parse_structured_output and aparse_structured_output normalize params."""

    def _client(self):
        client = OpenAIClient(api_key="test", base_url="http://localhost:1/v1")
        parsed_resp = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(parsed=_AnswerSchema(answer="42")))]
        )
        client._sync_client = MagicMock()
        client._sync_client.beta.chat.completions.parse.return_value = parsed_resp
        client._async_client = MagicMock()
        client._async_client.beta.chat.completions.parse = AsyncMock(return_value=parsed_resp)
        return client

    def test_sync_parse_omits_temperature_and_maps_max_tokens_for_gpt6_luna(self):
        client = self._client()
        result = client.parse_structured_output(
            messages=[{"role": "user", "content": "answer"}],
            response_format=_AnswerSchema,
            model="gpt-6-luna",
            max_tokens=100,
        )
        assert result == _AnswerSchema(answer="42")
        sent = client._sync_client.beta.chat.completions.parse.call_args.kwargs
        assert "temperature" not in sent
        assert "max_tokens" not in sent
        assert sent["max_completion_tokens"] == 100

    def test_async_parse_omits_temperature_and_maps_max_tokens_for_gpt6_luna(self):
        client = self._client()
        result = asyncio.run(
            client.aparse_structured_output(
                messages=[{"role": "user", "content": "answer"}],
                response_format=_AnswerSchema,
                model="gpt-6-luna",
                max_tokens=100,
            )
        )
        assert result == _AnswerSchema(answer="42")
        sent = client._async_client.beta.chat.completions.parse.call_args.kwargs
        assert "temperature" not in sent
        assert "max_tokens" not in sent
        assert sent["max_completion_tokens"] == 100


class TestLLMChatCompletionsGpt6Luna:
    """LLM._build_completion_params for gpt-6-luna and gpt-6* via LiteLLM."""

    def test_gpt6_luna_with_tools_sets_reasoning_effort_none_and_allowed_params(self):
        pytest.importorskip("litellm")
        from praisonaiagents.llm.llm import LLM

        llm = LLM(model="openai/gpt-6-luna")
        params = llm._build_completion_params(
            messages=[{"role": "user", "content": "hi"}],
            tools=[SAMPLE_TOOL],
        )
        assert params["reasoning_effort"] == "none"
        assert "reasoning_effort" in params["allowed_openai_params"]

    @pytest.mark.parametrize("model", NON_LUNA_GPT6)
    def test_non_luna_chat_tools_leave_unspecified_effort_unset(self, model):
        pytest.importorskip("litellm")
        from praisonaiagents.llm.llm import LLM

        llm = LLM(model=f"openai/{model}")
        params = llm._build_completion_params(
            messages=[{"role": "user", "content": "hi"}],
            tools=[SAMPLE_TOOL],
            temperature=0.5,
            top_p=0.8,
        )
        assert "reasoning_effort" not in params
        assert "temperature" not in params
        assert "top_p" not in params

    def test_gpt6_luna_with_explicit_sampling_sets_reasoning_effort_none(self):
        pytest.importorskip("litellm")
        from praisonaiagents.llm.llm import LLM

        llm = LLM(model="openai/gpt-6-luna", temperature=0.4, top_p=0.9)
        params = llm._build_completion_params(
            messages=[{"role": "user", "content": "hi"}],
        )
        assert params["reasoning_effort"] == "none"
        assert params["temperature"] == 0.4
        assert params["top_p"] == 0.9
        assert "reasoning_effort" in params["allowed_openai_params"]

    def test_gpt6_luna_with_explicit_high_effort_preserves_effort_and_allows_param(self):
        pytest.importorskip("litellm")
        from praisonaiagents.llm.llm import LLM

        llm = LLM(model="openai/gpt-6-luna", reasoning_effort="high")
        params = llm._build_completion_params(
            messages=[{"role": "user", "content": "hi"}],
            tools=[SAMPLE_TOOL],
            temperature=0.3,
        )
        assert params["reasoning_effort"] == "high"
        assert "temperature" not in params
        assert "reasoning_effort" in params["allowed_openai_params"]

    @pytest.mark.parametrize("model", NON_LUNA_GPT6)
    def test_gpt6_any_reasoning_effort_sets_allowed_openai_params(self, model):
        pytest.importorskip("litellm")
        from praisonaiagents.llm.llm import LLM

        llm = LLM(model=f"openai/{model}", reasoning_effort="xhigh")
        params = llm._build_completion_params(
            messages=[{"role": "user", "content": "hi"}],
        )
        assert params["reasoning_effort"] == "xhigh"
        assert "reasoning_effort" in params["allowed_openai_params"]

    def test_model_windows_includes_gpt6(self):
        pytest.importorskip("litellm")
        from praisonaiagents.llm.llm import LLM

        assert LLM(model="gpt-6-luna").get_context_size() >= 750000
        assert LLM(model="gpt-6").get_context_size() >= 300000


class TestThinkingEffortGpt6Luna:
    """thinking/effort.py supports none/xhigh/max and guards gpt-6-luna."""

    def test_canonical_effort_levels_unchanged(self):
        assert EFFORT_LEVELS == ("off", "minimal", "low", "medium", "high")

    @pytest.mark.parametrize("level", ["none", "xhigh", "max"])
    def test_normalize_extended_levels(self, level):
        assert normalize_effort(level) == level
        assert normalize_effort(level.upper()) == level

    def test_gpt6_luna_never_sends_minimal(self):
        assert resolve_reasoning_params("minimal", "gpt-6-luna") == {"reasoning_effort": "low"}
        assert resolve_reasoning_params(2000, "openai/gpt-6-luna") == {"reasoning_effort": "low"}

    def test_gpt6_luna_off_maps_to_none(self):
        assert resolve_reasoning_params("off", "gpt-6-luna") == {"reasoning_effort": "none"}
        assert resolve_reasoning_params("off", "azure/gpt-6-luna") == {"reasoning_effort": "none"}
        # Existing models remain no-ops for "off"
        assert resolve_reasoning_params("off", "gpt-5") == {}
        assert resolve_reasoning_params("off", "o4-mini") == {}

    @pytest.mark.parametrize("model", NON_LUNA_GPT6)
    def test_non_luna_gpt6_uses_existing_effort_translation(self, model):
        assert resolve_reasoning_params("minimal", model) == {"reasoning_effort": "low"}
        assert resolve_reasoning_params("high", model) == {"reasoning_effort": "high"}

    @pytest.mark.parametrize("model, expected", GPT6_OFF_CASES)
    def test_gpt6_explicit_off_mapping_respects_model_capability(self, model, expected):
        params = resolve_reasoning_params("off", f"azure/{model}")
        assert params == ({"reasoning_effort": expected} if expected is not None else {})

    @pytest.mark.parametrize("level", ["none", "low", "medium", "high", "xhigh", "max"])
    def test_gpt6_luna_native_levels(self, level):
        assert resolve_reasoning_params(level, "gpt-6-luna") == {"reasoning_effort": level}


class TestChatMixinSelfReflectionGpt6Luna:
    """chat_mixin.py omits temperature in self-reflection parse for gpt-6-luna."""

    def test_reflection_parse_kwargs_omits_temperature_for_reasoning_models(self):
        from praisonaiagents.agent.chat_mixin import ChatMixin

        assert ChatMixin._reflection_parse_kwargs("gpt-6-luna", 0.2) == {}
        assert ChatMixin._reflection_parse_kwargs("openai/gpt-6-luna", 0.7) == {}
        assert ChatMixin._reflection_parse_kwargs("o4-mini", 0.2) == {}
        assert ChatMixin._reflection_parse_kwargs("gpt-4o-mini", 0.2) == {"temperature": 0.2}
        assert ChatMixin._reflection_parse_kwargs("gpt-4o-mini", None) == {}

    def test_sync_self_reflection_call_omits_temperature_for_gpt6_luna(self):
        from praisonaiagents import Agent
        from praisonaiagents.config import ReflectionConfig
        from praisonaiagents.main import ReflectionOutput

        agent = Agent(
            name="reflector",
            instructions="be concise",
            llm="gpt-6-luna",
            reflection=ReflectionConfig(min_iterations=1, max_iterations=1, llm="gpt-6-luna"),
            output="silent",
            rules=False,
        )

        parse_mock = MagicMock(
            return_value=SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            parsed=ReflectionOutput(reflection="looks good", satisfactory="yes")
                        )
                    )
                ]
            )
        )
        fake_completion = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="initial answer", tool_calls=None))]
        )
        client = OpenAIClient(api_key="test", base_url="http://localhost:1/v1")
        client._sync_client = MagicMock()
        client._sync_client.beta.chat.completions.parse = parse_mock
        agent._Agent__openai_client = client
        agent._chat_completion = MagicMock(return_value=fake_completion)

        result = agent.chat("hello", temperature=0.2, stream=False)
        assert result == "initial answer"
        assert parse_mock.called
        sent = parse_mock.call_args.kwargs
        assert sent["model"] == "gpt-6-luna"
        assert "temperature" not in sent

    def test_async_self_reflection_call_omits_temperature_for_gpt6_luna(self):
        from praisonaiagents import Agent
        from praisonaiagents.config import ReflectionConfig
        from praisonaiagents.main import ReflectionOutput

        agent = Agent(
            name="reflector",
            instructions="be concise",
            llm="gpt-6-luna",
            reflection=ReflectionConfig(min_iterations=1, max_iterations=1, llm="gpt-6-luna"),
            output="silent",
            rules=False,
        )

        parse_mock = AsyncMock(
            return_value=SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            parsed=ReflectionOutput(reflection="looks good", satisfactory="yes")
                        )
                    )
                ]
            )
        )
        fake_completion = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="initial answer", tool_calls=None))]
        )
        client = OpenAIClient(api_key="test", base_url="http://localhost:1/v1")
        client._async_client = MagicMock()
        client._async_client.chat.completions.create = AsyncMock(return_value=fake_completion)
        client._async_client.beta.chat.completions.parse = parse_mock
        agent._Agent__openai_client = client

        result = asyncio.run(agent.achat("hello", temperature=0.2, stream=False))
        assert result == "initial answer"
        assert parse_mock.called
        sent = parse_mock.call_args.kwargs
        assert sent["model"] == "gpt-6-luna"
        assert "temperature" not in sent
