"""Regression tests for praisonai-code secondary gpt-6-luna and gpt-transcribe defaults."""

from unittest.mock import MagicMock, patch


def test_capabilities_audio_transcribe_defaults_to_gpt_transcribe():
    from praisonai_code.cli.features import capabilities

    fake_result = MagicMock(text="hello")
    mock_transcribe = MagicMock(return_value=fake_result)

    with patch.object(capabilities, "_cap", return_value=mock_transcribe):
        rc = capabilities.CapabilitiesHandler._handle_audio_transcribe(None, ["sample.mp3"])

    assert rc == 0
    assert mock_transcribe.call_args.kwargs["model"] == "gpt-transcribe"


def test_capabilities_audio_speech_leaves_the_default_to_the_capability():
    from praisonai_code.cli.features import capabilities

    mock_speech = MagicMock(return_value=MagicMock())

    with patch.object(capabilities, "_cap", return_value=mock_speech):
        rc = capabilities.CapabilitiesHandler._handle_audio_speech(None, ["hello", "-o", "/tmp/out.mp3"])

    assert rc == 0
    assert "model" not in mock_speech.call_args.kwargs

    with patch.object(capabilities, "_cap", return_value=mock_speech):
        capabilities.CapabilitiesHandler._handle_audio_speech(
            None, ["hello", "-m", "gemini/gemini-3.8-flash-tts", "-o", "/tmp/out.mp3"]
        )
    assert mock_speech.call_args.kwargs["model"] == "gemini/gemini-3.8-flash-tts"


def test_capabilities_completions_defaults_to_gpt6_luna():
    from praisonai_code.cli.features import capabilities

    fake_result = MagicMock(content="ok")
    mock_completion = MagicMock(return_value=fake_result)

    with patch.object(capabilities, "_cap", return_value=mock_completion):
        rc = capabilities.CapabilitiesHandler.handle_completions(None, ["hi"])

    assert rc == 0
    assert mock_completion.call_args.kwargs["model"] == "gpt-6-luna"


def test_schema_and_tui_defaults_are_gpt6_luna():
    from praisonai_code.cli.configuration.schema import ConfigSchema, LLMConfig, ModelConfig
    from praisonai_code.cli.features.tui.orchestrator import UIStateModel
    from praisonai_code.cli.features.tui.widgets.status import StatusInfo
    from praisonai_code.cli.session.unified import UnifiedSession

    assert ModelConfig().default == "gpt-6-luna"
    assert LLMConfig().model == "gpt-6-luna"
    assert ConfigSchema.from_dict({}).llm.model == "gpt-6-luna"
    assert ConfigSchema.from_dict({}).model.default == "gpt-6-luna"
    assert UIStateModel().model == "gpt-6-luna"
    assert StatusInfo().model == "gpt-6-luna"
    assert UnifiedSession(session_id="s1").current_model == "gpt-6-luna"


def test_benchmark_completion_kwargs_for_reasoning_and_standard_models():
    from praisonai_code.cli.features.benchmark import _build_direct_completion_kwargs

    luna = _build_direct_completion_kwargs("gpt-6-luna")
    assert luna == {"max_completion_tokens": 16, "reasoning_effort": "none"}
    assert "max_tokens" not in luna

    luna_litellm = _build_direct_completion_kwargs("openai/gpt-6-luna", for_litellm=True)
    assert luna_litellm == {
        "max_completion_tokens": 16,
        "reasoning_effort": "none",
        "allowed_openai_params": ["reasoning_effort"],
    }

    for reasoning_model in ("o1", "o3-mini", "o4-mini", "gpt-5-mini", "gpt-6"):
        kwargs = _build_direct_completion_kwargs(reasoning_model)
        assert kwargs == {"max_completion_tokens": 16}

    assert _build_direct_completion_kwargs("gpt-4o-mini") == {"max_tokens": 16}


def test_benchmark_openai_sdk_deep_and_subprocess_use_max_completion_tokens():
    import sys
    from types import SimpleNamespace
    from praisonai_code.cli.features.benchmark import BenchmarkHandler

    handler = BenchmarkHandler()

    # 1. In-process OpenAI SDK deep path
    mock_create = MagicMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Hello"))]
        )
    )
    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create
    fake_openai = SimpleNamespace(OpenAI=MagicMock(return_value=mock_client))

    with patch.dict(sys.modules, {"openai": fake_openai}):
        run = handler.benchmark_openai_sdk_deep("Hi", iteration=1, is_cold=True)

    assert run.success is True
    call_kwargs = mock_create.call_args.kwargs
    assert call_kwargs["model"] == "gpt-6-luna"
    assert call_kwargs["max_completion_tokens"] == 16
    assert call_kwargs["reasoning_effort"] == "none"
    assert "max_tokens" not in call_kwargs

    # 2. Subprocess OpenAI SDK script
    captured = {}

    def _capture_subprocess(code, cwd=None):
        captured["code"] = code
        return {"total_ms": 1.0, "response": "ok"}, "", ""

    with patch.object(handler, "_run_subprocess_benchmark", side_effect=_capture_subprocess):
        handler.benchmark_openai_sdk("Hi", iteration=1, is_cold=True)

    compile(captured["code"], "<benchmark_openai_sdk>", "exec")
    assert "max_completion_tokens=16" in captured["code"]
    assert "reasoning_effort='none'" in captured["code"]
    assert "max_tokens=" not in captured["code"]

    # 3. Subprocess LiteLLM standalone script
    with patch.object(handler, "_run_subprocess_benchmark", side_effect=_capture_subprocess):
        handler.benchmark_litellm_standalone("Hi", iteration=1, is_cold=True)

    compile(captured["code"], "<benchmark_litellm_standalone>", "exec")
    assert "max_completion_tokens=16" in captured["code"]
    assert "reasoning_effort='none'" in captured["code"]
    assert "allowed_openai_params=['reasoning_effort']" in captured["code"]
    assert "max_tokens=" not in captured["code"]


def test_migrate_preserves_explicit_agno_model_ids_and_falls_back_to_gpt6_luna():
    from praisonai_code.cli.features.migrate import CodeConverter, ConfigMigrator

    converter = CodeConverter()

    explicit_code = '''
from agno.agent import Agent
from agno.models.openai import OpenAI
from agno.models.google import Gemini

a1 = Agent(role="R1", model=OpenAI(id="gpt-4o-mini"))
a2 = Agent(role="R2", model=OpenAI(api_key=os.getenv("OPENAI_API_KEY"), id='gpt-5-mini'))
a3 = Agent(role="R3", model=OpenAI("gpt-4o"))
a4 = Agent(role="R4", model=OpenAI())
a5 = Agent(role="R5", model=Gemini(id="gemini-2.0-flash"))
a6 = Agent(role="R6", model=Gemini())
'''
    res = converter.convert_code(explicit_code)
    assert res.success
    assert 'a1 = Agent(role="R1", llm="gpt-4o-mini")' in res.converted_code
    assert 'a2 = Agent(role="R2", llm="gpt-5-mini")' in res.converted_code
    assert 'a3 = Agent(role="R3", llm="gpt-4o")' in res.converted_code
    assert 'a4 = Agent(role="R4", llm="gpt-6-luna")' in res.converted_code
    assert 'a5 = Agent(role="R5", llm="gemini/gemini-2.0-flash")' in res.converted_code
    assert 'a6 = Agent(role="R6", llm="gemini/gemini-3.8-flash")' in res.converted_code

    # AutoGen top-level config_list vs nested llm_config.config_list precedence
    migrator = ConfigMigrator()
    top_only = migrator._convert_autogen_to_praisonai({
        "config_list": [{"model": "gpt-4o-mini"}],
        "agents": [{"name": "a1", "system_message": "hi"}],
    })
    assert top_only["agents"][0]["llm"] == "gpt-4o-mini"

    nested_wins = migrator._convert_autogen_to_praisonai({
        "config_list": [{"model": "gpt-4o-mini"}],
        "llm_config": {"config_list": [{"model": "gpt-4o"}]},
        "agents": [{"name": "a1", "system_message": "hi"}],
    })
    assert nested_wins["agents"][0]["llm"] == "gpt-4o"

    fallback = migrator._convert_autogen_to_praisonai({
        "agents": [{"name": "a1", "system_message": "hi"}],
    })
    assert fallback["agents"][0]["llm"] == "gpt-6-luna"


def test_recipe_creator_handles_gpt6_luna_and_reasoning_models(monkeypatch):
    from praisonai_code.cli.features.recipe_creator import RecipeCreator

    monkeypatch.delenv("OPENAI_MODEL_NAME", raising=False)

    def _run_with_model(model_arg):
        mock_litellm = MagicMock()
        mock_resp = MagicMock()
        mock_resp.choices = [MagicMock()]
        mock_resp.choices[0].message.content = "framework: praisonai\nagents: {}\n"
        mock_litellm.completion.return_value = mock_resp
        creator = RecipeCreator(model=model_arg, temperature=0.7)
        with patch.object(creator, "_get_litellm", return_value=mock_litellm):
            creator.generate_agents_yaml("Build a news summarizer")
        return mock_litellm.completion.call_args.kwargs

    # Default (gpt-6-luna): keeps temperature with reasoning_effort='none' + allowed_openai_params
    luna_kwargs = _run_with_model(None)
    assert luna_kwargs["model"] == "gpt-6-luna"
    assert luna_kwargs["temperature"] == 0.7
    assert luna_kwargs["reasoning_effort"] == "none"
    assert luna_kwargs["allowed_openai_params"] == ["reasoning_effort"]
    assert luna_kwargs["max_completion_tokens"] == 2000
    assert "max_tokens" not in luna_kwargs

    # Other reasoning models: omit temperature and use max_completion_tokens
    o3_kwargs = _run_with_model("o3-mini")
    assert o3_kwargs["model"] == "o3-mini"
    assert "temperature" not in o3_kwargs
    assert "reasoning_effort" not in o3_kwargs
    assert o3_kwargs["max_completion_tokens"] == 2000
    assert "max_tokens" not in o3_kwargs

    # Standard non-reasoning models: keep temperature and max_tokens
    std_kwargs = _run_with_model("gpt-4o-mini")
    assert std_kwargs["model"] == "gpt-4o-mini"
    assert std_kwargs["temperature"] == 0.7
    assert std_kwargs["max_tokens"] == 2000
    assert "reasoning_effort" not in std_kwargs
    assert "max_completion_tokens" not in std_kwargs


def test_compare_reports_agent_selected_model_when_unset(monkeypatch):
    from praisonai_code.cli.features.compare import CompareHandler

    monkeypatch.setenv("OPENAI_MODEL_NAME", "gpt-4o-mini")

    fake_agent = MagicMock()
    fake_agent.llm = "gpt-4o-mini"
    fake_agent.tools = []
    fake_agent.start.return_value = "done"

    with patch("praisonaiagents.Agent", return_value=fake_agent):
        res = CompareHandler()._run_mode("hello", "basic", model=None)

    assert res.error is None
    assert res.model_used == "gpt-4o-mini"


def test_migrate_handles_deeply_nested_agno_model_constructors():
    from praisonai_code.cli.features.migrate import CodeConverter

    converter = CodeConverter()
    nested_code = '''
from agno.agent import Agent
from agno.models.openai import OpenAI, OpenAIChat
from agno.models.google import Gemini

a1 = Agent(role="R1", model=OpenAI(id="gpt-4o-mini", api_key=os.getenv("KEY", get_api_key())))
a2 = Agent(role="R2", model=OpenAIChat(api_key=os.getenv("KEY", get_api_key(")")), id="gpt-4o"))
a3 = Agent(role="R3", model=OpenAI(api_key=os.getenv("KEY", get_api_key())))
a4 = Agent(role="R4", model=Gemini(api_key=os.getenv("GKEY", get_api_key()), id="gemini-2.5-flash"))
a5 = Agent(role="R5", model=Gemini(api_key=os.getenv("GKEY", get_api_key())))
'''
    res = converter.convert_code(nested_code)
    assert res.success
    assert 'a1 = Agent(role="R1", llm="gpt-4o-mini")' in res.converted_code
    assert 'a2 = Agent(role="R2", llm="gpt-4o")' in res.converted_code
    assert 'a3 = Agent(role="R3", llm="gpt-6-luna")' in res.converted_code
    assert 'a4 = Agent(role="R4", llm="gemini/gemini-2.5-flash")' in res.converted_code
    assert 'a5 = Agent(role="R5", llm="gemini/gemini-3.8-flash")' in res.converted_code


def test_recipe_creator_fallback_when_model_capabilities_lacks_is_gpt6_luna_model(monkeypatch):
    import sys
    import types
    from praisonai_code.cli.features.recipe_creator import RecipeCreator

    monkeypatch.delenv("OPENAI_MODEL_NAME", raising=False)

    # Simulate an older praisonaiagents install whose model_capabilities module
    # does not export is_gpt6_luna_model.
    older_mc = types.ModuleType("praisonaiagents.llm.model_capabilities")
    older_mc.is_reasoning_model = lambda m: False

    def _run_with_older_sdk(model_arg):
        mock_litellm = MagicMock()
        mock_resp = MagicMock()
        mock_resp.choices = [MagicMock()]
        mock_resp.choices[0].message.content = "framework: praisonai\nagents: {}\n"
        mock_litellm.completion.return_value = mock_resp
        creator = RecipeCreator(model=model_arg, temperature=0.7)
        with patch.dict(sys.modules, {"praisonaiagents.llm.model_capabilities": older_mc}):
            with patch.object(creator, "_get_litellm", return_value=mock_litellm):
                creator.generate_agents_yaml("Build a news summarizer")
        return mock_litellm.completion.call_args.kwargs

    luna_kwargs = _run_with_older_sdk(None)
    assert luna_kwargs["model"] == "gpt-6-luna"
    assert luna_kwargs["temperature"] == 0.7
    assert luna_kwargs["reasoning_effort"] == "none"
    assert luna_kwargs["allowed_openai_params"] == ["reasoning_effort"]
    assert luna_kwargs["max_completion_tokens"] == 2000
    assert "max_tokens" not in luna_kwargs

    o3_kwargs = _run_with_older_sdk("openai/o3-mini")
    assert o3_kwargs["model"] == "openai/o3-mini"
    assert "temperature" not in o3_kwargs
    assert "reasoning_effort" not in o3_kwargs
    assert o3_kwargs["max_completion_tokens"] == 2000
    assert "max_tokens" not in o3_kwargs

    std_kwargs = _run_with_older_sdk("gpt-4o-mini")
    assert std_kwargs["model"] == "gpt-4o-mini"
    assert std_kwargs["temperature"] == 0.7
    assert std_kwargs["max_tokens"] == 2000
    assert "reasoning_effort" not in std_kwargs
    assert "max_completion_tokens" not in std_kwargs
