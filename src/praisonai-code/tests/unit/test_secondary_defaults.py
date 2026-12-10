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


def test_capabilities_audio_speech_keeps_tts_1():
    from praisonai_code.cli.features import capabilities

    mock_speech = MagicMock(return_value=MagicMock())

    with patch.object(capabilities, "_cap", return_value=mock_speech):
        rc = capabilities.CapabilitiesHandler._handle_audio_speech(None, ["hello", "-o", "/tmp/out.mp3"])

    assert rc == 0
    assert mock_speech.call_args.kwargs["model"] == "tts-1"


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
